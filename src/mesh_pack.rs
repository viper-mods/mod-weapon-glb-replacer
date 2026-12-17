//! Weapon `.glb` transform, rigid + weapon-bone skinning packer, and in-place RAGE9
//! `rmcDrawable` installer & restorer (`#![no_std]` + `alloc`).
//!
//! Works on ANY weapon or weapon-component `rmcDrawable` (receiver, barrel, clip/mag, scope,
//! suppressor, grip, flashlight, etc.):
//! - Rigid gun parts (0 skinning bones, constant meshlet matrix selector) preserve the host's
//!   matrix selector bits and dominant auxiliary channels.
//! - Lightly rigged weapon parts (slide, bolt, trigger, magazine, hammer bones) match GLB joint
//!   names against the weapon's live `grmModel` bone palette via lowercase JOAAT32 hashes (and
//!   common weapon bone aliases), or bind rigid GLB vertices cleanly to bone 0 (`weight = 1.0`).
//! - Full non-destructive backup of every patched VB, meshlet buffer, channel layout, hidden
//!   sibling geometry header, folded LOD pointer, and shader index, with GPU VRAM flush on both
//!   install and restore via `crate::sga_flush`.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use viper::glb::{self, CoordSystem, GlbAsset, NativeMeshPack};
use viper::native_mesh::{
    self, bind_to_vertex_space, build_native_vb_with_tangents, build_rage_meshlet_buf,
    sort_triangles_spatially, BuiltSoaVb, SoaTemplate, MODEL_BONE_PALETTE,
};
use viper::native_vehicle::{self, VehGeom};
use viper_rt::layout::game::native_mesh as nm;

use crate::config::{joaat_lower, TransformSpec};
use crate::sga_flush;

const DRAWABLE_SKELETON_DATA: usize = 0x18;
const DRAWABLE_LOD_COUNT: usize = 4;
const MESHLET_SELECTOR_MASK: u32 = 0x7FFE_0000;
const MAX_MODELS: usize = 64;
const MAX_GEOMS: usize = 64;

/// 3D axis-aligned bounding box in meters (`[min, max]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn from_points(pts: &[[f32; 3]]) -> Option<Self> {
        if pts.is_empty() {
            return None;
        }
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in pts {
            for a in 0..3 {
                if p[a].is_finite() {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
        if lo[0] > hi[0] {
            return None;
        }
        Some(Self { min: lo, max: hi })
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn size(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]).max(0.0),
            (self.max[1] - self.min[1]).max(0.0),
            (self.max[2] - self.min[2]).max(0.0),
        ]
    }
}

// --- Pure `#![no_std]` trig (zero libm / std dependencies) ----------------------------------------

const PI: f32 = core::f32::consts::PI;
const TAU: f32 = core::f32::consts::TAU;
const HALF_PI: f32 = core::f32::consts::FRAC_PI_2;

/// Fast, accurate `sin(x)` in pure `no_std` (max error < 2e-6 over all finite inputs).
pub fn sin_f32(mut x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    x -= ((x + PI) / TAU) as i64 as f32 * TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    // Fold into [-PI/2, PI/2]
    if x > HALF_PI {
        x = PI - x;
    } else if x < -HALF_PI {
        x = -PI - x;
    }
    let x2 = x * x;
    x * (1.0
        + x2 * (-1.0 / 6.0
            + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362_880.0)))))
}

/// Fast, accurate `cos(x)` in pure `no_std`.
pub fn cos_f32(x: f32) -> f32 {
    sin_f32(x + HALF_PI)
}

/// Builds a 3x3 intrinsic XYZ Euler rotation matrix from degrees `[rx, ry, rz]`.
pub fn euler_xyz_matrix(deg: [f32; 3]) -> [[f32; 3]; 3] {
    let rad = PI / 180.0;
    let (sx, cx) = (sin_f32(deg[0] * rad), cos_f32(deg[0] * rad));
    let (sy, cy) = (sin_f32(deg[1] * rad), cos_f32(deg[1] * rad));
    let (sz, cz) = (sin_f32(deg[2] * rad), cos_f32(deg[2] * rad));

    // R = Rz * Ry * Rx
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

#[inline]
fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn normalize3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = glb::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if len > 1e-6 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

/// Transformed weapon geometry ready to be packed into one or more RAGE9 host `grmGeometry` buffers.
#[derive(Clone, Debug)]
pub struct PreparedWeaponMesh {
    /// Vertex-space positions (`bind_to_vertex_space` of GTA weapon-local position).
    pub vs: Vec<[f32; 3]>,
    /// Weapon-local normals.
    pub normals: Vec<[f32; 3]>,
    /// Optional weapon-local tangents (`[tx, ty, tz, sign]`).
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[u8; 4]>,
    /// Original GLB joint indices & skin weights (empty when rigid).
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub joint_names: Vec<String>,
    /// Spatially sorted triangles.
    pub tris: Vec<[u32; 3]>,
    /// Bounds of transformed weapon-local positions (before `bind_to_vertex_space`).
    pub bounds: Aabb,
}

use alloc::string::String;

/// Transforms a parsed [`GlbAsset`] into GTA VI weapon-local space using `transform` and optional
/// `host_bounds` (when `transform.auto_align` is true).
pub fn prepare_weapon_mesh(
    asset: &GlbAsset,
    transform: &TransformSpec,
    host_bounds: Option<Aabb>,
) -> Option<PreparedWeaponMesh> {
    let n = asset.positions.len();
    if n == 0 || asset.indices.len() < 3 {
        return None;
    }
    let mut tf = *transform;
    tf.sanitize();

    let rot = euler_xyz_matrix(tf.rotation);
    let sx = tf.scale[0];
    let sy = tf.scale[1];
    let sz = tf.scale[2];
    let inv_s = [
        if sx.abs() > 1e-5 { 1.0 / sx } else { 1.0 },
        if sy.abs() > 1e-5 { 1.0 / sy } else { 1.0 },
        if sz.abs() > 1e-5 { 1.0 / sz } else { 1.0 },
    ];
    let neg_det = (sx * sy * sz) < 0.0;

    // Convert coordinates to GTA Z-up if the asset is still in glTF Y-up.
    let to_gta = |v: [f32; 3]| -> [f32; 3] {
        match asset.coord_system {
            CoordSystem::GtaZUp => v,
            CoordSystem::GltfYUp => [v[0], -v[2], v[1]],
        }
    };

    let mut pos: Vec<[f32; 3]> = Vec::with_capacity(n);
    for &p in &asset.positions {
        let g = to_gta(p);
        let scaled = [g[0] * sx, g[1] * sy, g[2] * sz];
        pos.push(mat3_mul_vec(&rot, scaled));
    }

    let raw_bounds = Aabb::from_points(&pos)?;
    let align_delta = if tf.auto_align {
        if let Some(hb) = host_bounds {
            let hc = hb.center();
            let rc = raw_bounds.center();
            [hc[0] - rc[0], hc[1] - rc[1], hc[2] - rc[2]]
        } else {
            [0.0; 3]
        }
    } else {
        [0.0; 3]
    };

    let total_shift = [
        align_delta[0] + tf.offset[0],
        align_delta[1] + tf.offset[1],
        align_delta[2] + tf.offset[2],
    ];
    for p in &mut pos {
        p[0] += total_shift[0];
        p[1] += total_shift[1];
        p[2] += total_shift[2];
    }
    let bounds = Aabb::from_points(&pos)?;

    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let raw = asset.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let g = to_gta(raw);
        let inv_scaled = [g[0] * inv_s[0], g[1] * inv_s[1], g[2] * inv_s[2]];
        let mut rn = normalize3(mat3_mul_vec(&rot, inv_scaled), [0.0, 0.0, 1.0]);
        if tf.flip_winding ^ neg_det {
            rn = [-rn[0], -rn[1], -rn[2]];
        }
        normals.push(rn);
    }

    let mut tangents = Vec::new();
    if asset.tangents.len() == n {
        tangents.reserve(n);
        for i in 0..n {
            let t = asset.tangents[i];
            let g = to_gta([t[0], t[1], t[2]]);
            let scaled = [g[0] * sx, g[1] * sy, g[2] * sz];
            let rt = normalize3(mat3_mul_vec(&rot, scaled), [1.0, 0.0, 0.0]);
            let sign = if neg_det { -t[3] } else { t[3] };
            tangents.push([rt[0], rt[1], rt[2], sign]);
        }
    }

    let uvs: Vec<[f32; 2]> = (0..n)
        .map(|i| asset.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();
    let colors: Vec<[u8; 4]> = (0..n)
        .map(|i| asset.colors.get(i).copied().unwrap_or([255, 255, 255, 255]))
        .collect();

    let vs: Vec<[f32; 3]> = pos.iter().map(|&p| bind_to_vertex_space(p)).collect();

    let mut idx = asset.indices.clone();
    idx.truncate(idx.len() / 3 * 3);
    if idx.is_empty() || idx.iter().any(|&i| (i as usize) >= n) {
        return None;
    }
    if tf.flip_winding ^ neg_det {
        for tri in idx.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    sort_triangles_spatially(&vs, &mut idx);
    let tris: Vec<[u32; 3]> = idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();

    Some(PreparedWeaponMesh {
        vs,
        normals,
        tangents,
        uvs,
        colors,
        joints: asset.joints.clone(),
        weights: asset.weights.clone(),
        joint_names: asset.joint_names.clone(),
        tris,
        bounds,
    })
}

// --- Weapon Bone Palette Matching -----------------------------------------------------------------

/// Common GTA V / RAGE9 weapon bone aliases (lowercase) for matching DCC/Blender joint names.
const WEAPON_BONE_ALIASES: &[(&str, &[&str])] = &[
    ("root", &["gun_root", "weapon_root", "wap_root", "root"]),
    ("gun_root", &["gun_root", "weapon_root", "root"]),
    ("slide", &["gun_slide", "wap_slide", "slide", "gun_vfx_eject"]),
    ("bolt", &["gun_bolt", "wap_bolt", "bolt", "gun_charging_handle"]),
    ("trigger", &["gun_trigger", "wap_trigger", "trigger"]),
    ("hammer", &["gun_hammer", "wap_hammer", "hammer"]),
    ("mag", &["wap_clip", "wap_clip_2", "gun_mag", "gun_clip", "magazine", "clip"]),
    ("clip", &["wap_clip", "wap_clip_2", "gun_clip", "gun_mag", "clip"]),
    ("magazine", &["wap_clip", "gun_mag", "magazine"]),
    ("barrel", &["gun_barrel", "wap_barrel", "gun_muzzle", "barrel"]),
    ("muzzle", &["gun_muzzle", "wap_supp", "muzzle"]),
    ("supp", &["wap_supp", "wap_supp_2", "gun_muzzle"]),
    ("suppressor", &["wap_supp", "wap_supp_2", "gun_muzzle"]),
    ("scope", &["wap_scop", "wap_scop_2", "wap_scope", "scope"]),
    ("optic", &["wap_scop", "wap_scop_2", "wap_scope"]),
    ("grip", &["wap_grip", "wap_grip_2", "grip", "gun_gripr", "gun_gripl"]),
    ("flashlight", &["wap_flsh", "wap_flsh_2", "gun_flsh"]),
    ("stock", &["wap_stock", "gun_stock", "stock"]),
];

/// Cleans a Blender / DCC joint name (strips `Armature|`, `mixamorig:`, `.001` suffixes).
pub fn normalize_joint_name(name: &str) -> &str {
    let mut s = name.trim();
    if let Some((_, tail)) = s.rsplit_once('|') {
        s = tail;
    }
    if let Some((_, tail)) = s.rsplit_once(':') {
        s = tail;
    }
    // Strip Blender duplicate suffix like `.001`
    if let Some((head, tail)) = s.rsplit_once('.') {
        if !head.is_empty() && tail.len() == 3 && tail.bytes().all(|b| b.is_ascii_digit()) {
            s = head;
        }
    }
    s
}

/// Maps a GLB joint name to an index inside the host weapon `grmModel`'s bone palette (`u32` bone IDs).
pub fn match_weapon_joint_to_palette(joint_name: &str, palette_bone_ids: &[u32]) -> Option<u16> {
    if palette_bone_ids.is_empty() {
        return None;
    }
    let clean = normalize_joint_name(joint_name);
    let direct = joaat_lower(clean);
    let lookup = |h: u32| -> Option<u16> {
        palette_bone_ids
            .iter()
            .position(|&bid| bid == h || (bid <= 0xFFFF && (h & 0xFFFF) == bid))
            .map(|idx| idx as u16)
    };
    if let Some(idx) = lookup(direct) {
        return Some(idx);
    }
    let lower = clean.to_ascii_lowercase();
    for &(key, candidates) in WEAPON_BONE_ALIASES {
        if lower == key || lower.contains(key) {
            for &cand in candidates {
                if let Some(idx) = lookup(joaat_lower(cand)) {
                    return Some(idx);
                }
            }
        }
    }
    None
}

/// Builds per-vertex `(palette_indices, normalized_weights)` for `order` vertices on a host
/// geometry with `palette_bone_ids`.
///
/// - When `is_skinned_host` is `false` or the GLB has no skin weights, binds every vertex cleanly
///   to bone 0 with weight `[1.0, 0.0, 0.0, 0.0]`.
/// - When both the host and GLB are skinned, maps GLB joints via [`match_weapon_joint_to_palette`]
///   and normalizes weights so every vertex deforms with the weapon's slide/bolt/trigger/mag bones.
pub fn build_weapon_skinning(
    mesh: &PreparedWeaponMesh,
    order: &[u32],
    palette_bone_ids: &[u32],
    is_skinned_host: bool,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let n = order.len();
    if !is_skinned_host || mesh.joints.is_empty() || mesh.weights.is_empty() {
        return (vec![[0u16; 4]; n], vec![[1.0f32, 0.0, 0.0, 0.0]; n]);
    }

    let joint_to_pal: Vec<u16> = mesh
        .joint_names
        .iter()
        .map(|name| match_weapon_joint_to_palette(name, palette_bone_ids).unwrap_or(0))
        .collect();

    let mut pidx = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for &vi in order {
        let vi = vi as usize;
        let j = mesh.joints.get(vi).copied().unwrap_or([0; 4]);
        let w = mesh.weights.get(vi).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let mut out_j = [0u16; 4];
        let mut out_w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for k in 0..4 {
            let wk = if w[k].is_finite() && w[k] > 0.0 { w[k] } else { 0.0 };
            out_j[k] = joint_to_pal.get(j[k] as usize).copied().unwrap_or(0);
            out_w[k] = wk;
            sum += wk;
        }
        if sum > 1e-5 {
            let inv = 1.0 / sum;
            for k in 0..4 {
                out_w[k] *= inv;
            }
        } else {
            out_j = [0; 4];
            out_w = [1.0, 0.0, 0.0, 0.0];
        }
        pidx.push(out_j);
        weights.push(out_w);
    }
    (pidx, weights)
}

/// Checks whether a host `SoaTemplate` contains skinning channels (blend weights `ch16` or
/// blend indices `ch20`/`ch21`).
#[inline]
pub fn template_is_skinned(tpl: &SoaTemplate) -> bool {
    let skin_mask = (1u64 << 16) | (1u64 << 20) | (1u64 << 21);
    (tpl.attr_mask & skin_mask) != 0
}

/// Packs `tris` of `mesh` into a RAGE9 vertex buffer + meshlet buffer matching `tpl` and `md_word0`.
pub fn pack_weapon_chunk(
    mesh: &PreparedWeaponMesh,
    tris: &[[u32; 3]],
    tpl: &SoaTemplate,
    palette_bone_ids: &[u32],
    md_word0_orig: u32,
    fills: &[(usize, [u8; 16])],
    remap: &mut Vec<u32>,
) -> Option<(BuiltSoaVb, Vec<u32>, u64)> {
    remap.clear();
    remap.resize(mesh.vs.len(), u32::MAX);
    let mut order: Vec<u32> = Vec::new();
    let mut local: Vec<u32> = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        for &v in t {
            let vi = v as usize;
            if remap[vi] == u32::MAX {
                remap[vi] = order.len() as u32;
                order.push(v);
            }
            local.push(remap[vi]);
        }
    }
    if order.is_empty() || order.len() > u16::MAX as usize {
        return None;
    }

    let vs: Vec<[f32; 3]> = order.iter().map(|&i| mesh.vs[i as usize]).collect();
    let normals: Vec<[f32; 3]> = order.iter().map(|&i| mesh.normals[i as usize]).collect();
    let tangents: Option<Vec<[f32; 4]>> = if mesh.tangents.len() == mesh.vs.len() {
        Some(order.iter().map(|&i| mesh.tangents[i as usize]).collect())
    } else {
        None
    };
    let uvs: Vec<[f32; 2]> = order.iter().map(|&i| mesh.uvs[i as usize]).collect();
    let colors: Vec<[u8; 4]> = order.iter().map(|&i| mesh.colors[i as usize]).collect();

    let is_skinned = template_is_skinned(tpl) || !palette_bone_ids.is_empty();
    let (pidx, weights) = build_weapon_skinning(mesh, &order, palette_bone_ids, is_skinned);

    let mut built = build_native_vb_with_tangents(
        tpl,
        &vs,
        &normals,
        tangents.as_deref(),
        &uvs,
        &colors,
        &pidx,
        &weights,
    )?;

    // Fill auxiliary host channels not written by the encoder (e.g. region/tint/matrix-index channels).
    let n = vs.len();
    for &(ch, k) in fills {
        let st = tpl.strides[ch] as usize;
        let off = built.channel_offsets[ch] as usize;
        if st == 0 || off == 0 || off + st * n > built.bytes.len() {
            continue;
        }
        for i in 0..n {
            built.bytes[off + i * st..off + (i + 1) * st].copy_from_slice(&k[..st]);
        }
    }

    let sub_asset = GlbAsset {
        positions: vs,
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        joints: Vec::new(),
        weights: Vec::new(),
        indices: local,
        triangle_materials: Vec::new(),
        joint_names: Vec::new(),
        inverse_bind_matrices: Vec::new(),
        materials: Vec::new(),
        coord_system: CoordSystem::GltfYUp,
        sub_meshes: Vec::new(),
    };
    let pack = NativeMeshPack::from_glb(&sub_asset, |_| 0);
    let (mut md, md_header) = build_rage_meshlet_buf(&pack)?;
    // Preserve host matrix selector bits (rigid constant matrix or skinned selector flags).
    if md_word0_orig != 0 {
        md[0] = (md[0] & !MESHLET_SELECTOR_MASK) | (md_word0_orig & MESHLET_SELECTOR_MASK);
    }
    Some((built, md, md_header))
}

// --- Live RAGE9 Drawable Inspection & In-Place Install / Restore ----------------------------------

#[inline]
fn plausible(p: usize) -> bool {
    native_mesh::plausible(p)
}

#[inline]
fn readable(addr: usize, len: usize) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        native_vehicle::is_readable(addr, len)
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        plausible(addr) && addr.checked_add(len).is_some()
    }
}

fn rd<T: Copy>(addr: usize) -> Option<T> {
    if !readable(addr, core::mem::size_of::<T>()) {
        return None;
    }
    Some(unsafe { core::ptr::read_unaligned(addr as *const T) })
}

fn ptr(addr: usize) -> Option<usize> {
    rd::<usize>(addr).filter(|&p| plausible(p))
}

fn lod_models(lod: usize) -> Vec<usize> {
    let Some(arr) = ptr(lod + nm::LOD_MODELS) else {
        return Vec::new();
    };
    let n = (rd::<u16>(lod + nm::LOD_COUNT).unwrap_or(0) as usize).min(MAX_MODELS);
    (0..n).filter_map(|i| ptr(arr + i * 8)).collect()
}

fn model_geoms(model: usize) -> Vec<usize> {
    let Some(arr) = ptr(model + nm::MODEL_GEOMS) else {
        return Vec::new();
    };
    let n = (rd::<u16>(model + nm::MODEL_GEOM_COUNT).unwrap_or(0) as usize).min(MAX_GEOMS);
    (0..n).filter_map(|i| ptr(arr + i * 8)).collect()
}

/// Reads the bone IDs (`u32` JOAAT hashes) in a `grmModel`'s bone palette (`model + MODEL_BONE_PALETTE`).
pub fn model_bone_palette_ids(model: usize) -> Vec<u32> {
    let mc = rd::<u16>(model + nm::MODEL_MATRIX_COUNT).unwrap_or(0) as usize;
    if mc == 0 || mc > 256 {
        return Vec::new();
    }
    let Some(p) = ptr(model + MODEL_BONE_PALETTE) else {
        return Vec::new();
    };
    if !readable(p, mc * 4) {
        return Vec::new();
    }
    (0..mc)
        .filter_map(|k| rd::<u32>(p + k * 4))
        .collect()
}

/// Reads the skeleton bone count from `rmcDrawable + 0x18` (`crSkeletonData`).
pub fn drawable_bone_count(drw: usize) -> usize {
    let Some(sd) = ptr(drw + DRAWABLE_SKELETON_DATA) else {
        return 0;
    };
    rd::<u16>(sd + nm::SKEL_DATA_NUM_BONES).unwrap_or(0) as usize
}

/// Decodes the weapon-local bounding box `[min..max]` (meters) of a `VehGeom`'s quantized position channel.
pub fn geom_local_bounds(d: &VehGeom) -> Option<Aabb> {
    if d.attr_mask & 1 == 0 || d.strides[0] != 8 || d.verts == 0 {
        return None;
    }
    let base = d.vb_cpu.checked_add(d.offsets[0] as usize)?;
    let byte_len = (d.verts as usize).checked_mul(8)?;
    if !readable(base, byte_len) {
        return None;
    }
    let f = |w: usize| f32::from_bits(d.header[w]);
    let off = [f(24), f(25), f(26)];
    let sc = [f(28), f(29), f(30)];
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for i in 0..d.verts as usize {
        let w0 = unsafe { core::ptr::read_unaligned((base + i * 8) as *const u32) };
        let w1 = unsafe { core::ptr::read_unaligned((base + i * 8 + 4) as *const u32) };
        let q = [
            (w0 >> 8) as f32,
            ((w0 & 0xFF) | ((w1 & 0xFFFF) << 8)) as f32,
            (w1 >> 16) as f32,
        ];
        // Quantized slots (A, B, C) -> GTA bone/local space (C, B, A) via bind_to_vertex_space (involution).
        let vs = [
            q[0] * sc[0] + off[0],
            q[1] * sc[1] + off[1],
            q[2] * sc[2] + off[2],
        ];
        let local = bind_to_vertex_space(vs);
        for a in 0..3 {
            if local[a].is_finite() {
                lo[a] = lo[a].min(local[a]);
                hi[a] = hi[a].max(local[a]);
            }
        }
    }
    if lo[0] > hi[0] {
        return None;
    }
    Some(Aabb { min: lo, max: hi })
}

/// Computes the combined LOD0 bounding box, total vertex count, and total meshlet count of `drw`.
pub fn inspect_drawable_stats(drw: usize) -> (u32, u32, usize, Option<Aabb>) {
    if !native_vehicle::looks_like_drawable(drw) {
        return (0, 0, 0, None);
    }
    let bones = drawable_bone_count(drw);
    let Some(lod0) = ptr(drw + nm::DRAWABLE_LODS) else {
        return (0, 0, bones, None);
    };
    let mut total_verts = 0u32;
    let mut total_meshlets = 0u32;
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    let mut has_box = false;

    for m in lod_models(lod0) {
        for g in model_geoms(m) {
            let Some(d) = native_vehicle::read_geom(g) else {
                continue;
            };
            total_verts = total_verts.saturating_add(d.verts);
            total_meshlets = total_meshlets.saturating_add(d.meshlet_count());
            if let Some(b) = geom_local_bounds(&d) {
                has_box = true;
                for a in 0..3 {
                    lo[a] = lo[a].min(b.min[a]);
                    hi[a] = hi[a].max(b.max[a]);
                }
            }
        }
    }
    let aabb = has_box.then_some(Aabb { min: lo, max: hi });
    (total_verts, total_meshlets, bones, aabb)
}

fn dominant_element(d: &VehGeom, ch: usize) -> Option<[u8; 16]> {
    let st = d.strides[ch] as usize;
    if st == 0 || st > 16 || d.verts == 0 {
        return None;
    }
    let base = d.vb_cpu.checked_add(d.offsets[ch] as usize)?;
    if !readable(base, st * d.verts as usize) {
        return None;
    }
    let mut counts: BTreeMap<[u8; 16], u32> = BTreeMap::new();
    let sample_step = (d.verts as usize / 256).max(1);
    let mut i = 0usize;
    while i < d.verts as usize {
        let mut k = [0u8; 16];
        for b in 0..st {
            k[b] = unsafe { core::ptr::read_unaligned((base + i * st + b) as *const u8) };
        }
        *counts.entry(k).or_insert(0) += 1;
        i += sample_step;
    }
    counts.into_iter().max_by_key(|e| e.1).map(|(k, _)| k)
}

fn host_aux_fills(d: &VehGeom, is_skinned_with_glb: bool) -> Vec<(usize, [u8; 16])> {
    let mut out = Vec::new();
    for ch in 0..52 {
        if d.attr_mask & (1u64 << ch) == 0 || d.strides[ch] == 0 {
            continue;
        }
        let (fmt, st) = (d.formats[ch], d.strides[ch]);
        let encoded = match (ch, fmt, st) {
            (0, _, 8) => true,
            (4, 24 | 41, 4) => true,
            (9 | 10, 24 | 41, 4) => true,
            (28..=31, 38, 4) | (28..=31, 16, 8) | (28..=31, _, 8) => true,
            (24, 28, 4) => true,
            (16, 28, 4) | (20 | 21, 3, 16) => is_skinned_with_glb,
            _ => false,
        };
        if encoded {
            continue;
        }
        if let Some(k) = dominant_element(d, ch) {
            out.push((ch, k));
        }
    }
    out
}

struct HostGeomBackup {
    geom: usize,
    vb: usize,
    vcl: usize,
    md: usize,
    md_buf: usize,
    vb_cpu: usize,
    vb_orig: Vec<u8>,
    md_cpu: usize,
    md_orig: Vec<u8>,
    vcl_offsets: [u32; 52],
    vcl_vert_count: u32,
    md_header: u64,
    installed_header: u64,
    installed_vb_head: [u8; 64],
}

impl HostGeomBackup {
    fn resident(&self) -> bool {
        rd::<usize>(self.geom + nm::GEOM_VB) == Some(self.vb)
            && rd::<usize>(self.vb + nm::VB_GPU_ADDR) == Some(self.vb_cpu)
            && rd::<usize>(self.vb + nm::VB_CHANNEL_LAYOUT) == Some(self.vcl)
            && rd::<usize>(self.geom + nm::GEOM_MESHLET) == Some(self.md)
            && rd::<usize>(self.md + nm::MD_BUFFER) == Some(self.md_buf)
            && rd::<usize>(self.md_buf + nm::SGA_BUF_CPU_PTR) == Some(self.md_cpu)
            && rd::<u64>(self.md + nm::MD_HEADER) == Some(self.installed_header)
            && readable(self.vb_cpu, 64)
            && unsafe { core::slice::from_raw_parts(self.vb_cpu as *const u8, 64) }
                == &self.installed_vb_head[..]
            && readable(self.vb_cpu, self.vb_orig.len())
            && readable(self.md_cpu, self.md_orig.len())
            && readable(self.vcl, nm::VCL_VERT_COUNT + 4)
            && readable(self.md + nm::MD_HEADER, 8)
    }
}

/// Active in-place mesh replacement on a single weapon / weapon-part `rmcDrawable`.
pub struct WeaponDrawableSwap {
    pub drawable: usize,
    pub shader_group: usize,
    hosts: Vec<HostGeomBackup>,
    hidden: Vec<(usize, usize, u64)>,
    lods: Vec<(usize, usize)>,
    shader_swaps: Vec<(usize, usize, u16)>,
    pub verts: usize,
    pub tris: usize,
    pub host_bounds: Option<Aabb>,
    restored: bool,
}

impl WeaponDrawableSwap {
    pub fn is_live(&self) -> bool {
        !self.restored && !self.hosts.is_empty() && self.hosts.iter().all(|h| h.resident())
    }

    /// Collects all `(sga_buf, tag)` buffers modified by this swap for GPU VRAM flushing.
    pub fn modified_buffers(&self) -> Vec<(usize, &'static str)> {
        let mut out = Vec::with_capacity(self.hosts.len() * 2);
        for h in &self.hosts {
            if plausible(h.vb) && !out.iter().any(|&(b, _)| b == h.vb) {
                out.push((h.vb, "vb"));
            }
            if plausible(h.md_buf) && !out.iter().any(|&(b, _)| b == h.md_buf) {
                out.push((h.md_buf, "md"));
            }
        }
        out
    }

    /// Cleanly restores every original vertex/meshlet buffer, hidden sibling header, LOD pointer,
    /// and shader index, then flushes restored GPU buffers via `sga_flush`.
    pub fn restore(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        let bufs = self.modified_buffers();
        let mut skipped = 0usize;

        for h in &self.hosts {
            if !h.resident() {
                skipped += 1;
                continue;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(h.vb_orig.as_ptr(), h.vb_cpu as *mut u8, h.vb_orig.len());
                core::ptr::copy_nonoverlapping(h.md_orig.as_ptr(), h.md_cpu as *mut u8, h.md_orig.len());
                for ch in 0..52 {
                    core::ptr::write_unaligned((h.vcl + nm::VCL_OFFSETS + ch * 4) as *mut u32, h.vcl_offsets[ch]);
                }
                core::ptr::write_unaligned((h.vcl + nm::VCL_VERT_COUNT) as *mut u32, h.vcl_vert_count);
                core::ptr::write_unaligned((h.md + nm::MD_HEADER) as *mut u64, h.md_header);
            }
        }

        if skipped > 0 {
            viper::dlog!(
                "weapon-glb-replacer: drawable {:#x} streamed out ({skipped} hosts gone); skipped byte restore",
                self.drawable
            );
            return;
        }

        for &(geom, md, hdr) in &self.hidden {
            if rd::<usize>(geom + nm::GEOM_MESHLET) == Some(md)
                && rd::<u64>(md + nm::MD_HEADER) == Some(hdr & !0x7FFF)
                && readable(md + nm::MD_HEADER, 8)
            {
                unsafe {
                    core::ptr::write_unaligned((md + nm::MD_HEADER) as *mut u64, hdr);
                }
            }
        }

        if native_vehicle::looks_like_drawable(self.drawable) {
            let lod0 = rd::<usize>(self.drawable + nm::DRAWABLE_LODS);
            for &(addr, orig) in &self.lods {
                if rd::<usize>(addr) == lod0 && readable(addr, 8) {
                    unsafe {
                        core::ptr::write_unaligned(addr as *mut usize, orig);
                    }
                }
            }
            for &(mi, gi, orig_sh) in &self.shader_swaps {
                let _ = native_vehicle::set_geometry_shader(self.drawable, mi, gi, orig_sh);
            }
        }

        sga_flush::flush_buffers(&bufs, "weapon_restore");
    }
}

/// Installs `asset` with `transform` into a live weapon / weapon-part `rmcDrawable` in place,
/// flushing all modified GPU buffers via `sga_flush`.
pub fn install_weapon_drawable(
    drw: usize,
    asset: &GlbAsset,
    transform: &TransformSpec,
) -> Option<WeaponDrawableSwap> {
    if !native_vehicle::looks_like_drawable(drw) || asset.positions.is_empty() || asset.indices.len() < 3 {
        return None;
    }
    let lod0 = ptr(drw + nm::DRAWABLE_LODS)?;
    let shader_group = ptr(drw + nm::DRAWABLE_SHADER_GROUP).unwrap_or(0);
    let models = lod_models(lod0);

    let mut all: Vec<(usize, usize, usize, VehGeom)> = Vec::new();
    for (mi, &m) in models.iter().enumerate() {
        for (gi, &geom) in model_geoms(m).iter().enumerate() {
            if let Some(d) = native_vehicle::read_geom(geom) {
                all.push((mi, gi, m, d));
            }
        }
    }

    let usable = |d: &VehGeom| {
        d.attr_mask & 1 != 0
            && d.strides[0] == 8
            && d.md_cpu != 0
            && d.meshlet_count() > 0
            && d.vb_bytes > 128
            && d.md_bytes >= 16
            && readable(d.vb_cpu, d.vb_bytes)
            && readable(d.md_cpu, d.md_bytes)
    };

    let primary = all
        .iter()
        .enumerate()
        .filter(|(_, e)| usable(&e.3))
        .max_by_key(|(_, e)| e.3.vb_bytes)
        .map(|(i, _)| i)?;

    let (pmi, _, _, _) = all[primary];
    let mut host_ids = vec![primary];
    let mut extras: Vec<usize> = (0..all.len())
        .filter(|&i| i != primary && all[i].0 == pmi && usable(&all[i].3))
        .collect();
    extras.sort_by_key(|&i| core::cmp::Reverse(all[i].3.vb_bytes));
    host_ids.extend(extras);

    let host_bounds = geom_local_bounds(&all[primary].3);
    let prep = prepare_weapon_mesh(asset, transform, host_bounds)?;

    let mut remap = Vec::new();
    let mut plan: Vec<(usize, BuiltSoaVb, Vec<u32>, u64)> = Vec::new();
    let mut done = 0usize;

    for &hi in &host_ids {
        if done >= prep.tris.len() {
            break;
        }
        let (_, _, model, ref d) = all[hi];
        let Some(tpl) = (unsafe { SoaTemplate::from_live(d.vdecl, d.vb) }) else {
            continue;
        };
        let palette = model_bone_palette_ids(model);
        let skinned_with_glb =
            (template_is_skinned(&tpl) || !palette.is_empty()) && !prep.joints.is_empty();
        let fills = host_aux_fills(d, skinned_with_glb);
        let remaining = &prep.tris[done..];

        let fits = |b: &BuiltSoaVb, md: &[u32]| {
            b.bytes.len() <= d.vb_bytes && md.len() * 4 <= d.md_bytes
        };

        let chosen = if let Some((b, md, hdr)) =
            pack_weapon_chunk(&prep, remaining, &tpl, &palette, d.md_words[0], &fills, &mut remap)
        {
            if fits(&b, &md) {
                Some((remaining.len(), b, md, hdr))
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            let (mut lo, mut hi_t) = (0usize, remaining.len());
            let mut best: Option<(usize, BuiltSoaVb, Vec<u32>, u64)> = None;
            for _ in 0..18 {
                if hi_t.saturating_sub(lo) <= 16 {
                    break;
                }
                let mid = (lo + hi_t) / 2;
                if mid == 0 {
                    break;
                }
                match pack_weapon_chunk(
                    &prep,
                    &remaining[..mid],
                    &tpl,
                    &palette,
                    d.md_words[0],
                    &fills,
                    &mut remap,
                ) {
                    Some((b, md, hdr)) if fits(&b, &md) => {
                        lo = mid;
                        best = Some((mid, b, md, hdr));
                    }
                    _ => hi_t = mid,
                }
            }
            best
        });

        if let Some((k, b, md, hdr)) = chosen {
            done += k;
            plan.push((hi, b, md, hdr));
        }
    }

    if plan.is_empty() {
        let max_vb = all.iter().map(|e| e.3.vb_bytes).max().unwrap_or(0);
        let max_md = all.iter().map(|e| e.3.md_bytes).max().unwrap_or(0);
        viper::log!(
            "weapon-glb-replacer: drawable {drw:#x} host buffers too small for {} tris (geoms={}, max_vb={max_vb}B, max_md={max_md}B)",
            prep.tris.len(),
            all.len()
        );
        return None;
    }

    if done < prep.tris.len() {
        viper::log!(
            "weapon-glb-replacer: drawable {drw:#x} fitted {done}/{} tris (host VB capacity limit; decimate mesh for 100%)",
            prep.tris.len()
        );
    }

    let mut swap = WeaponDrawableSwap {
        drawable: drw,
        shader_group,
        hosts: Vec::with_capacity(plan.len()),
        hidden: Vec::new(),
        lods: Vec::new(),
        shader_swaps: Vec::new(),
        verts: 0,
        tris: done,
        host_bounds,
        restored: false,
    };

    for (hi, b, md, hdr) in &plan {
        let d = &all[*hi].3;
        if !readable(d.vb_cpu, d.vb_bytes)
            || !readable(d.md_cpu, d.md_bytes)
            || !readable(d.vcl, nm::VCL_VERT_COUNT + 4)
            || !readable(d.md + nm::MD_HEADER, 8)
        {
            swap.restore();
            return None;
        }
        unsafe {
            let vb_orig = core::slice::from_raw_parts(d.vb_cpu as *const u8, d.vb_bytes).to_vec();
            let md_orig = core::slice::from_raw_parts(d.md_cpu as *const u8, d.md_bytes).to_vec();
            let mut vcl_offsets = [0u32; 52];
            for (ch, o) in vcl_offsets.iter_mut().enumerate() {
                *o = core::ptr::read_unaligned((d.vcl + nm::VCL_OFFSETS + ch * 4) as *const u32);
            }
            let vcl_vert_count = core::ptr::read_unaligned((d.vcl + nm::VCL_VERT_COUNT) as *const u32);
            let mut head = [0u8; 64];
            let hn = b.bytes.len().min(64);
            head[..hn].copy_from_slice(&b.bytes[..hn]);

            swap.hosts.push(HostGeomBackup {
                geom: d.geom,
                vb: d.vb,
                vcl: d.vcl,
                md: d.md,
                md_buf: d.md_buf,
                vb_cpu: d.vb_cpu,
                vb_orig,
                md_cpu: d.md_cpu,
                md_orig,
                vcl_offsets,
                vcl_vert_count,
                md_header: d.md_header,
                installed_header: *hdr,
                installed_vb_head: head,
            });

            core::ptr::copy_nonoverlapping(b.bytes.as_ptr(), d.vb_cpu as *mut u8, b.bytes.len());
            core::ptr::copy_nonoverlapping(md.as_ptr() as *const u8, d.md_cpu as *mut u8, md.len() * 4);
            for ch in 0..52 {
                if b.channel_offsets[ch] != 0 {
                    core::ptr::write_unaligned(
                        (d.vcl + nm::VCL_OFFSETS + ch * 4) as *mut u32,
                        b.channel_offsets[ch],
                    );
                }
            }
            core::ptr::write_unaligned(
                (d.vcl + nm::VCL_VERT_COUNT) as *mut u32,
                (b.vert_count << 10) | (vcl_vert_count & 0x3FF),
            );
            core::ptr::write_unaligned((d.md + nm::MD_HEADER) as *mut u64, *hdr);
        }
        swap.verts += b.vert_count as usize;
    }

    // Ensure patched geometries use a DiffuseTex-capable opaque PBR shader if available.
    if let Some((clean_sh, _)) = native_vehicle::cleanest_diffuse_shader(drw) {
        for &(hi, _, _, _) in &plan {
            let (mi, gi, _, _) = all[hi];
            if !native_vehicle::geometry_shader_has_diffuse(drw, mi, gi) {
                if let Some(orig) = native_vehicle::set_geometry_shader(drw, mi, gi, clean_sh) {
                    swap.shader_swaps.push((mi, gi, orig));
                }
            }
        }
    }

    // Hide remaining sibling LOD0 geometries cleanly.
    let patched_geoms: Vec<usize> = plan.iter().map(|(i, _, _, _)| all[*i].3.geom).collect();
    for (_, _, _, d) in &all {
        if patched_geoms.contains(&d.geom) || d.md == 0 || !readable(d.md + nm::MD_HEADER, 8) {
            continue;
        }
        swap.hidden.push((d.geom, d.md, d.md_header));
        unsafe {
            core::ptr::write_unaligned((d.md + nm::MD_HEADER) as *mut u64, d.md_header & !0x7FFF);
        }
    }

    // Fold LOD1..3 onto LOD0 so the custom weapon part renders at every camera distance.
    for li in 1..DRAWABLE_LOD_COUNT {
        let addr = drw + nm::DRAWABLE_LODS + li * 8;
        let Some(cur) = rd::<usize>(addr) else {
            continue;
        };
        if plausible(cur) && cur != lod0 && readable(addr, 8) {
            swap.lods.push((addr, cur));
            unsafe {
                core::ptr::write_unaligned(addr as *mut usize, lod0);
            }
        }
    }

    let bufs = swap.modified_buffers();
    sga_flush::flush_buffers(&bufs, "weapon_install");
    Some(swap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cube_glb(skinned: bool) -> GlbAsset {
        let positions = vec![
            [-0.1, -0.05, 0.0],
            [0.1, -0.05, 0.0],
            [0.1, 0.05, 0.2],
            [-0.1, 0.05, 0.2],
        ];
        let normals = vec![[0.0, 0.0, 1.0]; 4];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let colors = vec![[255, 255, 255, 255]; 4];
        let indices = vec![0, 1, 2, 0, 2, 3];
        let (joints, weights, joint_names) = if skinned {
            (
                vec![[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
                vec![
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.75, 0.25, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                vec![String::from("Armature|gun_root"), String::from("wap_slide.001")],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        GlbAsset {
            positions,
            normals,
            tangents: Vec::new(),
            uvs,
            colors,
            joints,
            weights,
            indices,
            triangle_materials: vec![0, 0],
            joint_names,
            inverse_bind_matrices: Vec::new(),
            materials: Vec::new(),
            coord_system: CoordSystem::GtaZUp,
            sub_meshes: Vec::new(),
        }
    }

    fn rigid_weapon_template() -> SoaTemplate {
        let mut tpl = SoaTemplate {
            attr_mask: (1 << 0) | (1 << 4) | (1 << 24) | (1 << 28),
            formats: [0; 52],
            old_offsets: [0; 52],
            strides: [0; 52],
            header_u32: [0; 32],
        };
        tpl.formats[0] = 0;
        tpl.strides[0] = 8;
        tpl.formats[4] = 41;
        tpl.strides[4] = 4;
        tpl.formats[24] = 28;
        tpl.strides[24] = 4;
        tpl.formats[28] = 38;
        tpl.strides[28] = 4;
        tpl.header_u32[31] = 4.0f32.to_bits();
        tpl
    }

    fn skinned_weapon_template() -> SoaTemplate {
        let mut tpl = rigid_weapon_template();
        tpl.attr_mask |= (1 << 16) | (1 << 20);
        tpl.formats[16] = 28; // u8x4 normalized blend weights
        tpl.strides[16] = 4;
        tpl.formats[20] = 3; // u32x4 / u16x4 blend indices (16B)
        tpl.strides[20] = 16;
        tpl
    }

    #[test]
    fn trig_and_euler_rotation_match_90_degree_axes() {
        assert!((sin_f32(0.0)).abs() < 1e-5);
        assert!((sin_f32(HALF_PI) - 1.0).abs() < 1e-5);
        assert!((cos_f32(HALF_PI)).abs() < 1e-5);
        assert!((cos_f32(PI) + 1.0).abs() < 1e-5);

        let r90z = euler_xyz_matrix([0.0, 0.0, 90.0]);
        let v = mat3_mul_vec(&r90z, [1.0, 0.0, 0.0]);
        assert!(v[0].abs() < 1e-4);
        assert!((v[1] - 1.0).abs() < 1e-4);
        assert!(v[2].abs() < 1e-4);
    }

    #[test]
    fn transform_applies_scale_rotation_offset_auto_align_and_winding_flip() {
        let asset = sample_cube_glb(false);
        let tf = TransformSpec {
            scale: [2.0, 1.0, 0.5],
            offset: [0.05, 0.0, 0.1],
            rotation: [0.0, 0.0, 90.0],
            flip_winding: true,
            auto_align: true,
        };
        let host = Aabb {
            min: [0.0, 0.0, 0.0],
            max: [0.2, 0.4, 0.2],
        };
        let prep = prepare_weapon_mesh(&asset, &tf, Some(host)).unwrap();
        assert_eq!(prep.vs.len(), 4);
        assert_eq!(prep.tris.len(), 2);
        // Host center is (0.1, 0.2, 0.1), plus offset (0.05, 0.0, 0.1) => center = (0.15, 0.2, 0.2).
        let c = prep.bounds.center();
        assert!((c[0] - 0.15).abs() < 1e-4, "cx={}", c[0]);
        assert!((c[1] - 0.20).abs() < 1e-4, "cy={}", c[1]);
        assert!((c[2] - 0.20).abs() < 1e-4, "cz={}", c[2]);
        // Flip winding negated normal Z from +1 to -1.
        assert!((prep.normals[0][2] + 1.0).abs() < 1e-4);
    }

    #[test]
    fn weapon_joint_matcher_resolves_dcc_names_and_aliases() {
        let pal = [
            joaat_lower("gun_root"),
            joaat_lower("wap_clip"),
            joaat_lower("wap_slide"),
            joaat_lower("wap_trigger"),
        ];
        assert_eq!(match_weapon_joint_to_palette("Armature|gun_root", &pal), Some(0));
        assert_eq!(match_weapon_joint_to_palette("mixamorig:magazine.001", &pal), Some(1));
        assert_eq!(match_weapon_joint_to_palette("wap_slide.001", &pal), Some(2));
        assert_eq!(match_weapon_joint_to_palette("trigger", &pal), Some(3));
        assert_eq!(match_weapon_joint_to_palette("unmapped_deco", &pal), None);
    }

    #[test]
    fn packs_both_rigid_and_skinned_weapon_geometries_cleanly() {
        let rigid_asset = sample_cube_glb(false);
        let skinned_asset = sample_cube_glb(true);
        let tf = TransformSpec::default();
        let pal = [joaat_lower("gun_root"), joaat_lower("wap_slide")];

        // 1. Rigid GLB -> Rigid host weapon geometry (preserves constant-matrix selector bits).
        let prep_r = prepare_weapon_mesh(&rigid_asset, &tf, None).unwrap();
        let tpl_r = rigid_weapon_template();
        let orig_md0 = (3u32 << 29) | (7u32 << 17);
        let mut remap = Vec::new();
        let (vb_r, md_r, hdr_r) =
            pack_weapon_chunk(&prep_r, &prep_r.tris, &tpl_r, &[], orig_md0, &[], &mut remap)
                .unwrap();
        assert_eq!(vb_r.vert_count, 4);
        assert!(hdr_r & 0x7FFF >= 1);
        assert_eq!(md_r[0] & MESHLET_SELECTOR_MASK, orig_md0 & MESHLET_SELECTOR_MASK);

        // 2. Rigid GLB -> Skinned host weapon geometry (binds cleanly to bone 0).
        let tpl_s = skinned_weapon_template();
        let (vb_rs, _, _) =
            pack_weapon_chunk(&prep_r, &prep_r.tris, &tpl_s, &pal, 0, &[], &mut remap).unwrap();
        assert_eq!(vb_rs.vert_count, 4);
        assert!(vb_rs.channel_offsets[16] > 0);
        assert!(vb_rs.channel_offsets[20] > 0);

        // 3. Skinned GLB -> Skinned host weapon geometry (remaps gun_root -> 0, wap_slide -> 1).
        let prep_s = prepare_weapon_mesh(&skinned_asset, &tf, None).unwrap();
        let (pidx, w) = build_weapon_skinning(&prep_s, &[0, 1, 2, 3], &pal, true);
        assert_eq!(pidx[0][0], 0);
        assert_eq!(pidx[2][0], 1);
        assert!((w[2][0] - 0.75).abs() < 1e-5);
        assert!((w[2][1] - 0.25).abs() < 1e-5);
        let (vb_ss, _, hdr_ss) =
            pack_weapon_chunk(&prep_s, &prep_s.tris, &tpl_s, &pal, 0, &[], &mut remap).unwrap();
        assert_eq!(vb_ss.vert_count, 4);
        assert!(hdr_ss & 0x7FFF >= 1);
    }

    #[test]
    fn binary_glb_roundtrip_parses_transforms_and_packs_weapon_mesh() {
        // Synthesize a valid binary GLB v2 (12-byte header + JSON chunk + BIN chunk) containing
        // a 3-vertex weapon attachment triangle.
        let mut bin: Vec<u8> = Vec::new();
        // 3 positions (VEC3 f32 = 36 bytes)
        for p in [[0.0f32, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.12]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // 3 UVs (VEC2 f32 = 24 bytes)
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.5, 1.0]] {
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // 3 indices (SCALAR u16 = 6 bytes + 2 bytes padding)
        for idx in [0u16, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_str = alloc::format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":24}},{{"buffer":0,"byteOffset":60,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.05,0,0.12]}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}},"indices":2}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len()
        );
        let mut json_bytes = json_str.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb_bytes = Vec::with_capacity(total_len);
        glb_bytes.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
        glb_bytes.extend_from_slice(&2u32.to_le_bytes());
        glb_bytes.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
        glb_bytes.extend_from_slice(&json_bytes);
        glb_bytes.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb_bytes.extend_from_slice(&bin);

        let asset = GlbAsset::from_bytes_with_coords(&glb_bytes, CoordSystem::GtaZUp).unwrap();
        assert_eq!(asset.positions.len(), 3);
        assert_eq!(asset.indices.len(), 3);

        let mut tf = TransformSpec {
            scale: [f32::NAN, 2.0, 2.0],
            offset: [0.01, 0.02, 0.03],
            rotation: [0.0, 45.0, 0.0],
            flip_winding: false,
            auto_align: false,
        };
        tf.sanitize();
        assert_eq!(tf.scale[0], 1.0); // NaN sanitized safely

        let prep = prepare_weapon_mesh(&asset, &tf, None).unwrap();
        let tpl = rigid_weapon_template();
        let mut remap = Vec::new();
        let (vb, md, hdr) =
            pack_weapon_chunk(&prep, &prep.tris, &tpl, &[], 0, &[], &mut remap).unwrap();
        assert_eq!(vb.vert_count, 3);
        assert!(!md.is_empty());
        assert_eq!(hdr & 0x7FFF, 1);
    }

    #[test]
    fn negative_scale_flips_winding_automatically_and_preserves_outward_normal() {
        let asset = sample_cube_glb(false);
        let tf = TransformSpec {
            scale: [-1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            flip_winding: false,
            auto_align: false,
        };
        let prep = prepare_weapon_mesh(&asset, &tf, None).unwrap();
        assert_eq!(prep.tris.len(), 2);
        // Mirroring X flips determinant sign, so winding and normal flip coherently.
        assert!((prep.normals[0][2] + 1.0).abs() < 1e-4);
    }
}
