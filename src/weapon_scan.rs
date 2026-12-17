//! Live GTA VI weapon, weapon-component (`CWeapon` / `CObject` / sub-drawable), and archetype
//! drawable scanner + `equipped_weapon_hashes.txt` Blender bounds dumper (`#![no_std]` + `alloc`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use viper::native_mesh;
use viper::native_vehicle;
use viper::{Game, Vec3};
use viper_rt::engine::{self, Pool};
use viper_rt::layout::game::{self as g, native_mesh as nm};
use viper_rt::link::game_addr;

use crate::asset_store;
use crate::config::joaat_lower;
use crate::mesh_pack::{inspect_drawable_stats, Aabb};

const EQUIP_COMPONENT_SIG: [u8; 16] = [
    0x89, 0xC8, 0x25, 0x00, 0x00, 0x3E, 0x00, 0x3D, 0x00, 0x00, 0x06, 0x00, 0x75, 0x3A, 0x81, 0xE1,
];
const FRAG_INST_TYPE: usize = 0x1A8;
const FRAG_TYPE_DRAWABLE: usize = 0x18;
const WEAPON_INFO_MODEL_HASH: usize = 0x70;
const NEAR_WEAPON_RADIUS_SQ: f32 = 1.35 * 1.35;

/// Classification of a detected weapon / gun-part object or sub-drawable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartRole {
    EquippedMain,
    EquippedOffhand,
    WeaponComponent,
    WeaponSubDrawable,
    AttachedNearWeapon,
    ConfiguredWorldObject,
}

impl PartRole {
    pub const fn label(self) -> &'static str {
        match self {
            Self::EquippedMain => "Equipped Weapon (Main)",
            Self::EquippedOffhand => "Equipped Weapon (Off-hand)",
            Self::WeaponComponent => "Weapon Attachment (Component)",
            Self::WeaponSubDrawable => "Weapon Part (Sub-Drawable)",
            Self::AttachedNearWeapon => "Weapon Part / Attachment",
            Self::ConfiguredWorldObject => "World Weapon / Part",
        }
    }
}

/// Snapshot of one live weapon or weapon-component model discovered in memory.
#[derive(Clone, Debug)]
pub struct DetectedWeaponPart {
    pub model_hash: u64,
    /// Optional embedded RAGE9 asset name (e.g. `"w_ar_duke_01_stock_01"` read from `.#dr`/`.#ft`).
    pub asset_name: Option<String>,
    pub role: PartRole,
    pub object_ptr: usize,
    pub drawables: Vec<usize>,
    pub verts: u32,
    pub meshlets: u32,
    pub bones: usize,
    pub bounds: Option<Aabb>,
    pub dist_to_weapon: f32,
}

impl DetectedWeaponPart {
    pub fn hex_hash(&self) -> String {
        if (self.model_hash >> 32) != 0 {
            format!("0x{:016X}", self.model_hash)
        } else {
            format!("0x{:08X}", self.model_hash as u32)
        }
    }

    pub fn display_id(&self) -> String {
        match &self.asset_name {
            Some(name) => format!("{name} ({})", self.hex_hash()),
            None => self.hex_hash(),
        }
    }

    pub fn rig_label(&self) -> String {
        if self.bones == 0 {
            String::from("rigid")
        } else {
            format!("{} bones", self.bones)
        }
    }
}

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

/// Checks whether `cand` is either an `rmcDrawable*` directly or a `fragType*` holding one at `+0x18`.
fn push_drawable_or_frag(cand: usize, out: &mut Vec<usize>) {
    if !plausible(cand) {
        return;
    }
    if native_vehicle::looks_like_drawable(cand) {
        if !out.contains(&cand) {
            out.push(cand);
        }
        return;
    }
    if let Some(ft_drw) = ptr(cand + FRAG_TYPE_DRAWABLE) {
        if native_vehicle::looks_like_drawable(ft_drw) && !out.contains(&ft_drw) {
            out.push(ft_drw);
        }
    }
}

/// Collects every distinct, valid `rmcDrawable*` reachable from a live `CObject*`:
/// - `CDrawHandler + 0x08` (`DH_DRAWABLE`)
/// - Direct `rmcDrawable*` / `fragType*` fields in `CDrawHandler` (`+0x08..0x380`)
/// - 1-level component/attachment drawable tables pointed to by `CDrawHandler` (e.g. modular
///   weapon render-data tables holding stock, barrel, magazine, scope, suppressor drawables!)
/// - `fragInst -> fragType + 0x18` (and inline frag drawables)
pub fn object_drawables(obj_ptr: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if !plausible(obj_ptr) || !readable(obj_ptr, 0xB8) {
        return out;
    }

    if let Some(dh) = ptr(obj_ptr + g::ENTITY_DRAWABLE) {
        if let Some(d) = ptr(dh + nm::DH_DRAWABLE) {
            push_drawable_or_frag(d, &mut out);
        }
        for off in (0x08..0x380).step_by(8) {
            let Some(p) = ptr(dh + off) else {
                continue;
            };
            let before = out.len();
            push_drawable_or_frag(p, &mut out);
            if out.len() == before {
                // Probe 1-level pointer arrays `{ T** ptr, u16 count }` (up to 32 entries)
                // used by modular weapon draw handlers for attached part drawables.
                if let Some(cnt) = rd::<u16>(dh + off + 8) {
                    if (1..=32).contains(&cnt) && readable(p, (cnt as usize) * 8) {
                        for i in 0..cnt as usize {
                            if let Some(elem) = ptr(p + i * 8) {
                                push_drawable_or_frag(elem, &mut out);
                                // Also handle `{ ..., rmcDrawable* }` entry structs (stride 0x10..0x60)
                                if let Some(inner) = ptr(elem + 0x08) {
                                    push_drawable_or_frag(inner, &mut out);
                                }
                                if let Some(inner) = ptr(elem + 0x18) {
                                    push_drawable_or_frag(inner, &mut out);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(phys) = ptr(obj_ptr + g::entity::PHYSICS_INST) {
        if let Some(ft) = ptr(phys + FRAG_INST_TYPE) {
            push_drawable_or_frag(ft, &mut out);
            for d in native_vehicle::frag_type_drawables(ft) {
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
    }

    out
}

/// Probes a loaded `CBaseModelInfo*` / `fwArchetype*` for a resident `rmcDrawable*` pointer.
pub fn archetype_drawables(model_hash: u64) -> Vec<usize> {
    let mut out = Vec::new();
    if !viper_rt::link::is_linked() || model_hash == 0 {
        return out;
    }
    let arch = engine::archetype_ptr(model_hash);
    if !plausible(arch) || !readable(arch, 0x140) {
        return out;
    }
    for off in (0x20..0x120).step_by(8) {
        if let Some(cand) = ptr(arch + off) {
            push_drawable_or_frag(cand, &mut out);
        }
    }
    out
}

/// Resolves an object handle word (`idx | gen`) from `EQUIP_COMPONENT` into a live `CObject*`.
fn resolve_object_handle(h: u32) -> Option<usize> {
    if (h & 0x1FFFF) == 0x1FFFF {
        return None;
    }
    let pool = ptr(game_addr(g::OBJECT_POOL))?;
    let idx = (h & 0x1FFFF) as usize;
    let flags_arr = ptr(pool + 40)?;
    let flags = rd::<u32>(flags_arr + 4 * idx)?;
    let mask = rd::<u32>(pool + 48)?;
    if (mask & !flags) != 0 || (flags & 0x7FE_0000) != (h & 0xFFFE_0000) {
        return None;
    }
    let base = ptr(pool)?;
    let stride = rd::<u32>(pool + 8)? as usize;
    if stride == 0 {
        return None;
    }
    let obj = base.checked_add(stride.checked_mul(idx)?)?;
    plausible(obj).then_some(obj)
}

/// Resolves the player's currently equipped right-hand (and optional off-hand) `CObject*` pointers.
fn equipped_hand_objects(ped_ptr: usize) -> (Option<usize>, Option<usize>) {
    if !viper_rt::link::is_linked() || !plausible(ped_ptr) {
        return (None, None);
    }
    let eq_fn_addr = game_addr(g::EQUIP_COMPONENT.rva);
    let Some(sig) = rd::<[u8; 16]>(eq_fn_addr) else {
        return (None, None);
    };
    if sig != EQUIP_COMPONENT_SIG {
        return (None, None);
    }
    let Some(ent_id) = rd::<u32>(ped_ptr + g::entity::ID) else {
        return (None, None);
    };
    let eq = unsafe {
        let f: extern "C" fn(u32) -> usize = core::mem::transmute(eq_fn_addr);
        f(ent_id)
    };
    if !plausible(eq) {
        return (None, None);
    }
    let right = ptr(eq + g::EQUIP_CURRENT_RIGHT)
        .and_then(|rec| rd::<u32>(rec + 0x18))
        .and_then(resolve_object_handle);
    let left = ptr(eq + g::EQUIP_CURRENT_RIGHT + 8)
        .and_then(|rec| rd::<u32>(rec + 0x18))
        .and_then(resolve_object_handle)
        .filter(|&l| Some(l) != right);
    (right, left)
}

/// Result of walking `CWeapon*` and its `CWeaponComponent*` array: both child `CObject*`s and
/// direct attachment `rmcDrawable*` pointers.
struct WeaponComponentWalk {
    objects: Vec<usize>,
    direct_drawables: Vec<usize>,
}

/// Resolves the live `CWeapon*` of the ped's right hand (slot 0) and walks it for BOTH:
/// - `CWeaponComponent::m_pObject` (`CObject*` in `Pool::Objects`), AND
/// - Direct `rmcDrawable*` / `fragType*` pointers held by `CWeapon` or its `CWeaponComponent*`s.
fn walk_cweapon_components(ped_ptr: usize) -> WeaponComponentWalk {
    let mut out = WeaponComponentWalk {
        objects: Vec::new(),
        direct_drawables: Vec::new(),
    };
    if !viper_rt::link::is_linked() || !plausible(ped_ptr) {
        return out;
    }
    let wm_addr = game_addr(g::PED_WEAPON_MGR_COMPONENT.rva);
    let get_cw_addr = game_addr(g::EQUIP_SLOTS_GET_CWEAPON.rva);
    if !readable(wm_addr, 16) || !readable(get_cw_addr, 16) {
        return out;
    }
    let Some(ent_id) = rd::<u32>(ped_ptr + g::entity::ID) else {
        return out;
    };
    let wm = unsafe {
        let f: extern "C" fn(u32) -> usize = core::mem::transmute(wm_addr);
        f(ent_id)
    };
    if !plausible(wm) {
        return out;
    }
    let cweapon = unsafe {
        let f: extern "C" fn(usize, u32) -> usize = core::mem::transmute(get_cw_addr);
        f(wm + g::WEAPON_MGR_EQUIP_SLOTS, 0)
    };
    if !plausible(cweapon) || !readable(cweapon, 0x240) {
        return out;
    }

    let check_ptr = |cand: usize, objs: &mut Vec<usize>, drws: &mut Vec<usize>| {
        if !plausible(cand) {
            return;
        }
        if Pool::Objects.slot_of(cand).is_some() {
            if !objs.contains(&cand) {
                objs.push(cand);
            }
        } else {
            push_drawable_or_frag(cand, drws);
        }
    };

    for off in (0x08..0x230).step_by(8) {
        let Some(p) = ptr(cweapon + off) else {
            continue;
        };
        check_ptr(p, &mut out.objects, &mut out.direct_drawables);
        // Check `rage::atArray<CWeaponComponent*>` (`{ T** ptr, u16 count, u16 cap }`, 1..=32).
        if let Some(cnt) = rd::<u16>(cweapon + off + 8) {
            if (1..=32).contains(&cnt) && readable(p, (cnt as usize) * 8) {
                for ci in 0..cnt as usize {
                    if let Some(comp) = ptr(p + ci * 8) {
                        check_ptr(comp, &mut out.objects, &mut out.direct_drawables);
                        if readable(comp, 0xC0) {
                            for coff in (0x08..0xB8).step_by(8) {
                                if let Some(sub) = ptr(comp + coff) {
                                    check_ptr(sub, &mut out.objects, &mut out.direct_drawables);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Resolves the `CWeaponInfo::m_ModelHash` (`*(info + 0x70)`) for the currently equipped weapon.
pub fn equipped_weapon_info_model_hash(g: &Game<'_>) -> (Option<u32>, Option<u32>) {
    let Ok(me) = g.player() else {
        return (None, None);
    };
    let Ok(Some(w)) = me.weapon_in_hand() else {
        return (None, None);
    };
    let w_hash = w.hash();
    if !viper_rt::link::is_linked() {
        return (Some(w_hash), None);
    }
    let find_addr = game_addr(g::WEAPON_INFO_FIND.rva);
    if !readable(find_addr, 16) {
        return (Some(w_hash), None);
    }
    let info = unsafe {
        let f: extern "C" fn(u32) -> usize = core::mem::transmute(find_addr);
        f(w_hash)
    };
    if !plausible(info) {
        return (Some(w_hash), None);
    }
    let mhash = rd::<u32>(info + WEAPON_INFO_MODEL_HASH).filter(|&h| h != 0);
    (Some(w_hash), mhash)
}

fn push_part_for_drawable(
    parts: &mut Vec<DetectedWeaponPart>,
    fallback_hash: u64,
    role: PartRole,
    obj_ptr: usize,
    drw: usize,
    dist: f32,
) {
    let asset_name = asset_store::live_drawable_name(drw);
    // Prefer the embedded asset's own JOAAT hash when this is a distinct sub-drawable on a
    // modular weapon (e.g. `w_ar_duke_01_stock_01` attached to the main rifle CObject),
    // otherwise keep the entity's model hash.
    let model_hash = if role == PartRole::WeaponSubDrawable || fallback_hash == 0 {
        asset_name
            .as_deref()
            .map(|n| joaat_lower(n) as u64)
            .filter(|&h| h != 0)
            .unwrap_or(fallback_hash)
    } else {
        fallback_hash
    };
    if model_hash == 0 && asset_name.is_none() {
        return;
    }

    if let Some(existing) = parts.iter_mut().find(|p| {
        (asset_name.is_some() && p.asset_name == asset_name)
            || (asset_name.is_none() && p.model_hash == model_hash)
    }) {
        if !existing.drawables.contains(&drw) {
            existing.drawables.push(drw);
        }
        return;
    }

    let (verts, meshlets, bones, bounds) = inspect_drawable_stats(drw);
    parts.push(DetectedWeaponPart {
        model_hash,
        asset_name,
        role,
        object_ptr: obj_ptr,
        drawables: alloc::vec![drw],
        verts,
        meshlets,
        bones,
        bounds,
        dist_to_weapon: dist,
    });
}

/// Scans the player's currently equipped weapon AND every attached component / sub-drawable /
/// nearby weapon part, recording both exact model hash AND embedded RAGE9 asset name!
pub fn scan_equipped_weapon_parts(g: &Game<'_>) -> Vec<DetectedWeaponPart> {
    let Ok(me) = g.player() else {
        return Vec::new();
    };
    let ped_ptr = me.entity().address();
    let ped_pos = me.position().unwrap_or(Vec3::ZERO);

    let (right_obj, left_obj) = equipped_hand_objects(ped_ptr);
    let walk = walk_cweapon_components(ped_ptr);

    let anchor_pos = right_obj
        .map(|o| unsafe { engine::position(o) })
        .unwrap_or(ped_pos);

    let mut raw_objs: Vec<(usize, PartRole, f32)> = Vec::new();
    let mut add_obj = |obj: usize, role: PartRole, dist: f32| {
        if !plausible(obj) || raw_objs.iter().any(|&(o, _, _)| o == obj) {
            return;
        }
        raw_objs.push((obj, role, dist));
    };

    if let Some(ro) = right_obj {
        add_obj(ro, PartRole::EquippedMain, 0.0);
    }
    if let Some(lo) = left_obj {
        let d = (unsafe { engine::position(lo) } - anchor_pos).length();
        add_obj(lo, PartRole::EquippedOffhand, d);
    }
    for co in walk.objects {
        let d = (unsafe { engine::position(co) } - anchor_pos).length();
        add_obj(co, PartRole::WeaponComponent, d);
    }

    for obj in Pool::Objects.live() {
        if unsafe { engine::is_pickup(obj) } {
            continue;
        }
        let pos = unsafe { engine::position(obj) };
        let dx = pos.x - anchor_pos.x;
        let dy = pos.y - anchor_pos.y;
        let dz = pos.z - anchor_pos.z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= NEAR_WEAPON_RADIUS_SQ {
            let d = viper::glb::sqrt_f32(d2);
            add_obj(obj, PartRole::AttachedNearWeapon, d);
        }
    }

    let mut parts: Vec<DetectedWeaponPart> = Vec::new();
    for (obj, role, dist) in raw_objs {
        let model_hash = unsafe { engine::model_of(obj) };
        if model_hash == 0 {
            continue;
        }
        let drws = object_drawables(obj);
        if drws.is_empty() {
            continue;
        }
        for (di, &drw) in drws.iter().enumerate() {
            let eff_role = if di == 0 {
                role
            } else {
                PartRole::WeaponSubDrawable
            };
            push_part_for_drawable(&mut parts, model_hash, eff_role, obj, drw, dist);
        }
    }

    // Direct drawables found on `CWeapon` / `CWeaponComponent` (modular gun parts without a separate CObject).
    for drw in walk.direct_drawables {
        push_part_for_drawable(&mut parts, 0, PartRole::WeaponSubDrawable, 0, drw, 0.0);
    }

    // Probe CWeaponInfo model hash archetype as well.
    if let (_, Some(info_mhash)) = equipped_weapon_info_model_hash(g) {
        let h64 = info_mhash as u64;
        if !parts
            .iter()
            .any(|p| p.model_hash == h64 || (p.model_hash as u32) == info_mhash)
        {
            for drw in archetype_drawables(h64) {
                push_part_for_drawable(&mut parts, h64, PartRole::EquippedMain, 0, drw, 0.0);
            }
        }
    }

    parts
}

/// Finds every resident `(model_hash, drawable_ptr, embedded_name)` across all live
/// `Pool::Objects` entities matching `pred(model_hash, embedded_name)`.
pub fn collect_matching_world_drawables(
    pred: impl Fn(u64, Option<&str>) -> bool,
) -> Vec<(u64, usize, Option<String>)> {
    let mut out: Vec<(u64, usize, Option<String>)> = Vec::new();
    for obj in Pool::Objects.live() {
        let h = unsafe { engine::model_of(obj) };
        if h == 0 {
            continue;
        }
        // Fast pre-check by hash first; if not matched, inspect drawables only when object is
        // close or has an interesting weapon/component archetype, OR check drawables directly
        // when `pred(h, None)` hits.
        if pred(h, None) {
            for drw in object_drawables(obj) {
                if !out.iter().any(|&(_, d, _)| d == drw) {
                    let ename = asset_store::live_drawable_name(drw);
                    out.push((h, drw, ename));
                }
            }
        }
    }
    out
}

/// Formats `equipped_weapon_hashes.txt` with every detected weapon & attachment hash, embedded
/// asset name, rig info, exact `[min..max]` + size bounds in meters (for Blender export), and
/// copy-pasteable TOML snippets!
pub fn format_equipped_dump(
    weapon_hash: Option<u32>,
    weapon_model_hash: Option<u32>,
    parts: &[DetectedWeaponPart],
) -> String {
    let mut s = String::new();
    s.push_str("# Weapon GLB Replacer — Equipped Weapon & Attachment Hashes\n");
    s.push_str("# Use these model names or hex hashes in <game>\\mods\\weapon_models.toml\n");
    s.push_str("# Place custom .glb meshes in <game>\\mods\\weapon_models\\\n");
    s.push_str("# Coordinate system: GTA Z-up (glTF Y-up is automatically converted on load).\n\n");

    match weapon_hash {
        Some(wh) => {
            let _ = writeln!(s, "Equipped Weapon Hash : 0x{wh:08X}");
        }
        None => {
            s.push_str("Equipped Weapon Hash : (unarmed / none detected)\n");
        }
    }
    if let Some(wmh) = weapon_model_hash {
        let _ = writeln!(s, "CWeaponInfo ModelHash: 0x{wmh:08X}");
    }
    let _ = writeln!(s, "Detected Parts       : {}\n", parts.len());

    for (i, p) in parts.iter().enumerate() {
        let _ = writeln!(
            s,
            "[{:02}] {}  |  Role: {}  |  Verts: {}  |  Meshlets: {}  |  Rig: {}",
            i + 1,
            p.display_id(),
            p.role.label(),
            p.verts,
            p.meshlets,
            p.rig_label()
        );
        if let Some(b) = p.bounds {
            let sz = b.size();
            let c = b.center();
            let _ = writeln!(
                s,
                "     Bounds (meters) : min=[{:.4}, {:.4}, {:.4}]  max=[{:.4}, {:.4}, {:.4}]",
                b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]
            );
            let _ = writeln!(
                s,
                "     Size / Center   : size=[{:.4}, {:.4}, {:.4}] m  center=[{:.4}, {:.4}, {:.4}] m",
                sz[0], sz[1], sz[2], c[0], c[1], c[2]
            );
        } else {
            s.push_str("     Bounds (meters) : (unavailable)\n");
        }
        let _ = writeln!(
            s,
            "     Drawables       : {} (primary={:#x})\n",
            p.drawables.len(),
            p.drawables.first().copied().unwrap_or(0)
        );
    }

    if !parts.is_empty() {
        s.push_str("# --- Copy-pasteable weapon_models.toml snippets ---\n");
        for p in parts {
            let _ = writeln!(s, "\n# {}", p.role.label());
            s.push_str("[[replace]]\n");
            if let Some(ref name) = p.asset_name {
                let _ = writeln!(s, "model = \"{name}\"");
                let _ = writeln!(s, "# hash = \"{}\"", p.hex_hash());
                let _ = writeln!(s, "glb = \"{name}.glb\"");
            } else {
                let _ = writeln!(s, "hash = \"{}\"", p.hex_hash());
                let _ = writeln!(s, "glb = \"part_{:08x}.glb\"", p.model_hash as u32);
            }
            s.push_str("scale = [1.0, 1.0, 1.0]\n");
            s.push_str("offset = [0.0, 0.0, 0.0]\n");
            s.push_str("rotation = [0.0, 0.0, 0.0]\n");
            s.push_str("flip_winding = false\n");
            s.push_str("enabled = true\n");
        }
    }

    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equipped_dump_formats_hashes_names_bounds_and_toml_snippets() {
        let parts = alloc::vec![
            DetectedWeaponPart {
                model_hash: 0x1234_5678,
                asset_name: Some(String::from("w_ar_duke_01")),
                role: PartRole::EquippedMain,
                object_ptr: 0x1000_0000,
                drawables: alloc::vec![0x2000_0000],
                verts: 1420,
                meshlets: 18,
                bones: 5,
                bounds: Some(Aabb {
                    min: [-0.02, -0.10, -0.05],
                    max: [0.02, 0.25, 0.12],
                }),
                dist_to_weapon: 0.0,
            },
            DetectedWeaponPart {
                model_hash: joaat_lower("w_ar_duke_01_stock_01") as u64,
                asset_name: Some(String::from("w_ar_duke_01_stock_01")),
                role: PartRole::WeaponSubDrawable,
                object_ptr: 0x1000_0000,
                drawables: alloc::vec![0x2000_1000],
                verts: 320,
                meshlets: 4,
                bones: 0,
                bounds: Some(Aabb {
                    min: [-0.015, -0.32, -0.04],
                    max: [0.015, -0.10, 0.05],
                }),
                dist_to_weapon: 0.0,
            },
        ];

        let text = format_equipped_dump(Some(0x1B06_D571), Some(0x1234_5678), &parts);
        assert!(text.contains("0x1B06D571"));
        assert!(text.contains("0x12345678"));
        assert!(text.contains("w_ar_duke_01_stock_01"));
        assert!(text.contains("model = \"w_ar_duke_01_stock_01\""));
        assert!(text.contains("glb = \"w_ar_duke_01_stock_01.glb\""));
        assert!(text.contains("5 bones"));
        assert!(text.contains("rigid"));
        assert!(text.contains("size=[0.0400, 0.3500, 0.1700]"));
    }
}
