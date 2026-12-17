//! Multi-material UV Texture Atlas builder for `.glb` / `.vrm` avatars (`#![no_std]` + `alloc`).
//!
//! Decodes ALL active materials in a `.glb` / `.vrm` (both embedded `baseColorTexture` PNG/JPEG
//! modulated by `baseColorFactor` AND solid `baseColorFactor` fallback tiles for untextured
//! materials like eyes, claws, or fluff), packs them into a power-of-two RGBA8 atlas (`1024x1024`
//! 2x2 or `2048x2048` 4x4) with 4-pixel edge bleed gutters to prevent mipmap/bilinear seams, and
//! remaps per-triangle UVs safely (splitting seam vertices shared across different materials so
//! neither material clobbers the other's UVs). Also packs a matching Normal Map Atlas whenever
//! any active material supplies `normal_image`.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use viper::glb::GlbAsset;

use crate::tex_decode::{self, DecodedTexture};

/// Edge-bleed gutter (pixels on each of the 4 sides of every atlas cell).
pub const ATLAS_PAD_PX: u32 = 4;
/// Maximum distinct materials packed into the 4x4 atlas.
pub const MAX_ATLAS_MATERIALS: usize = 16;

/// Packed multi-material atlas output ready for `Game::create_texture` and native mesh swap.
#[derive(Clone, Debug)]
pub struct MaterialAtlasResult {
    /// Asset with UVs remapped into the packed atlas (and seam vertices split cleanly).
    pub asset: GlbAsset,
    /// Packed RGBA8 diffuse atlas (`width`, `height`, `width * height * 4` bytes).
    pub diffuse: Option<(u32, u32, Vec<u8>)>,
    /// Optional packed RGBA8 normal atlas (present when >= 1 active material had `normal_image`).
    pub normal: Option<(u32, u32, Vec<u8>)>,
    /// Number of distinct active materials packed into the atlas.
    pub material_count: usize,
    /// Number of materials whose embedded PNG/JPEG texture was decoded.
    pub decoded_textures: usize,
    /// Number of seam vertices duplicated because they were shared across >= 2 materials.
    pub split_verts: usize,
    /// Grid side (`1`, `2`, or `4`).
    pub grid_side: u32,
}

#[derive(Clone, Copy, Debug)]
struct TileRect {
    u_min: f32,
    v_min: f32,
    u_span: f32,
    v_span: f32,
}

#[inline]
fn floor_f32(x: f32) -> f32 {
    let i = x as i64 as f32;
    if x < i { i - 1.0 } else { i }
}

/// Wraps an arbitrary UV coordinate cleanly into `[0.0, 1.0]`, preserving exact `0.0` and `1.0`
/// edge coordinates while folding repeating tiled UVs (`1.25 -> 0.25`, `-0.25 -> 0.75`).
#[inline]
pub fn wrap_uv_01(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    if (0.0..=1.0).contains(&x) {
        return x;
    }
    let f = x - floor_f32(x);
    if f <= 0.0 && x > 0.0 {
        1.0
    } else {
        f.clamp(0.0, 1.0)
    }
}

#[inline]
fn factor_to_rgba8(f: [f32; 4]) -> [u8; 4] {
    let c = |v: f32| -> u8 {
        if !v.is_finite() {
            255
        } else {
            ((v.clamp(0.0, 1.0) * 255.0) + 0.5) as u8
        }
    };
    [c(f[0]), c(f[1]), c(f[2]), c(f[3])]
}

/// Bilinearly resamples `src` to exact `(dst_w, dst_h)` and optionally modulates RGB by `factor`.
fn resample_tile(src: &DecodedTexture, dst_w: u32, dst_h: u32, factor: Option<[f32; 4]>) -> Vec<[u8; 4]> {
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let (fr, fg, fb, fa) = match factor {
        Some(f) => (
            f[0].clamp(0.0, 1.0),
            f[1].clamp(0.0, 1.0),
            f[2].clamp(0.0, 1.0),
            f[3].clamp(0.0, 1.0),
        ),
        None => (1.0, 1.0, 1.0, 1.0),
    };
    let modulate = (fr - 1.0).abs() > 1e-3
        || (fg - 1.0).abs() > 1e-3
        || (fb - 1.0).abs() > 1e-3
        || (fa - 1.0).abs() > 1e-3;

    let mut out = vec![[255u8; 4]; dw * dh];
    for dy in 0..dh {
        let sy_f = if dh == 1 {
            0.0
        } else {
            ((dy as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32)
        };
        let y0 = sy_f as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = sy_f - (y0 as f32);

        for dx in 0..dw {
            let sx_f = if dw == 1 {
                0.0
            } else {
                ((dx as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32)
            };
            let x0 = sx_f as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = sx_f - (x0 as f32);

            let p00 = src.pixels[y0 * sw + x0];
            let p10 = src.pixels[y0 * sw + x1];
            let p01 = src.pixels[y1 * sw + x0];
            let p11 = src.pixels[y1 * sw + x1];

            let mut px = [0u8; 4];
            let mul = [fr, fg, fb, fa];
            for ch in 0..4 {
                let top = p00[ch] as f32 * (1.0 - tx) + p10[ch] as f32 * tx;
                let bot = p01[ch] as f32 * (1.0 - tx) + p11[ch] as f32 * tx;
                let mut val = top * (1.0 - ty) + bot * ty;
                if modulate {
                    val *= mul[ch];
                }
                px[ch] = (val.clamp(0.0, 255.0) + 0.5) as u8;
            }
            out[dy * dw + dx] = px;
        }
    }
    out
}

/// Blits `tile` (`inner_w x inner_h`) into `atlas` (`atlas_w x atlas_h`) at cell `(cell_x, cell_y)`
/// with `pad` pixels of clamped edge bleed on all 4 sides + corners.
fn blit_tile_with_bleed(
    atlas: &mut [u8],
    atlas_w: u32,
    cell_x: u32,
    cell_y: u32,
    cell_size: u32,
    pad: u32,
    tile: &[[u8; 4]],
    inner_w: u32,
    inner_h: u32,
) {
    let aw = atlas_w as usize;
    let iw = inner_w.max(1) as i32;
    let ih = inner_h.max(1) as i32;
    let p = pad as i32;
    let cs = cell_size as i32;

    for ly in 0..cs {
        let sy = (ly - p).clamp(0, ih - 1) as usize;
        let dst_y = (cell_y as usize) + (ly as usize);
        for lx in 0..cs {
            let sx = (lx - p).clamp(0, iw - 1) as usize;
            let dst_x = (cell_x as usize) + (lx as usize);
            let px = tile[sy * (inner_w as usize) + sx];
            let off = (dst_y * aw + dst_x) * 4;
            atlas[off..off + 4].copy_from_slice(&px);
        }
    }
}

/// Packs all active materials of `asset` into a single power-of-two diffuse atlas (and optional
/// normal atlas) and remaps all triangle UVs cleanly into their material tile rect.
pub fn build_material_atlas(asset: &GlbAsset) -> MaterialAtlasResult {
    let tri_count = asset.indices.len() / 3;
    if asset.materials.is_empty() || tri_count == 0 {
        return MaterialAtlasResult {
            asset: asset.clone(),
            diffuse: None,
            normal: None,
            material_count: 0,
            decoded_textures: 0,
            split_verts: 0,
            grid_side: 1,
        };
    }

    // Count triangles per material index (including `u16::MAX` unassigned fallback if present).
    let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
    for ti in 0..tri_count {
        let mi = asset.triangle_materials.get(ti).copied().unwrap_or(0);
        let effective = if (mi as usize) < asset.materials.len() { mi } else { 0 };
        *counts.entry(effective).or_insert(0) += 1;
    }

    // Sort active materials by triangle count descending (deterministic tie-break by index),
    // capped at `MAX_ATLAS_MATERIALS`.
    let mut active_mats: Vec<(u16, usize)> = counts.into_iter().collect();
    active_mats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if active_mats.len() > MAX_ATLAS_MATERIALS {
        active_mats.truncate(MAX_ATLAS_MATERIALS);
    }

    // Single-material fast path: decode at up to 1024x1024 without touching UVs!
    if active_mats.len() <= 1 {
        let mi = active_mats.first().map(|&(m, _)| m as usize).unwrap_or(0);
        let mat = &asset.materials[mi];
        let mut decoded_textures = 0usize;
        let diffuse = if let Some(ref img) = mat.base_color_image {
            if let Some(dec) = tex_decode::decode_image_rgba8_max(&img.bytes, 1024) {
                decoded_textures += 1;
                let pixels = resample_tile(&dec, dec.width, dec.height, Some(mat.base_color_factor));
                let mut rgba = Vec::with_capacity(pixels.len() * 4);
                for px in pixels {
                    rgba.extend_from_slice(&px);
                }
                Some((dec.width, dec.height, rgba))
            } else {
                None
            }
        } else {
            let solid = factor_to_rgba8(mat.base_color_factor);
            let mut rgba = Vec::with_capacity(16 * 4);
            for _ in 0..16 {
                rgba.extend_from_slice(&solid);
            }
            Some((4, 4, rgba))
        };
        let normal = mat.normal_image.as_ref().and_then(|img| {
            let dec = tex_decode::decode_image_rgba8_max(&img.bytes, 1024)?;
            let mut rgba = Vec::with_capacity(dec.pixels.len() * 4);
            for px in dec.pixels {
                rgba.extend_from_slice(&px);
            }
            Some((dec.width, dec.height, rgba))
        });
        return MaterialAtlasResult {
            asset: asset.clone(),
            diffuse,
            normal,
            material_count: 1,
            decoded_textures,
            split_verts: 0,
            grid_side: 1,
        };
    }

    // Multi-material atlas path: 2..=4 -> 2x2 inside 1024x1024; 5..=16 -> 4x4 inside 2048x2048.
    let (grid_side, atlas_dim) = if active_mats.len() <= 4 {
        (2u32, 1024u32)
    } else {
        (4u32, 2048u32)
    };
    let cell_size = atlas_dim / grid_side; // 512 px per material cell!
    let pad = ATLAS_PAD_PX;
    let inner_size = cell_size - pad * 2; // 504 px usable inner texture

    let mut diffuse_atlas = vec![0u8; (atlas_dim as usize) * (atlas_dim as usize) * 4];
    let any_normal = active_mats.iter().any(|&(m, _)| asset.materials[m as usize].normal_image.is_some());
    let mut normal_atlas = any_normal.then(|| {
        let mut buf = vec![0u8; (atlas_dim as usize) * (atlas_dim as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 128, 255, 255]);
        }
        buf
    });

    let mut mat_to_tile: BTreeMap<u16, u16> = BTreeMap::new();
    let mut tile_rects: Vec<TileRect> = Vec::with_capacity(active_mats.len());
    let mut decoded_textures = 0usize;

    for (tile_i, &(mat_idx, _)) in active_mats.iter().enumerate() {
        mat_to_tile.insert(mat_idx, tile_i as u16);
        let col = (tile_i as u32) % grid_side;
        let row = (tile_i as u32) / grid_side;
        let cell_x = col * cell_size;
        let cell_y = row * cell_size;

        let mat = &asset.materials[mat_idx as usize];
        let tile_px = if let Some(ref img) = mat.base_color_image {
            if let Some(dec) = tex_decode::decode_image_rgba8_max(&img.bytes, inner_size) {
                decoded_textures += 1;
                resample_tile(&dec, inner_size, inner_size, Some(mat.base_color_factor))
            } else {
                vec![factor_to_rgba8(mat.base_color_factor); (inner_size * inner_size) as usize]
            }
        } else {
            vec![factor_to_rgba8(mat.base_color_factor); (inner_size * inner_size) as usize]
        };

        blit_tile_with_bleed(
            &mut diffuse_atlas,
            atlas_dim,
            cell_x,
            cell_y,
            cell_size,
            pad,
            &tile_px,
            inner_size,
            inner_size,
        );

        if let Some(ref mut natlas) = normal_atlas {
            let n_px = if let Some(ref nimg) = mat.normal_image {
                if let Some(dec) = tex_decode::decode_image_rgba8_max(&nimg.bytes, inner_size) {
                    resample_tile(&dec, inner_size, inner_size, None)
                } else {
                    vec![[128u8, 128, 255, 255]; (inner_size * inner_size) as usize]
                }
            } else {
                vec![[128u8, 128, 255, 255]; (inner_size * inner_size) as usize]
            };
            blit_tile_with_bleed(
                natlas,
                atlas_dim,
                cell_x,
                cell_y,
                cell_size,
                pad,
                &n_px,
                inner_size,
                inner_size,
            );
        }

        let inv_dim = 1.0 / (atlas_dim as f32);
        tile_rects.push(TileRect {
            u_min: (cell_x + pad) as f32 * inv_dim,
            v_min: (cell_y + pad) as f32 * inv_dim,
            u_span: (inner_size as f32) * inv_dim,
            v_span: (inner_size as f32) * inv_dim,
        });
    }

    // Remap every triangle's vertex UVs into its material's tile rect, splitting vertices cleanly
    // whenever a vertex is shared across two distinct materials!
    let (remapped_asset, split_verts) = remap_asset_uvs_to_atlas(asset, &mat_to_tile, &tile_rects);

    MaterialAtlasResult {
        asset: remapped_asset,
        diffuse: Some((atlas_dim, atlas_dim, diffuse_atlas)),
        normal: normal_atlas.map(|n| (atlas_dim, atlas_dim, n)),
        material_count: active_mats.len(),
        decoded_textures,
        split_verts,
        grid_side,
    }
}

fn remap_asset_uvs_to_atlas(
    asset: &GlbAsset,
    mat_to_tile: &BTreeMap<u16, u16>,
    tile_rects: &[TileRect],
) -> (GlbAsset, usize) {
    let orig_n = asset.positions.len();
    let has_normals = asset.normals.len() == orig_n;
    let has_tangents = asset.tangents.len() == orig_n;
    let has_colors = asset.colors.len() == orig_n;
    let has_joints = asset.joints.len() == orig_n;
    let has_weights = asset.weights.len() == orig_n;

    let mut out = asset.clone();
    out.positions = Vec::with_capacity(orig_n);
    out.normals = if has_normals { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.tangents = if has_tangents { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.uvs = Vec::with_capacity(orig_n);
    out.colors = if has_colors { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.joints = if has_joints { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.weights = if has_weights { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.indices = Vec::with_capacity(asset.indices.len());

    let mut vert_map: BTreeMap<(u32, u16), u32> = BTreeMap::new();
    let mut seen_orig: Vec<bool> = vec![false; orig_n];
    let mut split_verts = 0usize;

    for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
        let raw_mat = asset.triangle_materials.get(ti).copied().unwrap_or(0);
        let tile_idx = mat_to_tile.get(&raw_mat).copied().unwrap_or(0);
        let rect = tile_rects.get(tile_idx as usize).copied().unwrap_or(TileRect {
            u_min: 0.0,
            v_min: 0.0,
            u_span: 1.0,
            v_span: 1.0,
        });

        for &orig_v in tri {
            let vi = orig_v as usize;
            if vi >= orig_n {
                out.indices.push(0);
                continue;
            }
            let new_idx = if let Some(&existing) = vert_map.get(&(orig_v, tile_idx)) {
                existing
            } else {
                if seen_orig[vi] {
                    split_verts += 1;
                } else {
                    seen_orig[vi] = true;
                }
                let idx = out.positions.len() as u32;
                out.positions.push(asset.positions[vi]);
                if has_normals {
                    out.normals.push(asset.normals[vi]);
                }
                if has_tangents {
                    out.tangents.push(asset.tangents[vi]);
                }
                if has_colors {
                    out.colors.push(asset.colors[vi]);
                }
                if has_joints {
                    out.joints.push(asset.joints[vi]);
                }
                if has_weights {
                    out.weights.push(asset.weights[vi]);
                }
                let raw_uv = asset.uvs.get(vi).copied().unwrap_or([0.5, 0.5]);
                let u01 = wrap_uv_01(raw_uv[0]);
                let v01 = wrap_uv_01(raw_uv[1]);
                out.uvs.push([
                    rect.u_min + u01 * rect.u_span,
                    rect.v_min + v01 * rect.v_span,
                ]);
                vert_map.insert((orig_v, tile_idx), idx);
                idx
            };
            out.indices.push(new_idx);
        }
    }

    (out, split_verts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use viper::glb::{CoordSystem, GlbMaterial};

    fn dummy_asset_with_mats(n_mats: usize) -> GlbAsset {
        let mut materials = Vec::new();
        for i in 0..n_mats {
            materials.push(GlbMaterial {
                name: alloc::format!("mat_{i}"),
                base_color_factor: [
                    ((i + 1) as f32 / (n_mats + 1) as f32),
                    0.5,
                    1.0 - (i as f32 / (n_mats + 1) as f32),
                    1.0,
                ],
                ..GlbMaterial::default()
            });
        }
        // Build `n_mats` triangles; triangle 0 and triangle 1 intentionally share vertex 0!
        let mut positions = vec![[0.0, 0.0, 0.0]; n_mats * 2 + 1];
        let mut uvs = vec![[0.5, 0.5]; positions.len()];
        uvs[0] = [0.25, 0.75];
        uvs[1] = [1.25, -0.25]; // out-of-range tiled UV to test wrap_uv_01!
        let mut indices = Vec::new();
        let mut triangle_materials = Vec::new();
        for i in 0..n_mats {
            let v0 = if i <= 1 { 0 } else { (i * 2) as u32 };
            let v1 = (i * 2 + 1).min(positions.len() - 1) as u32;
            let v2 = (i * 2 + 2).min(positions.len() - 1) as u32;
            positions[v1 as usize] = [i as f32 * 0.1, 0.1, 0.0];
            positions[v2 as usize] = [i as f32 * 0.1, 0.0, 0.1];
            indices.extend_from_slice(&[v0, v1, v2]);
            triangle_materials.push(i as u16);
        }
        GlbAsset {
            positions,
            normals: vec![[0.0, 1.0, 0.0]; n_mats * 2 + 1],
            tangents: Vec::new(),
            uvs,
            colors: Vec::new(),
            joints: vec![[0; 4]; n_mats * 2 + 1],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; n_mats * 2 + 1],
            indices,
            triangle_materials,
            joint_names: Vec::new(),
            inverse_bind_matrices: Vec::new(),
            materials,
            coord_system: CoordSystem::GltfYUp,
            sub_meshes: Vec::new(),
        }
    }

    #[test]
    fn wrap_uv_preserves_unit_edges_and_wraps_tiled_coords() {
        assert_eq!(wrap_uv_01(0.0), 0.0);
        assert_eq!(wrap_uv_01(1.0), 1.0);
        assert!((wrap_uv_01(1.25) - 0.25).abs() < 1e-5);
        assert!((wrap_uv_01(-0.25) - 0.75).abs() < 1e-5);
        assert_eq!(wrap_uv_01(f32::NAN), 0.5);
    }

    #[test]
    fn five_material_atlas_packs_4x4_2048_and_splits_shared_seam_vertex() {
        let asset = dummy_asset_with_mats(5);
        let res = build_material_atlas(&asset);
        assert_eq!(res.material_count, 5);
        assert_eq!(res.grid_side, 4);
        let (w, h, px) = res.diffuse.expect("diffuse atlas");
        assert_eq!((w, h), (2048, 2048));
        assert_eq!(px.len(), 2048 * 2048 * 4);
        // Shared seam vertices (0, 4, 6, 8 across adjacent materials) MUST all be split cleanly!
        assert_eq!(res.split_verts, 4);
        let t0_v0 = res.asset.indices[0] as usize;
        let t1_v0 = res.asset.indices[3] as usize;
        assert_ne!(t0_v0, t1_v0, "seam vertex across materials must split");
        // Tile 0 (col 0, row 0) -> u in [0, 0.25]; Tile 1 (col 1, row 0) -> u in [0.25, 0.50]
        assert!(res.asset.uvs[t0_v0][0] < 0.25);
        assert!(res.asset.uvs[t1_v0][0] > 0.25 && res.asset.uvs[t1_v0][0] < 0.50);
        // Out-of-range UV [1.25, -0.25] wrapped safely inside tile 0 rect!
        let t0_v1 = res.asset.indices[1] as usize;
        assert!(res.asset.uvs[t0_v1][0] > 0.0 && res.asset.uvs[t0_v1][0] < 0.25);
        assert!(res.asset.uvs[t0_v1][1] > 0.0 && res.asset.uvs[t0_v1][1] < 0.25);
    }

    #[test]
    fn two_to_four_materials_pack_2x2_1024_with_edge_bleed() {
        let asset = dummy_asset_with_mats(3);
        let res = build_material_atlas(&asset);
        assert_eq!(res.grid_side, 2);
        let (w, h, px) = res.diffuse.expect("diffuse atlas");
        assert_eq!((w, h), (1024, 1024));
        // Top-left gutter corner pixel (0, 0) MUST match tile 0's solid color (edge bleed active!).
        let expected0 = factor_to_rgba8(asset.materials[0].base_color_factor);
        assert_eq!(&px[0..4], &expected0);
    }
}
