//! Central Weapon GLB Replacement engine: `.glb` folder scanner, config/cache manager,
//! multi-material PBR texture uploader, streaming-persistent RAGE9 drawable patcher, and
//! clean rollback/restore state machine (`#![no_std]` + `alloc`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use viper::glb::{CoordSystem, GlbAsset};
use viper::native_mesh::{self, ShaderTextureBackup, TextureBindings};
use viper::native_vehicle;
use viper::textures::{encode_linear_for_srgb_upload, RuntimeTexture};
use viper::Game;
use viper_rt::sys::{self, WidePath};

use crate::config::{
    parse_compact_mapping, HashTarget, WeaponMapping, WeaponModelsConfig,
};
use crate::mesh_pack::{install_weapon_drawable, WeaponDrawableSwap};
use crate::shader_restore::{
    HASH_DETAIL_BUMP, HASH_DETAIL_TEX, PED_SAMPLER_HASHES, ShaderSlotGuard,
};
use crate::tex_atlas::{self, MaterialAtlasResult};
use crate::weapon_scan::{
    archetype_drawables, collect_matching_world_drawables, equipped_weapon_info_model_hash,
    format_equipped_dump, scan_equipped_weapon_parts, DetectedWeaponPart,
};

/// Maximum `.glb` file size accepted for weapon/part models (64 MiB).
pub const MAX_WEAPON_GLB_BYTES: usize = 64 * 1024 * 1024;

/// Cached parsed `.glb` + packed multi-material PBR atlas + uploaded runtime textures.
pub struct CachedGlb {
    pub key: String,
    pub stamp: (u64, u64),
    pub atlas: MaterialAtlasResult,
    pub diffuse_tex: Option<RuntimeTexture>,
    pub normal_tex: Option<RuntimeTexture>,
    pub flat_detail_tex: Option<RuntimeTexture>,
}

/// Active replacement installed on one live `rmcDrawable*`.
pub struct ActiveDrawableSwap {
    pub model_hash: u64,
    pub drawable: usize,
    pub glb_key: String,
    pub revision: u64,
    pub swap: WeaponDrawableSwap,
    pub shader_guard: ShaderSlotGuard,
    pub textures_bound: bool,
}

/// Pure, host-testable lifecycle state machine mirroring live drawable tracking, stream-out
/// eviction, transform revisions, and clean rollback/restore invariants.
#[derive(Clone, Debug, Default)]
pub struct SwapLifecycleTracker {
    pub revision: u64,
    pub active: Vec<TrackedSwap>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackedSwap {
    pub model_hash: u64,
    pub drawable: usize,
    pub revision: u64,
    pub restored: bool,
    pub textures_bound: bool,
}

impl SwapLifecycleTracker {
    pub fn bump_revision(&mut self) -> u64 {
        self.revision = self.revision.wrapping_add(1);
        self.revision
    }

    pub fn record_install(&mut self, model_hash: u64, drawable: usize) {
        self.active
            .retain(|e| !(e.drawable == drawable && !e.restored));
        self.active.push(TrackedSwap {
            model_hash,
            drawable,
            revision: self.revision,
            restored: false,
            textures_bound: false,
        });
    }

    pub fn evict_streamed_out(&mut self, mut is_live: impl FnMut(usize) -> bool) -> usize {
        let before = self.active.len();
        self.active.retain(|e| !e.restored && is_live(e.drawable));
        before - self.active.len()
    }

    pub fn mark_restored_for_hash(&mut self, model_hash: u64) -> usize {
        let mut n = 0;
        for e in &mut self.active {
            if !e.restored && (e.model_hash == model_hash || (e.model_hash as u32) == (model_hash as u32)) {
                e.restored = true;
                n += 1;
            }
        }
        self.active.retain(|e| !e.restored);
        n
    }

    pub fn restore_all(&mut self) -> usize {
        let n = self.active.iter().filter(|e| !e.restored).count();
        self.active.clear();
        n
    }

    pub fn needs_install(&self, drawable: usize, current_rev: u64) -> bool {
        !self
            .active
            .iter()
            .any(|e| !e.restored && e.drawable == drawable && e.revision == current_rev)
    }
}

/// Complete runtime engine owned by the mod.
pub struct WeaponGlbEngine {
    pub config: WeaponModelsConfig,
    /// Available `.glb` filenames discovered in `mods/weapon_models/` (sorted).
    pub glb_files: Vec<String>,
    /// Most recent scan of the player's equipped weapon + attachments.
    pub last_scan: Vec<DetectedWeaponPart>,
    /// Monotonic revision counter bumped whenever config/transforms change.
    pub revision: u64,
    /// Parsed GLB + atlas + uploaded texture cache keyed by lowercase filename.
    cache: BTreeMap<String, CachedGlb>,
    /// Active live drawable swaps.
    active: Vec<ActiveDrawableSwap>,
    /// Drawables that failed install at the current revision (avoids retrying every tick).
    failed: Vec<(usize, u64)>,
    /// Unique counter for runtime TXD names.
    tex_seq: u32,
    /// Optional Launcher UI `[mod]` settings captured at mod registration.
    launcher_enabled: Option<bool>,
    launcher_mappings: Vec<WeaponMapping>,
    /// Last tick timestamp (ms) for throttled background streaming checks.
    last_maintain_ms: u64,
    pub initialized: bool,
}

impl WeaponGlbEngine {
    pub fn new(launcher_enabled: Option<bool>, launcher_compact_entries: Vec<String>) -> Self {
        let launcher_mappings: Vec<WeaponMapping> = launcher_compact_entries
            .iter()
            .filter_map(|s| parse_compact_mapping(s))
            .collect();
        Self {
            config: WeaponModelsConfig::default(),
            glb_files: Vec::new(),
            last_scan: Vec::new(),
            revision: 1,
            cache: BTreeMap::new(),
            active: Vec::new(),
            failed: Vec::new(),
            tex_seq: 1,
            launcher_enabled,
            launcher_mappings,
            last_maintain_ms: 0,
            initialized: false,
        }
    }

    /// Ensures `mods/weapon_models/` and `mods/weapon_models.toml` exist, scans `.glb` files,
    /// and loads + merges configuration.
    pub fn init_files_and_config(&mut self) {
        let _ = sys::install_read_veh();
        ensure_weapon_models_dir();
        self.rescan_glb_files();
        self.reload_config_from_disk();
        self.initialized = true;
    }

    /// Lists all `.glb` files in `<game>/mods/weapon_models/` (and `<game>/mods/models/` if unique).
    pub fn rescan_glb_files(&mut self) -> usize {
        let mut found: Vec<String> = Vec::new();
        for dir in [weapon_models_dir(), fallback_models_dir()] {
            if let Some(entries) = sys::list_dir(&dir) {
                for e in entries {
                    if e.is_dir {
                        continue;
                    }
                    let name = e.name;
                    if name.to_ascii_lowercase().ends_with(".glb")
                        && !found.iter().any(|x| x.eq_ignore_ascii_case(&name))
                    {
                        found.push(name);
                    }
                }
            }
        }
        found.sort_by(|a, b| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
        let n = found.len();
        self.glb_files = found;
        viper::log!("weapon-glb-replacer: scanned weapon_models/ -> {n} .glb file(s)");
        n
    }

    /// Reads `<game>/mods/weapon_models.toml` (creating the documented template if absent) and
    /// merges any Launcher UI `[mod]` mappings.
    pub fn reload_config_from_disk(&mut self) {
        let path = config_file_path();
        let mut cfg = if let Some(bytes) = sys::read_file(&path, 512 * 1024) {
            let text = String::from_utf8_lossy(&bytes);
            WeaponModelsConfig::parse(&text)
        } else {
            let tpl = WeaponModelsConfig::default_template();
            let _ = sys::write_file_atomic(&path, tpl.as_bytes());
            viper::log!("weapon-glb-replacer: created default mods\\weapon_models.toml");
            WeaponModelsConfig::default()
        };

        // Apply Launcher UI overrides when present and not already specified in weapon_models.toml.
        if let Some(en) = self.launcher_enabled {
            cfg.enabled = en;
        }
        for lm in &self.launcher_mappings {
            let key = lm.target.canonical_u64();
            if cfg.find_any(key).is_none() {
                cfg.upsert(lm.clone());
            }
        }

        // Resolve live 64-bit hashes for named targets via GTA VI's `GetModelHashFromString`.
        for m in &mut cfg.mappings {
            if let HashTarget::Name { name, live64, .. } = &mut m.target {
                if live64.is_none() && viper_rt::link::is_linked() {
                    *live64 = native_vehicle::model_hash_from_name(name);
                }
            }
        }

        self.config = cfg;
        self.revision = self.revision.wrapping_add(1);
        self.failed.clear();
        viper::log!(
            "weapon-glb-replacer: loaded config (enabled={}, mappings={})",
            self.config.enabled,
            self.config.mappings.len()
        );
    }

    /// Saves the current in-memory config cleanly to `<game>/mods/weapon_models.toml`.
    pub fn save_config_to_disk(&self) -> bool {
        ensure_weapon_models_dir();
        let path = config_file_path();
        let text = self.config.serialize();
        let ok = sys::write_file_atomic(&path, text.as_bytes());
        viper::log!(
            "weapon-glb-replacer: save weapon_models.toml ({} mappings) -> ok={ok}",
            self.config.mappings.len()
        );
        ok
    }

    /// Returns whether `model_hash` currently has an active live replacement swap.
    pub fn is_hash_active(&self, model_hash: u64) -> bool {
        self.active.iter().any(|a| {
            (a.model_hash == model_hash || (a.model_hash as u32) == (model_hash as u32))
                && a.swap.is_live()
        })
    }

    pub fn active_count(&self) -> usize {
        self.active.iter().filter(|a| a.swap.is_live()).count()
    }

    /// Scans the player's equipped weapon + attachments and caches the snapshot for the F7 menu.
    pub fn refresh_equipped_scan(&mut self, g: &Game<'_>) -> &[DetectedWeaponPart] {
        self.last_scan = scan_equipped_weapon_parts(g);
        &self.last_scan
    }

    /// Writes `equipped_weapon_hashes.txt` with every active weapon/part hash and Blender bounds.
    pub fn dump_equipped_hashes(&mut self, g: &Game<'_>) -> (usize, bool) {
        self.refresh_equipped_scan(g);
        let (wh, wmh) = equipped_weapon_info_model_hash(g);
        let text = format_equipped_dump(wh, wmh, &self.last_scan);
        let p1 = dump_file_path_mods();
        let p2 = dump_file_path_root();
        let ok1 = sys::write_file_atomic(&p1, text.as_bytes());
        let ok2 = sys::write_file_atomic(&p2, text.as_bytes());
        viper::log!(
            "weapon-glb-replacer: dumped {} equipped weapon part(s) to equipped_weapon_hashes.txt (mods={ok1}, root={ok2})",
            self.last_scan.len()
        );
        (self.last_scan.len(), ok1 || ok2)
    }

    /// Sets global enabled flag; disabling immediately restores all original weapon meshes & textures.
    pub fn set_enabled(&mut self, g: &Game<'_>, enabled: bool) {
        self.config.enabled = enabled;
        self.revision = self.revision.wrapping_add(1);
        self.failed.clear();
        if !enabled {
            self.restore_all();
        } else {
            self.apply_all_resident(g);
        }
    }

    /// Upserts a mapping and immediately restores + re-applies it live on matching weapon drawables!
    pub fn upsert_and_apply(&mut self, g: &Game<'_>, mut mapping: WeaponMapping) {
        mapping.transform.sanitize();
        let key_hash = mapping.target.canonical_u64();
        self.restore_hash(key_hash);
        self.config.upsert(mapping);
        self.revision = self.revision.wrapping_add(1);
        self.failed.clear();
        if self.config.enabled {
            self.apply_all_resident(g);
        }
    }

    /// Restores every active swap matching `model_hash` cleanly (original buffers + textures).
    pub fn restore_hash(&mut self, model_hash: u64) -> usize {
        let mut restored = 0usize;
        let mut keep = Vec::with_capacity(self.active.len());
        for mut entry in self.active.drain(..) {
            let matches = entry.model_hash == model_hash
                || (entry.model_hash as u32) == (model_hash as u32);
            if matches {
                entry.shader_guard.restore();
                entry.swap.restore();
                restored += 1;
            } else {
                keep.push(entry);
            }
        }
        self.active = keep;
        self.failed.clear();
        restored
    }

    /// Cleanly restores ALL active weapon/part swaps and releases pinned streaming texture refs.
    pub fn restore_all(&mut self) -> usize {
        let mut count = 0usize;
        for mut entry in self.active.drain(..) {
            entry.shader_guard.restore();
            entry.swap.restore();
            count += 1;
        }
        self.failed.clear();
        if count > 0 {
            viper::log!("weapon-glb-replacer: restored {count} weapon/part drawable(s) to original");
        }
        count
    }

    /// Reloads `.glb` files + `weapon_models.toml`, clears stale GLB cache, restores old swaps,
    /// and re-applies everything cleanly.
    pub fn reload_and_reapply(&mut self, g: &Game<'_>) -> (usize, usize) {
        self.restore_all();
        self.cache.clear();
        let glbs = self.rescan_glb_files();
        self.reload_config_from_disk();
        if self.config.enabled {
            self.apply_all_resident(g);
        }
        (glbs, self.config.mappings.len())
    }

    /// Periodic maintenance called from `Game::every`: handles streaming persistence (evicts
    /// streamed-out drawables safely, re-applies when streamed back in, finishes async textures).
    pub fn tick(&mut self, g: &Game<'_>) {
        if !self.initialized {
            self.init_files_and_config();
        }
        // Finish async RuntimeTexture bindings every tick so textures appear within 1–2 frames.
        self.bind_pending_textures(g);

        if !self.config.enabled || self.config.mappings.is_empty() {
            return;
        }

        let now = sys::now_ms();
        if now.saturating_sub(self.last_maintain_ms) < 250 {
            return;
        }
        self.last_maintain_ms = now;

        // 1. Evict any swaps whose weapon drawable streamed out (release pinned streaming refs safely).
        let mut kept = Vec::with_capacity(self.active.len());
        let mut evicted = 0usize;
        for mut entry in self.active.drain(..) {
            if entry.swap.is_live() {
                kept.push(entry);
            } else {
                entry.shader_guard.discard();
                evicted += 1;
            }
        }
        self.active = kept;
        if evicted > 0 {
            self.failed.clear();
            viper::dlog!("weapon-glb-replacer: {evicted} streamed-out weapon drawable(s) evicted; will re-apply on reload");
        }

        // 2. Apply enabled mappings to any newly-resident equipped/world/archetype drawables.
        self.apply_all_resident(g);
    }

    /// Scans all resident matching weapon/part drawables (equipped + world objects + loaded
    /// archetypes) and applies enabled mappings to any drawable not already patched.
    pub fn apply_all_resident(&mut self, g: &Game<'_>) {
        if !self.config.enabled {
            return;
        }
        let enabled_mappings: Vec<WeaponMapping> = self
            .config
            .mappings
            .iter()
            .filter(|m| m.enabled && !m.glb.trim().is_empty())
            .cloned()
            .collect();
        if enabled_mappings.is_empty() {
            return;
        }

        // Collect all live matching `(model_hash, drawable)` from Pool::Objects.
        let mut candidates = collect_matching_world_drawables(|h| {
            enabled_mappings.iter().any(|m| m.target.matches(h))
        });

        // Also check equipped weapon parts directly (in case an attachment drawable wasn't in Pool::Objects).
        let equipped = scan_equipped_weapon_parts(g);
        for part in &equipped {
            if enabled_mappings
                .iter()
                .any(|m| m.target.matches(part.model_hash))
            {
                for &drw in &part.drawables {
                    if !candidates.iter().any(|&(_, d)| d == drw) {
                        candidates.push((part.model_hash, drw));
                    }
                }
            }
        }

        // Also check loaded archetypes for configured hashes (pre-instantiated weapon models).
        for m in &enabled_mappings {
            let h = m.target.canonical_u64();
            for drw in archetype_drawables(h) {
                if !candidates.iter().any(|&(_, d)| d == drw) {
                    candidates.push((h, drw));
                }
            }
        }

        for (model_hash, drw) in candidates {
            if self
                .active
                .iter()
                .any(|a| a.drawable == drw && a.revision == self.revision && a.swap.is_live())
            {
                continue;
            }
            if self.failed.contains(&(drw, self.revision)) {
                continue;
            }
            let Some(mapping) = enabled_mappings
                .iter()
                .find(|m| m.target.matches(model_hash))
            else {
                continue;
            };
            self.install_mapping_on_drawable(g, model_hash, drw, mapping);
        }

        self.bind_pending_textures(g);
    }

    fn install_mapping_on_drawable(
        &mut self,
        g: &Game<'_>,
        model_hash: u64,
        drw: usize,
        mapping: &WeaponMapping,
    ) {
        let Some(glb_key) = self.ensure_glb_cached(g, &mapping.glb) else {
            self.failed.push((drw, self.revision));
            return;
        };

        // If an older revision was active on this exact drawable, restore it first so we never
        // double-backup already-patched vertices!
        if let Some(pos) = self.active.iter().position(|a| a.drawable == drw) {
            let mut old = self.active.remove(pos);
            old.shader_guard.restore();
            old.swap.restore();
        }

        let Some(cached) = self.cache.get(&glb_key) else {
            self.failed.push((drw, self.revision));
            return;
        };

        // Capture shader texture slots BEFORE installing so streaming refs are pinned.
        let mut shader_guard = ShaderSlotGuard::default();
        if let Some(sg) = drawable_shader_group(drw) {
            shader_guard.capture_groups(&[sg], &PED_SAMPLER_HASHES);
        }

        let Some(swap) = install_weapon_drawable(drw, &cached.atlas.asset, &mapping.transform) else {
            shader_guard.discard();
            self.failed.push((drw, self.revision));
            return;
        };

        viper::log!(
            "weapon-glb-replacer: APPLIED '{}' -> hash={:#010x} drw={drw:#x} ({} verts, {} tris, mats={})",
            mapping.glb,
            model_hash as u32,
            swap.verts,
            swap.tris,
            cached.atlas.material_count
        );

        self.active.push(ActiveDrawableSwap {
            model_hash,
            drawable: drw,
            glb_key,
            revision: self.revision,
            swap,
            shader_guard,
            textures_bound: false,
        });
    }

    /// Loads, parses, builds the multi-material PBR atlas, and kicks off async GPU texture upload
    /// for `glb_name` (reusing the cached copy if the file stamp hasn't changed).
    fn ensure_glb_cached(&mut self, g: &Game<'_>, glb_name: &str) -> Option<String> {
        let key = glb_name.trim().to_ascii_lowercase();
        let path = resolve_glb_wide_path(glb_name)?;
        let stamp = sys::file_stamp(&path).unwrap_or((0, 0));

        if let Some(existing) = self.cache.get(&key) {
            if existing.stamp == stamp {
                return Some(key);
            }
        }

        let bytes = sys::read_file(&path, MAX_WEAPON_GLB_BYTES)?;
        let raw_asset = match GlbAsset::from_bytes_with_coords(&bytes, CoordSystem::GtaZUp) {
            Ok(a) => a,
            Err(e) => {
                viper::log!("weapon-glb-replacer: failed to parse '{}': {e}", glb_name);
                return None;
            }
        };

        let atlas = tex_atlas::build_material_atlas(&raw_asset);

        let diffuse_tex = atlas.diffuse.as_ref().and_then(|(w, h, rgba)| {
            let name = self.next_tex_name("wglb_d");
            match g.create_texture(&name, *w, *h, rgba) {
                Ok(t) => Some(t),
                Err(e) => {
                    viper::log!("weapon-glb-replacer: create diffuse texture failed: {e}");
                    None
                }
            }
        });

        let normal_tex = atlas.normal.as_ref().and_then(|(w, h, rgba)| {
            let encoded = encode_linear_for_srgb_upload(rgba);
            let name = self.next_tex_name("wglb_n");
            match g.create_texture(&name, *w, *h, &encoded) {
                Ok(t) => Some(t),
                Err(e) => {
                    viper::log!("weapon-glb-replacer: create normal texture failed: {e}");
                    None
                }
            }
        });

        // 4x4 flat neutral normal/detail texture (128, 128, 255, 255) pre-compensated for sRGB
        // so host gun scratches / worn paint detail overlays don't bleed onto custom GLBs.
        let flat_detail_tex = {
            let mut raw = Vec::with_capacity(4 * 4 * 4);
            for _ in 0..16 {
                raw.extend_from_slice(&[128u8, 128u8, 255u8, 255u8]);
            }
            let encoded = encode_linear_for_srgb_upload(&raw);
            let name = self.next_tex_name("wglb_f");
            g.create_texture(&name, 4, 4, &encoded).ok()
        };

        viper::log!(
            "weapon-glb-replacer: cached '{}' ({} verts, {} tris, {} mat(s), {} decoded tex, diffuse={}, normal={})",
            glb_name,
            atlas.asset.positions.len(),
            atlas.asset.indices.len() / 3,
            atlas.material_count,
            atlas.decoded_textures,
            diffuse_tex.is_some(),
            normal_tex.is_some()
        );

        self.cache.insert(
            key.clone(),
            CachedGlb {
                key: key.clone(),
                stamp,
                atlas,
                diffuse_tex,
                normal_tex,
                flat_detail_tex,
            },
        );
        Some(key)
    }

    /// Binds ready diffuse / normal / neutral-detail `RuntimeTexture` pointers onto any active
    /// weapon drawables whose textures finished uploading.
    fn bind_pending_textures(&mut self, g: &Game<'_>) {
        for entry in &mut self.active {
            if entry.textures_bound || !entry.swap.is_live() {
                continue;
            }
            let Some(cached) = self.cache.get(&entry.glb_key) else {
                continue;
            };
            let diff_ptr = match cached.diffuse_tex {
                Some(t) => {
                    if !t.is_ready(g) {
                        continue;
                    }
                    native_mesh::resolve_runtime_texture_ptr(g, t).unwrap_or(0)
                }
                None => 0,
            };
            let norm_ptr = match cached.normal_tex {
                Some(t) => {
                    if !t.is_ready(g) {
                        continue;
                    }
                    native_mesh::resolve_runtime_texture_ptr(g, t).unwrap_or(0)
                }
                None => 0,
            };
            let flat_ptr = match cached.flat_detail_tex {
                Some(t) if t.is_ready(g) => {
                    native_mesh::resolve_runtime_texture_ptr(g, t).unwrap_or(0)
                }
                _ => 0,
            };

            if diff_ptr != 0 || norm_ptr != 0 {
                let sg = entry.swap.shader_group;
                if sg != 0 {
                    // Ensure all slots were captured before overwriting.
                    entry.shader_guard.capture_groups(&[sg], &PED_SAMPLER_HASHES);
                    let bindings = TextureBindings {
                        diffuse: (diff_ptr != 0).then_some(diff_ptr),
                        bump: if norm_ptr != 0 {
                            Some(norm_ptr)
                        } else if flat_ptr != 0 {
                            Some(flat_ptr)
                        } else {
                            None
                        },
                        spec: None,
                    };
                    let _ = native_mesh::bind_drawable_textures(entry.drawable, bindings);
                    if flat_ptr != 0 {
                        let mut dummy = ShaderTextureBackup::default();
                        let _ = native_mesh::bind_shader_group_texture_hashes(
                            sg,
                            &[HASH_DETAIL_TEX, HASH_DETAIL_BUMP],
                            flat_ptr,
                            &mut dummy,
                        );
                    }
                    entry.shader_guard.snapshot_bound();
                }
            }
            entry.textures_bound = true;
        }
    }

    fn next_tex_name(&mut self, prefix: &str) -> String {
        let id = self.tex_seq;
        self.tex_seq = self.tex_seq.wrapping_add(1);
        format!("{prefix}_{id}")
    }
}

fn drawable_shader_group(drw: usize) -> Option<usize> {
    if !native_vehicle::looks_like_drawable(drw) {
        return None;
    }
    let sg = unsafe { core::ptr::read_unaligned((drw + viper_rt::layout::game::native_mesh::DRAWABLE_SHADER_GROUP) as *const usize) };
    native_mesh::plausible(sg).then_some(sg)
}

// --- Filesystem Path Helpers ----------------------------------------------------------------------

fn ensure_weapon_models_dir() {
    let base = sys::exe_dir();
    if base.is_empty() {
        return;
    }
    let mods_dir = WidePath::join(&[&base], "mods");
    let _ = sys::create_dir(&mods_dir);
    let wm_dir = WidePath::join(&[&base], "mods\\weapon_models");
    let _ = sys::create_dir(&wm_dir);
}

fn weapon_models_dir() -> WidePath {
    let base = sys::exe_dir();
    WidePath::join(&[&base], "mods\\weapon_models")
}

fn fallback_models_dir() -> WidePath {
    let base = sys::exe_dir();
    WidePath::join(&[&base], "mods\\models")
}

fn config_file_path() -> WidePath {
    let base = sys::exe_dir();
    WidePath::join(&[&base], "mods\\weapon_models.toml")
}

fn dump_file_path_mods() -> WidePath {
    let base = sys::exe_dir();
    WidePath::join(&[&base], "mods\\equipped_weapon_hashes.txt")
}

fn dump_file_path_root() -> WidePath {
    let base = sys::exe_dir();
    WidePath::join(&[&base], "equipped_weapon_hashes.txt")
}

fn resolve_glb_wide_path(glb: &str) -> Option<WidePath> {
    let trimmed = glb.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Absolute Windows path (`C:\...`)
    if trimmed.len() >= 3
        && trimmed.as_bytes()[1] == b':'
        && (trimmed.as_bytes()[2] == b'\\' || trimmed.as_bytes()[2] == b'/')
    {
        let norm = trimmed.replace('/', "\\");
        let units: Vec<u16> = norm.encode_utf16().collect();
        let wp = WidePath::join(&[&units], "");
        if sys::file_attributes(&wp).is_some() {
            return Some(wp);
        }
    }

    let base = sys::exe_dir();
    let rel = trimmed.replace('/', "\\");
    for prefix in ["mods\\weapon_models\\", "mods\\models\\", "weapon_models\\", ""] {
        let joined = format!("{prefix}{rel}");
        let wp = WidePath::join(&[&base], &joined);
        if sys::file_attributes(&wp).is_some() {
            return Some(wp);
        }
    }
    None
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_tracker_handles_install_streamout_reapply_and_restore() {
        let mut tr = SwapLifecycleTracker::default();
        let rev1 = tr.bump_revision();
        assert!(tr.needs_install(0x2000_0000, rev1));

        tr.record_install(0x1234_5678, 0x2000_0000);
        tr.record_install(0xABCD_EF01, 0x2000_1000);
        assert!(!tr.needs_install(0x2000_0000, rev1));
        assert_eq!(tr.active.len(), 2);

        // Simulate suppressor drawable streaming out while main gun remains resident.
        let evicted = tr.evict_streamed_out(|d| d == 0x2000_0000);
        assert_eq!(evicted, 1);
        assert_eq!(tr.active.len(), 1);
        assert!(tr.needs_install(0x2000_1000, rev1));

        // Suppressor streams back in at a new address -> re-installed cleanly.
        tr.record_install(0xABCD_EF01, 0x2000_9000);
        assert_eq!(tr.active.len(), 2);

        // User tweaks scale -> revision bumps -> both need fresh install after restore.
        let rev2 = tr.bump_revision();
        assert!(tr.needs_install(0x2000_0000, rev2));

        // Restore one hash cleanly; other remains active.
        assert_eq!(tr.mark_restored_for_hash(0x1234_5678), 1);
        assert_eq!(tr.active.len(), 1);

        // Restore all remaining + idempotent double-restore.
        assert_eq!(tr.restore_all(), 1);
        assert_eq!(tr.restore_all(), 0);
        assert!(tr.active.is_empty());
    }
}
