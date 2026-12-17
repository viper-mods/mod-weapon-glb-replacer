//! Central Weapon GLB Replacement engine: `.glb` folder scanner, config/cache manager,
//! multi-material PBR texture uploader, direct RAGE9 asset-store (`DrawableStore` /
//! `FragmentStore` / `DwdStore`) + equipped-weapon + world-object resolver, streaming
//! persistence, and clean rollback/restore state machine (`#![no_std]` + `alloc`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use viper::glb::{CoordSystem, GlbAsset};
use viper::native_mesh::{self, ShaderTextureBackup, TextureBindings};
use viper::native_vehicle;
use viper::textures::{encode_linear_for_srgb_upload, RuntimeTexture};
use viper::Game;
use viper_rt::sys::{self, WidePath};

use crate::asset_store;
use crate::config::{parse_compact_mapping, HashTarget, WeaponMapping, WeaponModelsConfig};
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
    pub mapping_key: String,
    pub model_hash: u64,
    pub drawable: usize,
    pub source: &'static str,
    pub glb_key: String,
    pub revision: u64,
    pub swap: WeaponDrawableSwap,
    pub shader_guard: ShaderSlotGuard,
    pub textures_bound: bool,
}

/// Human-readable live diagnostic status for one configured mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappingStatus {
    Disabled,
    Live {
        drawables: usize,
        verts: usize,
        tris: usize,
        source: &'static str,
    },
    WaitRegisteredUnloaded {
        store: &'static str,
        slot: u32,
    },
    WaitNotFound,
    ErrGlbMissing(String),
    ErrGlbParse(String),
    ErrHostTooSmall,
}

impl MappingStatus {
    pub fn short_tag(&self) -> &'static str {
        match self {
            Self::Live { .. } => "LIVE",
            Self::Disabled => "OFF",
            Self::WaitRegisteredUnloaded { .. } | Self::WaitNotFound => "WAIT",
            Self::ErrGlbMissing(_) | Self::ErrGlbParse(_) | Self::ErrHostTooSmall => "ERR",
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Disabled => String::from("Disabled"),
            Self::Live {
                drawables,
                verts,
                tris,
                source,
            } => format!("LIVE via {source} ({drawables} drw, {verts}v/{tris}t)"),
            Self::WaitRegisteredUnloaded { store, slot } => {
                format!("WAIT: found in {store}[{slot}], not streamed in yet (equip weapon)")
            }
            Self::WaitNotFound => {
                String::from("WAIT: model not resident yet (equip weapon or check hash/name in log)")
            }
            Self::ErrGlbMissing(f) => format!("ERR: '{f}' not found in mods\\weapon_models\\"),
            Self::ErrGlbParse(e) => format!("ERR: GLB parse failed ({e})"),
            Self::ErrHostTooSmall => {
                String::from("ERR: host VB too small — decimate .glb triangle count")
            }
        }
    }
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
            if !e.restored
                && (e.model_hash == model_hash || (e.model_hash as u32) == (model_hash as u32))
            {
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

enum GlbCacheErr {
    Missing(String),
    Parse(String),
}

/// Complete runtime engine owned by the mod.
pub struct WeaponGlbEngine {
    pub config: WeaponModelsConfig,
    /// Available `.glb` filenames discovered in `mods/weapon_models/` (sorted).
    pub glb_files: Vec<String>,
    /// Most recent scan of the player's equipped weapon + attachments.
    pub last_scan: Vec<DetectedWeaponPart>,
    /// Per-mapping live status keyed by `mapping.target.canonical_key()`.
    pub statuses: BTreeMap<String, MappingStatus>,
    /// Last logged diagnostic fingerprint per mapping key (prevents log spam).
    logged_diag: BTreeMap<String, String>,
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
            statuses: BTreeMap::new(),
            logged_diag: BTreeMap::new(),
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

    /// Populates `live64` and multi-namespace `atHash64_Ns` `all_keys` for a named target.
    fn resolve_target_keys(target: &mut HashTarget) {
        if let HashTarget::Name {
            name,
            live64,
            all_keys,
            ..
        } = target
        {
            if viper_rt::link::is_linked() {
                if live64.is_none() {
                    *live64 = native_vehicle::model_hash_from_name(name);
                }
                let keys = asset_store::compute_live_name_keys(name);
                for k in keys {
                    if !all_keys.contains(&k) {
                        all_keys.push(k);
                    }
                }
            }
        }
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

        if let Some(en) = self.launcher_enabled {
            cfg.enabled = en;
        }
        for lm in &self.launcher_mappings {
            let key_str = lm.target.canonical_key();
            let key_u64 = lm.target.canonical_u64();
            if !cfg
                .mappings
                .iter()
                .any(|m| m.target.canonical_key() == key_str || m.target.matches(key_u64))
            {
                cfg.upsert(lm.clone());
            }
        }

        for m in &mut cfg.mappings {
            Self::resolve_target_keys(&mut m.target);
        }

        self.config = cfg;
        self.revision = self.revision.wrapping_add(1);
        self.failed.clear();
        self.logged_diag.clear();
        self.statuses.clear();
        viper::log!(
            "weapon-glb-replacer: loaded config (enabled={}, mappings={}, stores_readable={})",
            self.config.enabled,
            self.config.mappings.len(),
            asset_store::live_asset_stores().len()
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

    /// Returns whether `model_hash` or `asset_name` currently has an active live replacement swap.
    pub fn is_part_active(&self, model_hash: u64, asset_name: Option<&str>) -> bool {
        let name_key = asset_name.map(|n| format!("name:{}", asset_store::normalize_asset_stem(n)));
        self.active.iter().any(|a| {
            if !a.swap.is_live() {
                return false;
            }
            if let Some(ref nk) = name_key {
                if a.mapping_key == *nk {
                    return true;
                }
            }
            model_hash != 0
                && (a.model_hash == model_hash || (a.model_hash as u32) == (model_hash as u32))
        })
    }

    /// Returns the live status of a configured [`WeaponMapping`].
    pub fn mapping_status(&self, m: &WeaponMapping) -> MappingStatus {
        if !self.config.enabled || !m.enabled {
            return MappingStatus::Disabled;
        }
        let mkey = m.target.canonical_key();
        let live_entries: Vec<&ActiveDrawableSwap> = self
            .active
            .iter()
            .filter(|a| {
                a.swap.is_live() && (a.mapping_key == mkey || m.target.matches(a.model_hash))
            })
            .collect();
        if !live_entries.is_empty() {
            let verts = live_entries.iter().map(|a| a.swap.verts).sum();
            let tris = live_entries.iter().map(|a| a.swap.tris).sum();
            return MappingStatus::Live {
                drawables: live_entries.len(),
                verts,
                tris,
                source: live_entries[0].source,
            };
        }
        self.statuses
            .get(&mkey)
            .cloned()
            .unwrap_or(MappingStatus::WaitNotFound)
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
        self.logged_diag.clear();
        if !enabled {
            self.restore_all();
        } else {
            self.apply_all_resident(g);
        }
    }

    /// Upserts a mapping and immediately restores + re-applies it live on matching weapon drawables!
    pub fn upsert_and_apply(&mut self, g: &Game<'_>, mut mapping: WeaponMapping) {
        mapping.transform.sanitize();
        Self::resolve_target_keys(&mut mapping.target);
        let key_str = mapping.target.canonical_key();
        let key_hash = mapping.target.canonical_u64();
        self.restore_target(&key_str, key_hash);
        self.config.upsert(mapping);
        self.revision = self.revision.wrapping_add(1);
        self.failed.clear();
        self.logged_diag.clear();
        if self.config.enabled {
            self.apply_all_resident(g);
        }
    }

    /// Restores every active swap matching `mapping_key` or `model_hash` cleanly.
    pub fn restore_target(&mut self, mapping_key: &str, model_hash: u64) -> usize {
        let mut restored = 0usize;
        let mut keep = Vec::with_capacity(self.active.len());
        for mut entry in self.active.drain(..) {
            let matches = entry.mapping_key == mapping_key
                || (model_hash != 0
                    && (entry.model_hash == model_hash
                        || (entry.model_hash as u32) == (model_hash as u32)));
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
        self.statuses.clear();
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
        self.bind_pending_textures(g);

        if !self.config.enabled || self.config.mappings.is_empty() {
            return;
        }

        let now = sys::now_ms();
        if now.saturating_sub(self.last_maintain_ms) < 250 {
            return;
        }
        self.last_maintain_ms = now;

        // 1. Evict any swaps whose weapon drawable streamed out.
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
            viper::dlog!(
                "weapon-glb-replacer: {evicted} streamed-out weapon drawable(s) evicted; will re-apply on reload"
            );
        }

        // 2. Apply enabled mappings across DrawableStore / FragmentStore / DwdStore + equipped + world.
        self.apply_all_resident(g);
    }

    /// Resolves and applies every enabled mapping across:
    /// 1. Direct RAGE9 asset stores (`DrawableStore`, `FragmentStore`, `DwdStore`) — by
    ///    multi-namespace `atHash64_Ns`, 32-bit key, AND embedded `.#dr`/`.#ft`/`.#dd` name!
    /// 2. Currently equipped weapon & modular sub-drawables (`CWeapon` / `CWeaponComponent` / `CDrawHandler`)
    /// 3. All live `Pool::Objects` entities
    /// 4. Loaded `fwArchetype`s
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

        // Snapshot equipped weapon parts and matching world objects once per sweep.
        let equipped = scan_equipped_weapon_parts(g);
        let world_matches = collect_matching_world_drawables(|h, ename| {
            enabled_mappings
                .iter()
                .any(|m| m.target.matches_with_name(h, ename))
        });

        for mapping in &enabled_mappings {
            let mkey = mapping.target.canonical_key();
            let cand_keys = mapping.target.candidate_keys();
            let match_u32 = mapping.target.match_u32();
            let stems = mapping.target.expected_stems();

            // Collect all resident `(drawable, effective_hash, source)` for this mapping.
            let mut candidates: Vec<(usize, u64, &'static str)> = Vec::new();
            let mut add_cand = |drw: usize, h: u64, src: &'static str| {
                if drw != 0 && !candidates.iter().any(|&(d, _, _)| d == drw) {
                    candidates.push((drw, h, src));
                }
            };

            // Source 1: Direct RAGE9 asset stores (DrawableStore, FragmentStore, DwdStore)
            let store_rep =
                asset_store::resolve_live_store_drawables(&cand_keys, match_u32, &stems);
            for r in &store_rep.found {
                add_cand(r.drawable, r.store_key, r.store.label());
            }

            // Source 2: Equipped weapon & attached component sub-drawables
            for part in &equipped {
                if mapping
                    .target
                    .matches_with_name(part.model_hash, part.asset_name.as_deref())
                {
                    for &drw in &part.drawables {
                        add_cand(drw, part.model_hash, "EquippedWeapon");
                    }
                }
            }

            // Source 3: Live world CObjects
            for &(h, drw, ref ename) in &world_matches {
                if mapping.target.matches_with_name(h, ename.as_deref()) {
                    add_cand(drw, h, "WorldObject");
                }
            }

            // Source 4: Loaded archetypes for all candidate keys
            for &k in &cand_keys {
                for drw in archetype_drawables(k) {
                    add_cand(drw, k, "Archetype");
                }
            }

            if candidates.is_empty() {
                let st = match store_rep.registered_slot {
                    Some((sk, slot, _)) => MappingStatus::WaitRegisteredUnloaded {
                        store: sk.label(),
                        slot,
                    },
                    None => MappingStatus::WaitNotFound,
                };
                self.statuses.insert(mkey.clone(), st.clone());
                self.log_wait_diagnostic(mapping, &st, &store_rep, &cand_keys, &equipped);
                continue;
            }

            let mut installed_or_live = 0usize;
            let mut last_err: Option<MappingStatus> = None;

            for (drw, eff_hash, source) in candidates {
                if self.active.iter().any(|a| {
                    a.drawable == drw && a.revision == self.revision && a.swap.is_live()
                }) {
                    installed_or_live += 1;
                    continue;
                }
                if self.failed.contains(&(drw, self.revision)) {
                    continue;
                }
                match self.install_mapping_on_drawable(g, &mkey, eff_hash, drw, source, mapping) {
                    Ok(()) => installed_or_live += 1,
                    Err(err_status) => last_err = Some(err_status),
                }
            }

            if installed_or_live > 0 {
                let st = self.mapping_status(mapping);
                self.statuses.insert(mkey.clone(), st);
                self.logged_diag.remove(&mkey);
            } else if let Some(err_st) = last_err {
                let sig = format!("{:?}", err_st);
                if self.logged_diag.get(&mkey) != Some(&sig) {
                    viper::log!(
                        "weapon-glb-replacer: mapping '{}' ({}) -> {}",
                        mapping.target.display_label(),
                        mapping.glb,
                        err_st.summary()
                    );
                    self.logged_diag.insert(mkey.clone(), sig);
                }
                self.statuses.insert(mkey, err_st);
            }
        }

        self.bind_pending_textures(g);
    }

    fn log_wait_diagnostic(
        &mut self,
        mapping: &WeaponMapping,
        status: &MappingStatus,
        store_rep: &asset_store::StoreLookupReport,
        cand_keys: &[u64],
        equipped: &[DetectedWeaponPart],
    ) {
        let mkey = mapping.target.canonical_key();
        let eq_list: Vec<String> = equipped.iter().map(|p| p.display_id()).collect();
        let sig = format!("{:?}|eq={}", status, eq_list.join(","));
        if self.logged_diag.get(&mkey) == Some(&sig) {
            return;
        }
        self.logged_diag.insert(mkey, sig);

        let reg_info = match store_rep.registered_slot {
            Some((sk, slot, k)) => format!("registered in {}[{slot}] key={k:#018x} (not loaded)", sk.label()),
            None => String::from("not in DrawableStore/FragmentStore/DwdStore map"),
        };
        viper::log!(
            "weapon-glb-replacer: [WAIT] target='{}' glb='{}' joaat32=0x{:08X} keys_probed={} stores_ok={} ({reg_info}) | equipped_parts=[{}]",
            mapping.target.display_label(),
            mapping.glb,
            mapping.target.hash32(),
            cand_keys.len(),
            store_rep.stores_readable,
            eq_list.join(", ")
        );
    }

    fn install_mapping_on_drawable(
        &mut self,
        g: &Game<'_>,
        mapping_key: &str,
        model_hash: u64,
        drw: usize,
        source: &'static str,
        mapping: &WeaponMapping,
    ) -> Result<(), MappingStatus> {
        let glb_key = match self.ensure_glb_cached(g, &mapping.glb) {
            Ok(k) => k,
            Err(GlbCacheErr::Missing(f)) => {
                self.failed.push((drw, self.revision));
                return Err(MappingStatus::ErrGlbMissing(f));
            }
            Err(GlbCacheErr::Parse(e)) => {
                self.failed.push((drw, self.revision));
                return Err(MappingStatus::ErrGlbParse(e));
            }
        };

        // If an older revision was active on this exact drawable, restore it first.
        if let Some(pos) = self.active.iter().position(|a| a.drawable == drw) {
            let mut old = self.active.remove(pos);
            old.shader_guard.restore();
            old.swap.restore();
        }

        let Some(cached) = self.cache.get(&glb_key) else {
            self.failed.push((drw, self.revision));
            return Err(MappingStatus::ErrGlbMissing(mapping.glb.clone()));
        };

        let mut shader_guard = ShaderSlotGuard::default();
        if let Some(sg) = drawable_shader_group(drw) {
            shader_guard.capture_groups(&[sg], &PED_SAMPLER_HASHES);
        }

        let Some(swap) = install_weapon_drawable(drw, &cached.atlas.asset, &mapping.transform) else {
            shader_guard.discard();
            self.failed.push((drw, self.revision));
            return Err(MappingStatus::ErrHostTooSmall);
        };

        viper::log!(
            "weapon-glb-replacer: APPLIED '{}' -> '{}' via {source} hash={:#018x} drw={drw:#x} ({} verts, {} tris, mats={})",
            mapping.glb,
            mapping.target.display_label(),
            model_hash,
            swap.verts,
            swap.tris,
            cached.atlas.material_count
        );

        self.active.push(ActiveDrawableSwap {
            mapping_key: mapping_key.to_string(),
            model_hash,
            drawable: drw,
            source,
            glb_key,
            revision: self.revision,
            swap,
            shader_guard,
            textures_bound: false,
        });
        Ok(())
    }

    /// Loads, parses, builds the multi-material PBR atlas, and kicks off async GPU texture upload.
    fn ensure_glb_cached(&mut self, g: &Game<'_>, glb_name: &str) -> Result<String, GlbCacheErr> {
        let key = glb_name.trim().to_ascii_lowercase();
        let Some(path) = resolve_glb_wide_path(glb_name) else {
            return Err(GlbCacheErr::Missing(glb_name.to_string()));
        };
        let stamp = sys::file_stamp(&path).unwrap_or((0, 0));

        if let Some(existing) = self.cache.get(&key) {
            if existing.stamp == stamp {
                return Ok(key);
            }
        }

        let Some(bytes) = sys::read_file(&path, MAX_WEAPON_GLB_BYTES) else {
            return Err(GlbCacheErr::Missing(glb_name.to_string()));
        };
        let raw_asset = match GlbAsset::from_bytes_with_coords(&bytes, CoordSystem::GtaZUp) {
            Ok(a) => a,
            Err(e) => {
                let msg = format!("{e}");
                viper::log!("weapon-glb-replacer: failed to parse '{}': {msg}", glb_name);
                return Err(GlbCacheErr::Parse(msg));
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
        Ok(key)
    }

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
    let sg = unsafe {
        core::ptr::read_unaligned(
            (drw + viper_rt::layout::game::native_mesh::DRAWABLE_SHADER_GROUP) as *const usize,
        )
    };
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
    for prefix in [
        "mods\\weapon_models\\",
        "mods\\models\\",
        "weapon_models\\",
        "",
    ] {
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

        let evicted = tr.evict_streamed_out(|d| d == 0x2000_0000);
        assert_eq!(evicted, 1);
        assert_eq!(tr.active.len(), 1);
        assert!(tr.needs_install(0x2000_1000, rev1));

        tr.record_install(0xABCD_EF01, 0x2000_9000);
        assert_eq!(tr.active.len(), 2);

        let rev2 = tr.bump_revision();
        assert!(tr.needs_install(0x2000_0000, rev2));

        assert_eq!(tr.mark_restored_for_hash(0x1234_5678), 1);
        assert_eq!(tr.active.len(), 1);

        assert_eq!(tr.restore_all(), 1);
        assert_eq!(tr.restore_all(), 0);
        assert!(tr.active.is_empty());
    }

    #[test]
    fn mapping_status_reports_clear_live_wait_and_error_diagnostics() {
        let live = MappingStatus::Live {
            drawables: 1,
            verts: 640,
            tris: 420,
            source: "DrawableStore",
        };
        assert_eq!(live.short_tag(), "LIVE");
        assert!(live.summary().contains("DrawableStore"));

        let wait_reg = MappingStatus::WaitRegisteredUnloaded {
            store: "DrawableStore",
            slot: 412,
        };
        assert_eq!(wait_reg.short_tag(), "WAIT");
        assert!(wait_reg.summary().contains("DrawableStore[412]"));

        let missing = MappingStatus::ErrGlbMissing(String::from("my_stock.glb"));
        assert_eq!(missing.short_tag(), "ERR");
        assert!(missing.summary().contains("my_stock.glb"));
    }
}
