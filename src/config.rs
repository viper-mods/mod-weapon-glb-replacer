//! Configuration & hash resolution for Weapon GLB Replacer (`#![no_std]` + `alloc`).
//!
//! Supports `weapon_models.toml` with both `[[replace]]` array-of-tables entries and named
//! `[replace."0x12345678"]` / `[mappings."w_at_pi_supp"]` tables, plus Launcher UI `[mod]`
//! `mapping_N = "..."` lines written by `ui/index.html`.
//!
//! Targets can be specified as:
//! - 32-bit hex hash: `"0x12345678"` or `0x12345678` (matches both exact `u64` and low 32 bits)
//! - 64-bit hex hash: `"0x0000000512345678"` (exact `u64` RAGE9 `atHash64` match)
//! - Model name: `"w_at_pi_supp"` (auto-hashed via GTA JOAAT32 lowercase + live `atHash64` lookup)

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;

/// Standard GTA V / GTA VI 32-bit lowercase Jenkins one-at-a-time (JOAAT) hash.
pub const fn joaat_lower(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let mut b = bytes[i];
        if b >= b'A' && b <= b'Z' {
            b += 32;
        }
        h = h.wrapping_add(b as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Identifies which weapon or weapon-part model hash a replacement rule targets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HashTarget {
    /// 32-bit JOAAT / model hash (`0x12345678`). Matches both `h as u64` and `(model_hash as u32) == h`.
    Hash32(u32),
    /// Full 64-bit RAGE9 `atHash64` hash (upper 32 bits non-zero).
    Hash64(u64),
    /// Model name string (e.g. `"w_at_pi_supp"` or `"w_ar_duke_01_stock_01"`).
    /// Matched via `joaat_lower`, all live `atHash64_Ns` keys, and embedded `.#dr`/`.#ft`/`.#dd` names.
    Name {
        name: String,
        joaat32: u32,
        /// Optional live 64-bit hash resolved by GTA VI's `GetModelHashFromString` (ns 5).
        live64: Option<u64>,
        /// All unique 64-bit keys resolved across GTA VI's `atHash64_Ns` namespaces (`0..16`).
        all_keys: Vec<u64>,
    },
}

impl HashTarget {
    /// Parses a hex hash (`0x...`, `0X...`) or model name into a [`HashTarget`].
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            let clean: String = hex.chars().filter(|&c| c != '_').collect();
            if clean.is_empty() || clean.len() > 16 {
                return None;
            }
            let val = u64::from_str_radix(&clean, 16).ok()?;
            if val == 0 {
                return None;
            }
            if clean.len() > 8 && (val >> 32) != 0 {
                return Some(Self::Hash64(val));
            }
            return Some(Self::Hash32(val as u32));
        }
        // Decimal integer hash (e.g. signed/unsigned JOAAT from OpenIV/CodeWalker).
        if let Ok(signed) = s.parse::<i64>() {
            if signed != 0 {
                let u = signed as u64;
                if signed < 0 || u <= u32::MAX as u64 {
                    return Some(Self::Hash32(signed as u32));
                }
                return Some(Self::Hash64(u));
            }
        }
        if let Ok(u) = s.parse::<u64>() {
            if u != 0 {
                if u <= u32::MAX as u64 {
                    return Some(Self::Hash32(u as u32));
                }
                return Some(Self::Hash64(u));
            }
        }
        let stem = crate::asset_store::normalize_asset_stem(s);
        let joaat32 = joaat_lower(&stem);
        Some(Self::Name {
            name: stem,
            joaat32,
            live64: None,
            all_keys: Vec::new(),
        })
    }

    /// Creates a target directly from a live entity's 64-bit model hash.
    pub fn from_live_hash(h: u64) -> Self {
        if (h >> 32) != 0 {
            Self::Hash64(h)
        } else {
            Self::Hash32(h as u32)
        }
    }

    /// Returns whether this target matches a live entity's 64-bit `archetype::MODEL_HASH` or store key.
    pub fn matches(&self, live_hash: u64) -> bool {
        self.matches_with_name(live_hash, None)
    }

    /// Returns whether this target matches a live drawable by its 64-bit hash/store key OR its
    /// embedded RAGE9 resource name (e.g. `"w_ar_duke_01_stock_01"` / `"w_ar_duke_01_stock_01_hi"`).
    pub fn matches_with_name(&self, live_hash: u64, embedded_name: Option<&str>) -> bool {
        if let Some(ename) = embedded_name {
            let norm = crate::asset_store::normalize_asset_stem(ename);
            if !norm.is_empty() {
                match self {
                    Self::Name { name, .. } => {
                        for cand in crate::asset_store::candidate_asset_names(name) {
                            if cand.eq_ignore_ascii_case(&norm) {
                                return true;
                            }
                        }
                    }
                    Self::Hash32(h) => {
                        if joaat_lower(&norm) == *h {
                            return true;
                        }
                    }
                    Self::Hash64(_) => {}
                }
            }
        }
        if live_hash == 0 {
            return false;
        }
        match self {
            Self::Hash32(h) => live_hash == (*h as u64) || (live_hash as u32) == *h,
            Self::Hash64(h) => live_hash == *h,
            Self::Name {
                joaat32,
                live64,
                all_keys,
                ..
            } => {
                if let Some(h64) = *live64 {
                    if live_hash == h64 {
                        return true;
                    }
                }
                if all_keys.contains(&live_hash) {
                    return true;
                }
                live_hash == (*joaat32 as u64) || (live_hash as u32) == *joaat32
            }
        }
    }

    /// All 64-bit candidate keys to probe in `DrawableStore` / `FragmentStore` / `DwdStore` / `ARCHETYPE_MAP`.
    pub fn candidate_keys(&self) -> Vec<u64> {
        let mut out = Vec::new();
        let mut push = |k: u64| {
            if k != 0 && !out.contains(&k) {
                out.push(k);
            }
        };
        match self {
            Self::Hash32(h) => push(*h as u64),
            Self::Hash64(h) => push(*h),
            Self::Name {
                joaat32,
                live64,
                all_keys,
                ..
            } => {
                if let Some(h) = *live64 {
                    push(h);
                }
                for &k in all_keys {
                    push(k);
                }
                push(*joaat32 as u64);
            }
        }
        out
    }

    /// Optional 32-bit hash used for fallback matching against low 32 bits / JOAAT32.
    pub fn match_u32(&self) -> Option<u32> {
        match self {
            Self::Hash32(h) => Some(*h),
            Self::Hash64(_) => None,
            Self::Name { joaat32, .. } => Some(*joaat32),
        }
    }

    /// Expected lowercase asset stems (including `_hi` / `+hi`) for embedded resource-name matching.
    pub fn expected_stems(&self) -> Vec<String> {
        match self {
            Self::Name { name, .. } => crate::asset_store::candidate_asset_names(name),
            _ => Vec::new(),
        }
    }

    /// Stable canonical string key for deduplication and `[LIVE]`/`[WAIT]` UI tracking.
    pub fn canonical_key(&self) -> String {
        match self {
            Self::Hash32(h) => format!("h32:{h:08x}"),
            Self::Hash64(h) => format!("h64:{h:016x}"),
            Self::Name { name, .. } => format!("name:{}", name.to_ascii_lowercase()),
        }
    }

    /// Canonical 64-bit key used to deduplicate mappings.
    pub fn canonical_u64(&self) -> u64 {
        match self {
            Self::Hash32(h) => *h as u64,
            Self::Hash64(h) => *h,
            Self::Name { joaat32, live64, .. } => live64.unwrap_or(*joaat32 as u64),
        }
    }

    /// Canonical 32-bit hash (low 32 bits for Hash64, or JOAAT32 for Name).
    pub fn hash32(&self) -> u32 {
        match self {
            Self::Hash32(h) => *h,
            Self::Hash64(h) => *h as u32,
            Self::Name { joaat32, .. } => *joaat32,
        }
    }

    /// Formatted hex display string (`0xXXXXXXXX` or `0xXXXXXXXXXXXXXXXX`).
    pub fn hex_string(&self) -> String {
        match self {
            Self::Hash32(h) => format!("0x{h:08X}"),
            Self::Hash64(h) => format!("0x{h:016X}"),
            Self::Name { joaat32, .. } => format!("0x{joaat32:08X}"),
        }
    }

    /// Human-readable label for menus and logs.
    pub fn display_label(&self) -> String {
        match self {
            Self::Hash32(h) => format!("0x{h:08X}"),
            Self::Hash64(h) => format!("0x{h:016X}"),
            Self::Name { name, joaat32, .. } => format!("{name} (0x{joaat32:08X})"),
        }
    }
}

/// Transform parameters applied to a `.glb` mesh before packing into RAGE9 vertex buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformSpec {
    /// Non-uniform scale `[sx, sy, sz]` (default `[1.0, 1.0, 1.0]`).
    pub scale: [f32; 3],
    /// Local translation offset `[x, y, z]` in meters (default `[0.0, 0.0, 0.0]`).
    pub offset: [f32; 3],
    /// Euler XYZ rotation `[rx, ry, rz]` in degrees (default `[0.0, 0.0, 0.0]`).
    pub rotation: [f32; 3],
    /// Flip triangle winding order (useful for mirrored/Blender-exported assets).
    pub flip_winding: bool,
    /// Center the scaled/rotated GLB onto the host geometry's original bounding box before adding `offset`.
    pub auto_align: bool,
}

impl Default for TransformSpec {
    fn default() -> Self {
        Self {
            scale: [1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            flip_winding: false,
            auto_align: false,
        }
    }
}

impl TransformSpec {
    /// Clamps NaN/Inf fields to safe defaults so bad user edits can never corrupt vertex math.
    pub fn sanitize(&mut self) {
        for s in &mut self.scale {
            if !s.is_finite() || s.abs() < 1e-4 {
                *s = 1.0;
            } else {
                *s = s.clamp(-100.0, 100.0);
            }
        }
        for o in &mut self.offset {
            if !o.is_finite() {
                *o = 0.0;
            } else {
                *o = o.clamp(-50.0, 50.0);
            }
        }
        for r in &mut self.rotation {
            if !r.is_finite() {
                *r = 0.0;
            } else {
                *r = r.clamp(-360.0, 360.0);
            }
        }
    }

    pub fn is_uniform_scale(&self) -> bool {
        (self.scale[0] - self.scale[1]).abs() < 1e-5 && (self.scale[1] - self.scale[2]).abs() < 1e-5
    }
}

/// One weapon / weapon-part replacement rule.
#[derive(Clone, Debug, PartialEq)]
pub struct WeaponMapping {
    pub target: HashTarget,
    /// Relative filename inside `mods/weapon_models/` (e.g. `"my_suppressor.glb"`) or full path.
    pub glb: String,
    pub transform: TransformSpec,
    pub enabled: bool,
    /// Optional user note/label (e.g. `"Tactical Suppressor"`).
    pub label: String,
}

impl WeaponMapping {
    pub fn new(target: HashTarget, glb: impl Into<String>) -> Self {
        Self {
            target,
            glb: glb.into(),
            transform: TransformSpec::default(),
            enabled: true,
            label: String::new(),
        }
    }
}

/// Complete `weapon_models.toml` configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct WeaponModelsConfig {
    pub enabled: bool,
    pub mappings: Vec<WeaponMapping>,
}

impl Default for WeaponModelsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mappings: Vec::new(),
        }
    }
}

impl WeaponModelsConfig {
    /// Finds the first enabled mapping matching `live_hash`.
    pub fn find_enabled(&self, live_hash: u64) -> Option<&WeaponMapping> {
        if !self.enabled {
            return None;
        }
        self.mappings
            .iter()
            .find(|m| m.enabled && !m.glb.trim().is_empty() && m.target.matches(live_hash))
    }

    /// Finds any mapping (enabled or disabled) matching `live_hash`.
    pub fn find_any(&self, live_hash: u64) -> Option<&WeaponMapping> {
        self.mappings.iter().find(|m| m.target.matches(live_hash))
    }

    /// Finds or inserts a mutable mapping matching `mapping.target`.
    pub fn upsert(&mut self, mapping: WeaponMapping) {
        let key_str = mapping.target.canonical_key();
        let key = mapping.target.canonical_u64();
        if let Some(existing) = self.mappings.iter_mut().find(|m| {
            m.target.canonical_key() == key_str
                || m.target.canonical_u64() == key
                || m.target.matches(key)
        }) {
            *existing = mapping;
        } else {
            self.mappings.push(mapping);
        }
    }

    /// Finds any mapping matching either `live_hash` or `embedded_name`.
    pub fn find_any_with_name(
        &self,
        live_hash: u64,
        embedded_name: Option<&str>,
    ) -> Option<&WeaponMapping> {
        self.mappings
            .iter()
            .find(|m| m.target.matches_with_name(live_hash, embedded_name))
    }

    /// Removes any mapping matching `live_hash`. Returns `true` if removed.
    pub fn remove_hash(&mut self, live_hash: u64) -> bool {
        let before = self.mappings.len();
        self.mappings.retain(|m| !m.target.matches(live_hash));
        self.mappings.len() != before
    }

    /// Auto-generated first-run `weapon_models.toml` with documented examples.
    pub fn default_template() -> String {
        String::from(
            "# Weapon GLB Replacer — weapon_models.toml\n\
             # Place your custom .glb files in: <game>\\mods\\weapon_models\\\n\
             #\n\
             # In-game menu hotkey: F7 (rebindable via [keys] menu = \"...\" in viper.toml or Key Bindings)\n\
             # Tip: Press F7 -> \"Dump Equipped Weapon Hashes\" to write equipped_weapon_hashes.txt\n\
             #      with every active gun & attachment hex hash + exact Blender bounds in meters!\n\
             \n\
             enabled = true\n\
             \n\
             # Example 1: Replace a gun part by exact hex hash (receiver, barrel, clip, scope, suppressor, grip, flashlight)\n\
             # [[replace]]\n\
             # hash = \"0x12345678\"\n\
             # glb = \"my_suppressor.glb\"\n\
             # scale = [1.0, 1.0, 1.0]        # or a single float like scale = 1.0\n\
             # offset = [0.0, 0.0, 0.0]       # meters [X, Y, Z]\n\
             # rotation = [0.0, 0.0, 0.0]     # degrees [X, Y, Z]\n\
             # flip_winding = false\n\
             # auto_align = false\n\
             # enabled = true\n\
             #\n\
             # Example 2: Replace by model name (automatically hashed via GTA JOAAT32 lowercase)\n\
             # [[replace]]\n\
             # model = \"w_at_pi_supp\"\n\
             # glb = \"custom_silencer.glb\"\n\
             # scale = 1.0\n\
             # offset = [0.0, 0.0, 0.0]\n\
             # rotation = [0.0, 0.0, 0.0]\n\
             # flip_winding = false\n\
             # enabled = true\n",
        )
    }

    /// Serializes the full config cleanly back to TOML.
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        out.push_str("# Weapon GLB Replacer — weapon_models.toml\n");
        out.push_str("# Place custom .glb models in: <game>\\mods\\weapon_models\\\n\n");
        let _ = writeln!(out, "enabled = {}", self.enabled);
        for m in &self.mappings {
            out.push_str("\n[[replace]]\n");
            match &m.target {
                HashTarget::Hash32(h) => {
                    let _ = writeln!(out, "hash = \"0x{h:08X}\"");
                }
                HashTarget::Hash64(h) => {
                    let _ = writeln!(out, "hash = \"0x{h:016X}\"");
                }
                HashTarget::Name { name, .. } => {
                    let _ = writeln!(out, "model = \"{}\"", escape_toml(name));
                }
            }
            let _ = writeln!(out, "glb = \"{}\"", escape_toml(&m.glb));
            if !m.label.is_empty() {
                let _ = writeln!(out, "label = \"{}\"", escape_toml(&m.label));
            }
            let t = &m.transform;
            let _ = writeln!(
                out,
                "scale = [{}, {}, {}]",
                fmt_f32(t.scale[0]),
                fmt_f32(t.scale[1]),
                fmt_f32(t.scale[2])
            );
            let _ = writeln!(
                out,
                "offset = [{}, {}, {}]",
                fmt_f32(t.offset[0]),
                fmt_f32(t.offset[1]),
                fmt_f32(t.offset[2])
            );
            let _ = writeln!(
                out,
                "rotation = [{}, {}, {}]",
                fmt_f32(t.rotation[0]),
                fmt_f32(t.rotation[1]),
                fmt_f32(t.rotation[2])
            );
            let _ = writeln!(out, "flip_winding = {}", t.flip_winding);
            if t.auto_align {
                let _ = writeln!(out, "auto_align = true");
            }
            let _ = writeln!(out, "enabled = {}", m.enabled);
        }
        out
    }

    /// Parses `weapon_models.toml` text into a [`WeaponModelsConfig`].
    pub fn parse(src: &str) -> Self {
        let mut cfg = Self::default();
        let mut current: Option<PendingEntry> = None;
        let mut in_top = true;

        for raw_line in src.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            // Array-of-tables header: `[[replace]]` or `[[mappings]]` or `[[weapon]]`
            if line.starts_with("[[") && line.ends_with("]]") {
                if let Some(p) = current.take() {
                    if let Some(m) = p.finish() {
                        cfg.upsert(m);
                    }
                }
                let sect = line[2..line.len() - 2].trim().to_ascii_lowercase();
                if matches!(sect.as_str(), "replace" | "mappings" | "mapping" | "weapon" | "weapons") {
                    current = Some(PendingEntry::default());
                    in_top = false;
                } else {
                    in_top = false;
                }
                continue;
            }
            // Standard table header: `[replace."0x12345678"]` / `[mappings.w_at_pi_supp]` / `[mod]`
            if line.starts_with('[') && line.ends_with(']') {
                if let Some(p) = current.take() {
                    if let Some(m) = p.finish() {
                        cfg.upsert(m);
                    }
                }
                let inner = line[1..line.len() - 1].trim();
                if let Some(rest) = inner
                    .strip_prefix("replace.")
                    .or_else(|| inner.strip_prefix("mappings."))
                    .or_else(|| inner.strip_prefix("weapons."))
                {
                    let key = unquote(rest.trim());
                    let mut p = PendingEntry::default();
                    if let Some(t) = HashTarget::parse(&key) {
                        p.target = Some(t);
                    }
                    current = Some(p);
                    in_top = false;
                } else if inner.eq_ignore_ascii_case("mod") || inner.eq_ignore_ascii_case("general") {
                    in_top = true;
                } else {
                    in_top = false;
                }
                continue;
            }

            let Some((k_raw, v_raw)) = line.split_once('=') else {
                continue;
            };
            let k = k_raw.trim().to_ascii_lowercase();
            let v = v_raw.trim();

            if let Some(entry) = current.as_mut() {
                entry.apply_kv(&k, v);
            } else if in_top {
                if k == "enabled" {
                    if let Some(b) = parse_bool(v) {
                        cfg.enabled = b;
                    }
                } else if k.starts_with("mapping_") {
                    if let Some(m) = parse_compact_mapping(&unquote(v)) {
                        cfg.upsert(m);
                    }
                }
            }
        }

        if let Some(p) = current.take() {
            if let Some(m) = p.finish() {
                cfg.upsert(m);
            }
        }
        cfg
    }
}

#[derive(Default)]
struct PendingEntry {
    target: Option<HashTarget>,
    glb: String,
    label: String,
    transform: TransformSpec,
    enabled: Option<bool>,
}

impl PendingEntry {
    fn apply_kv(&mut self, k: &str, v: &str) {
        match k {
            "hash" | "model" | "target" => {
                let s = unquote(v);
                if let Some(t) = HashTarget::parse(&s) {
                    self.target = Some(t);
                }
            }
            "glb" | "file" | "mesh" => {
                self.glb = unquote(v);
            }
            "label" | "name" => {
                self.label = unquote(v);
            }
            "scale" => {
                if let Some(arr) = parse_vec3(v) {
                    self.transform.scale = arr;
                } else if let Some(u) = parse_f32(v) {
                    self.transform.scale = [u, u, u];
                }
            }
            "offset" | "pos" | "position" => {
                if let Some(arr) = parse_vec3(v) {
                    self.transform.offset = arr;
                }
            }
            "rotation" | "rot" => {
                if let Some(arr) = parse_vec3(v) {
                    self.transform.rotation = arr;
                }
            }
            "flip_winding" | "flip" => {
                if let Some(b) = parse_bool(v) {
                    self.transform.flip_winding = b;
                }
            }
            "auto_align" | "align" => {
                if let Some(b) = parse_bool(v) {
                    self.transform.auto_align = b;
                }
            }
            "enabled" => {
                if let Some(b) = parse_bool(v) {
                    self.enabled = Some(b);
                }
            }
            _ => {}
        }
    }

    fn finish(mut self) -> Option<WeaponMapping> {
        let target = self.target?;
        if self.glb.trim().is_empty() {
            return None;
        }
        self.transform.sanitize();
        Some(WeaponMapping {
            target,
            glb: self.glb,
            transform: self.transform,
            enabled: self.enabled.unwrap_or(true),
            label: self.label,
        })
    }
}

/// Parses a single-line compact mapping string written by the Launcher UI into `[mod]`
/// (`mapping_0 = "hash|glb|sx,sy,sz|ox,oy,oz|rx,ry,rz|flip|align|enabled|label"`).
pub fn parse_compact_mapping(raw: &str) -> Option<WeaponMapping> {
    let parts: Vec<&str> = raw.split('|').collect();
    if parts.len() < 2 {
        return None;
    }
    let target = HashTarget::parse(parts[0])?;
    let glb = parts[1].trim();
    if glb.is_empty() {
        return None;
    }
    let mut transform = TransformSpec::default();
    if let Some(s) = parts.get(2) {
        if let Some(v) = parse_csv3(s) {
            transform.scale = v;
        } else if let Some(u) = parse_f32(s) {
            transform.scale = [u, u, u];
        }
    }
    if let Some(s) = parts.get(3) {
        if let Some(v) = parse_csv3(s) {
            transform.offset = v;
        }
    }
    if let Some(s) = parts.get(4) {
        if let Some(v) = parse_csv3(s) {
            transform.rotation = v;
        }
    }
    if let Some(s) = parts.get(5) {
        transform.flip_winding = parse_bool(s).unwrap_or(false);
    }
    if let Some(s) = parts.get(6) {
        transform.auto_align = parse_bool(s).unwrap_or(false);
    }
    let enabled = parts.get(7).and_then(|s| parse_bool(s)).unwrap_or(true);
    let label = parts.get(8).map(|s| s.trim().to_string()).unwrap_or_default();
    transform.sanitize();
    Some(WeaponMapping {
        target,
        glb: glb.to_string(),
        transform,
        enabled,
        label,
    })
}

/// Formats a [`WeaponMapping`] into the compact Launcher UI pipe-delimited string.
pub fn format_compact_mapping(m: &WeaponMapping) -> String {
    let key = match &m.target {
        HashTarget::Name { name, .. } => name.clone(),
        _ => m.target.hex_string(),
    };
    let t = &m.transform;
    format!(
        "{}|{}|{},{},{}|{},{},{}|{},{},{}|{}|{}|{}|{}",
        key,
        m.glb,
        fmt_f32(t.scale[0]),
        fmt_f32(t.scale[1]),
        fmt_f32(t.scale[2]),
        fmt_f32(t.offset[0]),
        fmt_f32(t.offset[1]),
        fmt_f32(t.offset[2]),
        fmt_f32(t.rotation[0]),
        fmt_f32(t.rotation[1]),
        fmt_f32(t.rotation[2]),
        if t.flip_winding { 1 } else { 0 },
        if t.auto_align { 1 } else { 0 },
        if m.enabled { 1 } else { 0 },
        m.label.replace('|', " ")
    )
}

fn strip_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        return s[1..s.len() - 1].to_string();
    }
    s.to_string()
}

fn escape_toml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            _ => out.push(c),
        }
    }
    out
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_f32(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let s = s.trim();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    parse_csv3(inner)
}

fn parse_csv3(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split(',').map(|p| parse_f32(p));
    let x = it.next()??;
    let y = it.next()??;
    let z = it.next()??;
    if it.next().is_some() {
        return None;
    }
    Some([x, y, z])
}

fn fmt_f32(v: f32) -> String {
    let v = if v.abs() < 1e-6 { 0.0 } else { v };
    let s = format!("{v:.4}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joaat_lower_matches_canonical_gta_hashes() {
        // Verified GTA V / GTA VI JOAAT32 vectors:
        assert_eq!(joaat_lower("WEAPON_UNARMED"), 0xA271_9263);
        assert_eq!(joaat_lower("weapon_unarmed"), 0xA271_9263);
        assert_eq!(joaat_lower("SKEL_ROOT"), 0x6686_685C);
        assert_eq!(joaat_lower("skel_root"), 0x6686_685C);
        assert_eq!(joaat_lower("w_at_pi_supp"), joaat_lower("W_AT_PI_SUPP"));
        assert_ne!(joaat_lower("w_at_pi_supp"), 0);
    }

    #[test]
    fn hash_target_parses_hex32_hex64_decimal_and_names() {
        let h32 = HashTarget::parse("0x1234abcd").unwrap();
        assert_eq!(h32, HashTarget::Hash32(0x1234_ABCD));
        assert!(h32.matches(0x0000_0000_1234_ABCD));
        assert!(h32.matches(0x0000_0005_1234_ABCD));
        assert!(!h32.matches(0x1234_ABCE));

        let h64 = HashTarget::parse("0x000000051234ABCD").unwrap();
        assert_eq!(h64, HashTarget::Hash64(0x0000_0005_1234_ABCD));
        assert!(h64.matches(0x0000_0005_1234_ABCD));
        assert!(!h64.matches(0x0000_0000_1234_ABCD));

        let name = HashTarget::parse("w_at_pi_supp").unwrap();
        let expected = joaat_lower("w_at_pi_supp");
        assert!(name.matches(expected as u64));
        assert!(name.matches(0x0000_0005_0000_0000 | expected as u64));
        assert_eq!(name.hash32(), expected);
    }

    #[test]
    fn toml_parse_and_roundtrip_serialize() {
        let src = r#"
            # Top comment
            enabled = true

            [[replace]]
            hash = "0xDEADBEEF"
            glb = "my_suppressor.glb"
            label = "Tactical Suppressor"
            scale = 1.25
            offset = [0.01, -0.02, 0.03]
            rotation = [0.0, 90.0, -15.5]
            flip_winding = true
            auto_align = true
            enabled = true

            [[replace]]
            model = "w_at_ar_flsh"
            glb = "laser_light.glb"
            scale = [1.0, 1.5, 0.8]
            enabled = false

            [replace."0xCAFEBABE"]
            glb = "holo_sight.glb"
            offset = [0.0, 0.05, 0.04]
        "#;

        let parsed = WeaponModelsConfig::parse(src);
        assert!(parsed.enabled);
        assert_eq!(parsed.mappings.len(), 3);

        let m0 = &parsed.mappings[0];
        assert_eq!(m0.target, HashTarget::Hash32(0xDEAD_BEEF));
        assert_eq!(m0.glb, "my_suppressor.glb");
        assert_eq!(m0.label, "Tactical Suppressor");
        assert_eq!(m0.transform.scale, [1.25, 1.25, 1.25]);
        assert_eq!(m0.transform.offset, [0.01, -0.02, 0.03]);
        assert_eq!(m0.transform.rotation, [0.0, 90.0, -15.5]);
        assert!(m0.transform.flip_winding);
        assert!(m0.transform.auto_align);
        assert!(m0.enabled);

        let m1 = &parsed.mappings[1];
        assert_eq!(m1.glb, "laser_light.glb");
        assert_eq!(m1.transform.scale, [1.0, 1.5, 0.8]);
        assert!(!m1.enabled);
        assert!(parsed.find_enabled(joaat_lower("w_at_ar_flsh") as u64).is_none());
        assert!(parsed.find_any(joaat_lower("w_at_ar_flsh") as u64).is_some());

        let m2 = &parsed.mappings[2];
        assert_eq!(m2.target, HashTarget::Hash32(0xCAFE_BABE));
        assert_eq!(m2.glb, "holo_sight.glb");

        // Round-trip serialization preserves every entry and value.
        let serialized = parsed.serialize();
        let reparsed = WeaponModelsConfig::parse(&serialized);
        assert_eq!(reparsed, parsed);
    }

    #[test]
    fn compact_mapping_roundtrip_matches_launcher_ui() {
        let mut m = WeaponMapping::new(HashTarget::Hash32(0x1122_3344), "scope_acog.glb");
        m.transform.scale = [1.0, 1.2, 1.0];
        m.transform.offset = [0.0, 0.04, 0.02];
        m.transform.rotation = [0.0, 0.0, 180.0];
        m.transform.flip_winding = true;
        m.transform.auto_align = false;
        m.enabled = true;
        m.label = String::from("ACOG 4x");

        let compact = format_compact_mapping(&m);
        let back = parse_compact_mapping(&compact).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn default_template_parses_cleanly_with_zero_active_mappings() {
        let tpl = WeaponModelsConfig::default_template();
        let parsed = WeaponModelsConfig::parse(&tpl);
        assert!(parsed.enabled);
        assert!(parsed.mappings.is_empty());
    }

    #[test]
    fn w_ar_duke_01_stock_01_resolves_name_extensions_hi_variants_and_hash64_keys() {
        let mut target = HashTarget::parse("W_AR_Duke_01_Stock_01.ydr").unwrap();
        let expected_j32 = joaat_lower("w_ar_duke_01_stock_01");
        assert_eq!(target.hash32(), expected_j32);
        assert_eq!(target.canonical_key(), "name:w_ar_duke_01_stock_01");

        // Attach a simulated GTA VI atHash64_Ns key from DrawableStore
        let store_key64: u64 = 0x5A12_9988_7766_5544;
        if let HashTarget::Name { all_keys, .. } = &mut target {
            all_keys.push(store_key64);
        }

        // Matches by exact 64-bit store key, 32-bit JOAAT, exact embedded name, AND _hi variant!
        assert!(target.matches(store_key64));
        assert!(target.matches(expected_j32 as u64));
        assert!(target.matches_with_name(0, Some("w_ar_duke_01_stock_01")));
        assert!(target.matches_with_name(0, Some("w_ar_duke_01_stock_01_hi")));
        assert!(target.matches_with_name(0, Some("w_ar_duke_01_stock_01+hi")));
        assert!(!target.matches_with_name(0, Some("w_ar_duke_01_barrel_01")));

        // 32-bit hex hash target ALSO matches by embedded resource name!
        let hex_target = HashTarget::Hash32(expected_j32);
        assert!(hex_target.matches_with_name(0, Some("w_ar_duke_01_stock_01")));
    }
}
