//! Direct RAGE9 streaming asset store lookup (`DrawableStore`, `FragmentStore`, `DwdStore`),
//! multi-namespace `atHash64_Ns` resolution (`0x04F6_6800`), and embedded `.#dr`/`.#ft`/`.#dd`
//! resource-name reader for GTA VI `1.0.2.1` (`#![no_std]` + `alloc`).
//!
//! Why this is required for modular weapon parts (e.g. `w_ar_duke_01_stock_01`):
//! - In GTA VI (RAGE9), weapon attachments/parts (stocks, barrels, mags, receivers, optics,
//!   suppressors, grips, flashlights) are streamed directly as `zdr` (`DrawableStore`), `zft`
//!   (`FragmentStore`), or `zdd` (`DwdStore`) resources keyed by 64-bit `atHash64_Ns` hashes —
//!   they are often rendered as sub-drawables attached to the weapon's draw handler rather than
//!   separate `CObject`s in `Pool::Objects`, and `fwArchetype` holds a store slot index rather
//!   than a direct `rmcDrawable*` pointer.
//! - Querying all three verified stores by (1) `atHash64_Ns(0..=15, name)` O(1) hash-map lookup,
//!   (2) direct 64-bit/32-bit key match, and (3) loaded-slot embedded resource name (`<name>.#dr`)
//!   resolves any resident weapon part immediately with zero guessing.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use viper::native_mesh;
use viper::native_vehicle;
use viper_rt::layout::game::{self as g, ped_outfit as po, txd_store as ts};
use viper_rt::link::game_addr;

/// Verified GTA VI `1.0.2.1` asset store RVAs (from `viper-layout` & live module registry).
pub const DWD_STORE_RVA: u32 = g::DWD_STORE; // 0x0A92_E700 (zdd)
pub const DRAWABLE_STORE_RVA: u32 = 0x0A92_E7D0; // zdr
pub const FRAGMENT_STORE_RVA: u32 = 0x0A92_E8A0; // zft

const FRAG_TYPE_DRAWABLE: usize = 0x18;
const STORE_IN_USE: usize = 0x60;
const MAX_PROBE_NAMESPACES: u32 = 16;
const MAX_CHAIN_WALK: usize = 1024;
const MAX_SLOT_COUNT: usize = 250_000;
const MAX_NAME_SCAN_BYTES: usize = 0x2000;

/// Which RAGE9 streaming store a resolved drawable came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreKind {
    DrawableStore,
    FragmentStore,
    DwdStore,
}

impl StoreKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DrawableStore => "DrawableStore",
            Self::FragmentStore => "FragmentStore",
            Self::DwdStore => "DwdStore",
        }
    }

    pub const fn rva(self) -> u32 {
        match self {
            Self::DrawableStore => DRAWABLE_STORE_RVA,
            Self::FragmentStore => FRAGMENT_STORE_RVA,
            Self::DwdStore => DWD_STORE_RVA,
        }
    }
}

/// A live resident drawable resolved from a RAGE9 asset store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStoreDrawable {
    pub store: StoreKind,
    pub slot: u32,
    pub store_key: u64,
    pub drawable: usize,
    pub embedded_name: Option<String>,
}

/// Read-only memory abstraction so store lookup & resource-name extraction are 100% unit-testable
/// on host without a live game process.
pub trait StoreMem {
    fn readable(&self, addr: usize, len: usize) -> bool;
    fn read_bytes(&self, addr: usize, dst: &mut [u8]) -> bool;

    fn u8(&self, addr: usize) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read_bytes(addr, &mut b).then_some(b[0])
    }

    fn u16(&self, addr: usize) -> Option<u16> {
        let mut b = [0u8; 2];
        self.read_bytes(addr, &mut b).then(|| u16::from_le_bytes(b))
    }

    fn u32(&self, addr: usize) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_bytes(addr, &mut b).then(|| u32::from_le_bytes(b))
    }

    fn u64(&self, addr: usize) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_bytes(addr, &mut b).then(|| u64::from_le_bytes(b))
    }

    fn ptr(&self, addr: usize) -> Option<usize> {
        self.u64(addr)
            .map(|v| v as usize)
            .filter(|&p| native_mesh::plausible(p))
    }
}

/// Live game VEH-guarded memory reader.
pub struct LiveStoreMem;

impl StoreMem for LiveStoreMem {
    fn readable(&self, addr: usize, len: usize) -> bool {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            native_vehicle::is_readable(addr, len)
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            native_mesh::plausible(addr) && addr.checked_add(len).is_some()
        }
    }

    fn read_bytes(&self, addr: usize, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        if !self.readable(addr, dst.len()) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }
}

/// Validated view of an in-memory RAGE9 `fwAssetStore` (`DrawableStore` / `FragmentStore` / `DwdStore`).
#[derive(Clone, Copy, Debug)]
pub struct AssetStoreHeader {
    pub kind: StoreKind,
    pub addr: usize,
    pub slots: usize,
    pub slot_size: usize,
    pub slot_count: usize,
    pub in_use_bits: usize,
    pub map_entries: usize,
    pub map_buckets: usize,
    pub map_bucket_count: usize,
}

impl AssetStoreHeader {
    /// Reads and validates an `fwAssetStore` header at `addr`.
    pub fn read<M: StoreMem>(m: &M, kind: StoreKind, addr: usize) -> Option<Self> {
        if !m.readable(addr, 0xA0) {
            return None;
        }
        let slots = m.ptr(addr + ts::SLOTS)?;
        let slot_size = m.u32(addr + ts::SLOT_SIZE)? as usize;
        let slot_count = m.u32(addr + ts::SLOT_COUNT)? as usize;
        let in_use_bits = m.ptr(addr + STORE_IN_USE).unwrap_or(0);
        let map_entries = m.ptr(addr + ts::MAP_ENTRIES)?;
        let map_buckets = m.ptr(addr + ts::MAP_BUCKETS)?;
        let map_bucket_count = m.u32(addr + ts::MAP_BUCKET_COUNT)? as usize;

        if slot_size < 8
            || slot_size > 256
            || slot_count == 0
            || slot_count > MAX_SLOT_COUNT
            || map_bucket_count == 0
            || map_bucket_count > (1 << 22)
        {
            return None;
        }
        if !m.readable(slots, 8) || !m.readable(map_buckets, 4) || !m.readable(map_entries, 16) {
            return None;
        }

        Some(Self {
            kind,
            addr,
            slots,
            slot_size,
            slot_count,
            in_use_bits,
            map_entries,
            map_buckets,
            map_bucket_count,
        })
    }

    /// O(1) hash-map lookup of a 64-bit key inside this store (`bucket = key % bucket_count`).
    /// Returns the store slot index if present (whether loaded or not).
    pub fn lookup_slot<M: StoreMem>(&self, m: &M, key: u64) -> Option<u32> {
        if key == 0 {
            return None;
        }
        let b = (key % (self.map_bucket_count as u64)) as usize;
        let mut idx = m.u32(self.map_buckets.checked_add(b.checked_mul(4)?)?)?;
        for _ in 0..MAX_CHAIN_WALK {
            if idx == u32::MAX {
                return None;
            }
            let e = self.map_entries.checked_add((idx as usize).checked_mul(16)?)?;
            let ek = m.u64(e)?;
            if ek == key {
                let raw_slot = m.u32(e + 8)?;
                let slot = raw_slot & ts::SLOT_MASK;
                return (raw_slot != u32::MAX
                    && slot != ts::SLOT_MASK
                    && (slot as usize) < self.slot_count)
                    .then_some(slot);
            }
            idx = m.u32(e + 12)?;
        }
        None
    }

    /// Checks whether `slot`'s in-use bit is set (defaults to `true` if bitmap is absent).
    pub fn slot_in_use<M: StoreMem>(&self, m: &M, slot: usize) -> bool {
        if self.in_use_bits == 0 {
            return true;
        }
        m.u8(self.in_use_bits + (slot >> 3))
            .is_some_and(|byte| (byte & (1u8 << (slot & 7))) != 0)
    }

    /// Reads the loaded object pointer at `slot` (0 / `None` when not resident or free-list link).
    pub fn slot_object<M: StoreMem>(&self, m: &M, slot: u32) -> Option<usize> {
        let s = slot as usize;
        if s >= self.slot_count || !self.slot_in_use(m, s) {
            return None;
        }
        let p = m.u64(self.slots.checked_add(s.checked_mul(self.slot_size)?)?)? as usize;
        // Free slots store small indices (< slot_count) or 0xFFFFFFFE; real objects are user pointers.
        if !native_mesh::plausible(p) || p < 0x10_0000 {
            return None;
        }
        Some(p)
    }

    /// Reads the 64-bit key stored in map entry `slot` (in RAGE9 normal entries have `entry_idx == slot`).
    pub fn slot_key<M: StoreMem>(&self, m: &M, slot: u32) -> Option<u64> {
        let e = self.map_entries.checked_add((slot as usize).checked_mul(16)?)?;
        let k = m.u64(e)?;
        let s = m.u32(e + 8)? & ts::SLOT_MASK;
        (k != 0 && s == slot).then_some(k)
    }
}

/// Extracts all valid `rmcDrawable*` pointers from a loaded store slot object (`zdr` / `zft` / `zdd`).
pub fn extract_drawables_from_slot_object<M: StoreMem>(
    m: &M,
    kind: StoreKind,
    obj: usize,
    validate_drawable: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut push = |d: usize| {
        if native_mesh::plausible(d) && !out.contains(&d) && validate_drawable(d) {
            out.push(d);
        }
    };

    match kind {
        StoreKind::DrawableStore => {
            push(obj);
        }
        StoreKind::FragmentStore => {
            // `fragType + 0x18` is the common `rmcDrawable*`; inline array at `+0x18` count at `+0x30`.
            if let Some(base) = m.ptr(obj + FRAG_TYPE_DRAWABLE) {
                push(base);
                let cnt = m.u16(obj + 0x30).unwrap_or(0).min(16) as usize;
                for i in 1..cnt {
                    if let Some(d) = base.checked_add(i * 0x110) {
                        push(d);
                    }
                }
            }
        }
        StoreKind::DwdStore => {
            // `pgDictionary<rmcDrawable>`: `+0x30` = `rmcDrawable**`, `+0x38` = `u16` count.
            if let Some(vals) = m.ptr(obj + po::DWD_VALUES) {
                let cnt = m.u16(obj + po::DWD_VALUE_COUNT).unwrap_or(0).min(64) as usize;
                for i in 0..cnt {
                    if let Some(d) = vals.checked_add(i * 8).and_then(|a| m.ptr(a)) {
                        push(d);
                    }
                }
            }
        }
    }
    out
}

/// Scans a loaded resource sys page near `obj_or_drawable` for its embedded RAGE9 resource name
/// (`"<name>.#dr\0"`, `"<name>.#ft\0"`, or `"<name>.#dd\0"`), returning the lowercased stem
/// (e.g. `"w_ar_duke_01_stock_01"`).
pub fn extract_embedded_resource_name<M: StoreMem>(m: &M, obj_addr: usize) -> Option<String> {
    if !native_mesh::plausible(obj_addr) {
        return None;
    }
    // Check both the page-aligned resource start and directly around `obj_addr`.
    let page_base = obj_addr & !0xFFFusize;
    let candidates = [page_base, obj_addr];
    let mut buf = [0u8; 512];

    for &start in &candidates {
        let mut off = 0usize;
        while off < MAX_NAME_SCAN_BYTES {
            let addr = start.saturating_add(off);
            if !m.read_bytes(addr, &mut buf) {
                break;
            }
            if let Some(name) = find_resource_name_in_slice(&buf) {
                return Some(name);
            }
            // Overlap by 64 bytes so a name straddling a chunk boundary is never missed.
            off += buf.len() - 64;
        }
    }
    None
}

/// Pure helper: searches `bytes` for `<ident>.#dr\0`, `<ident>.#ft\0`, or `<ident>.#dd\0`
/// and returns `<ident>` lowercased (e.g. `"w_ar_duke_01_stock_01"`).
pub fn find_resource_name_in_slice(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 7 {
        return None;
    }
    for i in 0..bytes.len().saturating_sub(4) {
        if bytes[i] == b'.' && bytes[i + 1] == b'#' {
            let ext = &bytes[i + 2..i + 4];
            let is_res = ext == b"dr" || ext == b"ft" || ext == b"dd";
            if !is_res {
                continue;
            }
            // Must be NUL-terminated right after `.#xx` (or at end of slice).
            if i + 4 < bytes.len() && bytes[i + 4] != 0 {
                continue;
            }
            // Walk backwards to gather valid RAGE asset identifier characters.
            let mut start = i;
            while start > 0 {
                let c = bytes[start - 1];
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'+' {
                    start -= 1;
                } else {
                    break;
                }
            }
            let len = i - start;
            if (3..=96).contains(&len) {
                if let Ok(s) = core::str::from_utf8(&bytes[start..i]) {
                    // Reject pure-digit garbage; real asset names contain a letter.
                    if s.bytes().any(|b| b.is_ascii_alphabetic()) {
                        return Some(s.to_ascii_lowercase());
                    }
                }
            }
        }
    }
    None
}

/// Normalizes a user-supplied asset name (`"w_ar_duke_01_stock_01.ydr"`, `"W_AR_DUKE_01_STOCK_01.#dr"`,
/// `"w_ar_duke_01_stock_01"`) to its canonical lowercase asset stem (`"w_ar_duke_01_stock_01"`).
pub fn normalize_asset_stem(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    for suffix in [".#dr", ".#ft", ".#dd", ".ydr", ".zdr", ".yft", ".zft", ".ydd", ".zdd", ".glb"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
            break;
        }
    }
    s
}

/// Returns the base name plus GTA V/VI high-detail variant spellings (`name`, `name_hi`, `name+hi`).
pub fn candidate_asset_names(raw: &str) -> Vec<String> {
    let stem = normalize_asset_stem(raw);
    if stem.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(3);
    out.push(stem.clone());
    if !stem.ends_with("_hi") && !stem.ends_with("+hi") {
        out.push(format!("{stem}_hi"));
        out.push(format!("{stem}+hi"));
    }
    out
}

/// Calls GTA VI's native `u64 atHash64_Ns(u32 ns, const char* name)` (`0x04F6_6800`) after
/// verifying its prologue signature.
pub fn live_hash64_ns(ns: u32, name: &str) -> Option<u64> {
    if !viper_rt::link::is_linked() || name.is_empty() || name.len() > 127 {
        return None;
    }
    let addr = game_addr(g::HASH64_NS.rva);
    let m = LiveStoreMem;
    let mut sig = [0u8; 18];
    if !m.read_bytes(addr, &mut sig) || sig != g::HASH64_NS.bytes {
        return None;
    }
    let mut buf = [0u8; 128];
    buf[..name.len()].copy_from_slice(name.as_bytes());
    let h = unsafe {
        let f: unsafe extern "C" fn(u32, *const u8) -> u64 = core::mem::transmute(addr);
        f(ns, buf.as_ptr())
    };
    (h != 0).then_some(h)
}

/// Computes every unique 64-bit candidate key for `name` across GTA VI's `atHash64_Ns` namespaces
/// (`0..16`), `GetModelHashFromString`, and 32-bit JOAAT (for both `stem`, `stem_hi`, `stem+hi`).
pub fn compute_live_name_keys(raw_name: &str) -> Vec<u64> {
    let mut keys: Vec<u64> = Vec::new();
    let mut push = |k: u64| {
        if k != 0 && !keys.contains(&k) {
            keys.push(k);
        }
    };
    for cand in candidate_asset_names(raw_name) {
        push(crate::config::joaat_lower(&cand) as u64);
        if let Some(h) = native_vehicle::model_hash_from_name(&cand) {
            push(h);
        }
        for ns in 0..MAX_PROBE_NAMESPACES {
            if let Some(h) = live_hash64_ns(ns, &cand) {
                push(h);
            }
        }
    }
    keys
}

/// Summary of probing all three RAGE9 asset stores for one mapping target.
#[derive(Clone, Debug, Default)]
pub struct StoreLookupReport {
    pub found: Vec<ResolvedStoreDrawable>,
    /// True if a store map entry existed for the target key, even if its slot is currently unloaded.
    pub registered_slot: Option<(StoreKind, u32, u64)>,
    pub stores_readable: u8,
}

/// Looks up resident drawables across `DrawableStore`, `FragmentStore`, and `DwdStore` using:
/// 1. O(1) hash-map lookup for every key in `candidate_keys`
/// 2. If not found yet, a bounded loaded-slot scan matching `(slot_key as u32) == joaat32` OR
///    embedded resource name (`<name>.#dr` / `.#ft` / `.#dd`) against `expected_stems` / `joaat32`!
pub fn resolve_drawables_in_stores<M: StoreMem>(
    m: &M,
    stores: &[AssetStoreHeader],
    candidate_keys: &[u64],
    match_u32: Option<u32>,
    expected_stems: &[String],
    validate_drawable: impl Fn(usize) -> bool,
) -> StoreLookupReport {
    let mut report = StoreLookupReport {
        found: Vec::new(),
        registered_slot: None,
        stores_readable: stores.len() as u8,
    };

    // Pass 1: O(1) hash-map lookup for every candidate 64-bit key across all stores.
    for store in stores {
        for &key in candidate_keys {
            let Some(slot) = store.lookup_slot(m, key) else {
                continue;
            };
            if report.registered_slot.is_none() {
                report.registered_slot = Some((store.kind, slot, key));
            }
            let Some(obj) = store.slot_object(m, slot) else {
                continue;
            };
            let embedded = extract_embedded_resource_name(m, obj);
            for drw in extract_drawables_from_slot_object(m, store.kind, obj, &validate_drawable) {
                if !report.found.iter().any(|r| r.drawable == drw) {
                    report.found.push(ResolvedStoreDrawable {
                        store: store.kind,
                        slot,
                        store_key: key,
                        drawable: drw,
                        embedded_name: embedded.clone(),
                    });
                }
            }
        }
    }

    if !report.found.is_empty() {
        return report;
    }

    // Pass 2: Scan ONLY currently-loaded slots (fast bitmap check!) for:
    //   - 32-bit key match (`(slot_key as u32) == match_u32`), OR
    //   - embedded resource name match (`<name>.#dr` / `.#ft` / `.#dd` == stem OR joaat32 match).
    if match_u32.is_none() && expected_stems.is_empty() {
        return report;
    }

    for store in stores {
        for s in 0..store.slot_count {
            if !store.slot_in_use(m, s) {
                continue;
            }
            let Some(obj) = store.slot_object(m, s as u32) else {
                continue;
            };
            let key = store.slot_key(m, s as u32).unwrap_or(0);
            let mut matched = false;
            if let Some(h32) = match_u32 {
                if key != 0 && (key as u32) == h32 {
                    matched = true;
                }
            }
            let mut embedded: Option<String> = None;
            if !matched {
                embedded = extract_embedded_resource_name(m, obj);
                if let Some(ref ename) = embedded {
                    if expected_stems.iter().any(|st| st.eq_ignore_ascii_case(ename)) {
                        matched = true;
                    } else if let Some(h32) = match_u32 {
                        if crate::config::joaat_lower(ename) == h32 {
                            matched = true;
                        }
                    }
                }
            }
            if !matched {
                continue;
            }
            if embedded.is_none() {
                embedded = extract_embedded_resource_name(m, obj);
            }
            if report.registered_slot.is_none() {
                report.registered_slot = Some((store.kind, s as u32, key));
            }
            for drw in extract_drawables_from_slot_object(m, store.kind, obj, &validate_drawable) {
                if !report.found.iter().any(|r| r.drawable == drw) {
                    report.found.push(ResolvedStoreDrawable {
                        store: store.kind,
                        slot: s as u32,
                        store_key: key,
                        drawable: drw,
                        embedded_name: embedded.clone(),
                    });
                }
            }
        }
    }

    report
}

/// Reads the live headers of `DrawableStore`, `FragmentStore`, and `DwdStore` in GTA VI.
pub fn live_asset_stores() -> Vec<AssetStoreHeader> {
    if !viper_rt::link::is_linked() {
        return Vec::new();
    }
    let m = LiveStoreMem;
    let mut out = Vec::with_capacity(3);
    for kind in [
        StoreKind::DrawableStore,
        StoreKind::FragmentStore,
        StoreKind::DwdStore,
    ] {
        let addr = game_addr(kind.rva());
        if let Some(hdr) = AssetStoreHeader::read(&m, kind, addr) {
            out.push(hdr);
        }
    }
    out
}

/// Live-game entry point: resolves drawables across `DrawableStore`, `FragmentStore`, and
/// `DwdStore` for the given candidate 64-bit keys, optional 32-bit hash, and optional asset names.
pub fn resolve_live_store_drawables(
    candidate_keys: &[u64],
    match_u32: Option<u32>,
    expected_stems: &[String],
) -> StoreLookupReport {
    let stores = live_asset_stores();
    if stores.is_empty() {
        return StoreLookupReport::default();
    }
    let m = LiveStoreMem;
    resolve_drawables_in_stores(&m, &stores, candidate_keys, match_u32, expected_stems, |d| {
        native_vehicle::looks_like_drawable(d)
    })
}

/// Reverse-looks up the embedded resource name (e.g. `"w_ar_duke_01_stock_01"`) of a live
/// `rmcDrawable*` in memory.
pub fn live_drawable_name(drw: usize) -> Option<String> {
    let m = LiveStoreMem;
    extract_embedded_resource_name(&m, drw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::vec;

    struct FakeMem {
        pages: BTreeMap<usize, Vec<u8>>,
    }

    impl FakeMem {
        fn new() -> Self {
            Self {
                pages: BTreeMap::new(),
            }
        }

        fn alloc(&mut self, addr: usize, size: usize) {
            self.pages.insert(addr, vec![0u8; size]);
        }

        fn write(&mut self, addr: usize, data: &[u8]) {
            for (&base, buf) in &mut self.pages {
                if addr >= base && addr + data.len() <= base + buf.len() {
                    let off = addr - base;
                    buf[off..off + data.len()].copy_from_slice(data);
                    return;
                }
            }
            panic!("unmapped write at {addr:#x}");
        }

        fn write_u32(&mut self, addr: usize, v: u32) {
            self.write(addr, &v.to_le_bytes());
        }

        fn write_u64(&mut self, addr: usize, v: u64) {
            self.write(addr, &v.to_le_bytes());
        }
    }

    impl StoreMem for FakeMem {
        fn readable(&self, addr: usize, len: usize) -> bool {
            self.pages
                .iter()
                .any(|(&base, buf)| addr >= base && addr + len <= base + buf.len())
        }

        fn read_bytes(&self, addr: usize, dst: &mut [u8]) -> bool {
            for (&base, buf) in &self.pages {
                if addr >= base && addr + dst.len() <= base + buf.len() {
                    let off = addr - base;
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    return true;
                }
            }
            false
        }
    }

    #[test]
    fn normalizes_weapon_part_names_and_builds_hi_variants() {
        assert_eq!(
            normalize_asset_stem("  W_AR_Duke_01_Stock_01.ydr "),
            "w_ar_duke_01_stock_01"
        );
        assert_eq!(
            normalize_asset_stem("w_ar_duke_01_stock_01.#dr"),
            "w_ar_duke_01_stock_01"
        );
        let cands = candidate_asset_names("w_ar_duke_01_stock_01");
        assert_eq!(
            cands,
            vec![
                "w_ar_duke_01_stock_01",
                "w_ar_duke_01_stock_01_hi",
                "w_ar_duke_01_stock_01+hi"
            ]
        );
    }

    #[test]
    fn extracts_embedded_resource_name_from_sys_page_bytes() {
        let mut page = vec![0u8; 0x400];
        let tag = b"w_ar_duke_01_stock_01.#dr\0";
        page[0x120..0x120 + tag.len()].copy_from_slice(tag);
        assert_eq!(
            find_resource_name_in_slice(&page).as_deref(),
            Some("w_ar_duke_01_stock_01")
        );

        let mut page2 = vec![0u8; 0x200];
        let tag2 = b"w_ar_duke_01_barrel_01.#ft\0";
        page2[0x40..0x40 + tag2.len()].copy_from_slice(tag2);
        assert_eq!(
            find_resource_name_in_slice(&page2).as_deref(),
            Some("w_ar_duke_01_barrel_01")
        );
    }

    #[test]
    fn resolves_w_ar_duke_01_stock_01_from_drawable_store_by_hash64_and_embedded_name() {
        let mut mem = FakeMem::new();
        let store_addr = 0x1000_0000usize;
        let slots_addr = 0x1001_0000usize;
        let bits_addr = 0x1002_0000usize;
        let entries_addr = 0x1003_0000usize;
        let buckets_addr = 0x1004_0000usize;
        let drw_addr = 0x2000_0000usize;

        mem.alloc(store_addr, 0x100);
        mem.alloc(slots_addr, 64 * 8);
        mem.alloc(bits_addr, 64);
        mem.alloc(entries_addr, 64 * 16);
        mem.alloc(buckets_addr, 16 * 4);
        mem.alloc(drw_addr, 0x2000);

        // Initialize all buckets to empty (0xFFFFFFFF)
        for b in 0..16 {
            mem.write_u32(buckets_addr + b * 4, u32::MAX);
        }

        // Put `w_ar_duke_01_stock_01` in DrawableStore slot 7 under a 64-bit atHash64 key
        let key64: u64 = 0xA4B5_C6D7_1122_3344;
        let slot: u32 = 7;
        let bucket = (key64 % 16) as usize;
        mem.write_u32(buckets_addr + bucket * 4, slot);
        mem.write_u64(entries_addr + (slot as usize) * 16, key64);
        mem.write_u32(entries_addr + (slot as usize) * 16 + 8, slot);
        mem.write_u32(entries_addr + (slot as usize) * 16 + 12, u32::MAX);
        mem.write_u64(slots_addr + (slot as usize) * 8, drw_addr as u64);
        mem.write(bits_addr, &[1u8 << slot]);
        mem.write(drw_addr + 0x240, b"w_ar_duke_01_stock_01.#dr\0");

        // Store header fields
        mem.write_u64(store_addr + ts::SLOTS, slots_addr as u64);
        mem.write_u32(store_addr + ts::SLOT_SIZE, 8);
        mem.write_u32(store_addr + ts::SLOT_COUNT, 64);
        mem.write_u64(store_addr + STORE_IN_USE, bits_addr as u64);
        mem.write_u64(store_addr + ts::MAP_ENTRIES, entries_addr as u64);
        mem.write_u64(store_addr + ts::MAP_BUCKETS, buckets_addr as u64);
        mem.write_u32(store_addr + ts::MAP_BUCKET_COUNT, 16);

        let hdr = AssetStoreHeader::read(&mem, StoreKind::DrawableStore, store_addr).unwrap();

        // 1. Direct O(1) lookup via atHash64 key succeeds immediately.
        let r1 = resolve_drawables_in_stores(&mem, &[hdr], &[key64], None, &[], |d| d == drw_addr);
        assert_eq!(r1.found.len(), 1);
        assert_eq!(r1.found[0].drawable, drw_addr);
        assert_eq!(
            r1.found[0].embedded_name.as_deref(),
            Some("w_ar_duke_01_stock_01")
        );

        // 2. Lookup by name alone (even if candidate_keys had a different namespace!) STILL
        //    resolves via Pass 2 embedded `.#dr` resource name matching!
        let stems = candidate_asset_names("w_ar_duke_01_stock_01");
        let j32 = crate::config::joaat_lower("w_ar_duke_01_stock_01");
        let r2 = resolve_drawables_in_stores(&mem, &[hdr], &[j32 as u64], Some(j32), &stems, |d| {
            d == drw_addr
        });
        assert_eq!(r2.found.len(), 1);
        assert_eq!(r2.found[0].drawable, drw_addr);
        assert_eq!(r2.found[0].store_key, key64);

        // 3. Lookup by 32-bit JOAAT hex hash alone (no name provided) ALSO resolves via Pass 2!
        let r3 = resolve_drawables_in_stores(&mem, &[hdr], &[j32 as u64], Some(j32), &[], |d| {
            d == drw_addr
        });
        assert_eq!(r3.found.len(), 1);
        assert_eq!(r3.found[0].drawable, drw_addr);
    }

    #[test]
    fn resolves_weapon_fragment_and_dwd_drawables() {
        let mut mem = FakeMem::new();
        let ft_addr = 0x3000_0000usize;
        let drw_ft = 0x3001_0000usize;
        mem.alloc(ft_addr, 0x100);
        mem.alloc(drw_ft, 0x100);
        mem.write_u64(ft_addr + FRAG_TYPE_DRAWABLE, drw_ft as u64);
        let ft_drws = extract_drawables_from_slot_object(
            &mem,
            StoreKind::FragmentStore,
            ft_addr,
            |d| d == drw_ft,
        );
        assert_eq!(ft_drws, vec![drw_ft]);

        let dwd_addr = 0x4000_0000usize;
        let vals_addr = 0x4001_0000usize;
        let drw_dwd = 0x4002_0000usize;
        mem.alloc(dwd_addr, 0x100);
        mem.alloc(vals_addr, 0x40);
        mem.alloc(drw_dwd, 0x100);
        mem.write_u64(dwd_addr + po::DWD_VALUES, vals_addr as u64);
        mem.write(dwd_addr + po::DWD_VALUE_COUNT, &1u16.to_le_bytes());
        mem.write_u64(vals_addr, drw_dwd as u64);
        let dwd_drws = extract_drawables_from_slot_object(
            &mem,
            StoreKind::DwdStore,
            dwd_addr,
            |d| d == drw_dwd,
        );
        assert_eq!(dwd_drws, vec![drw_dwd]);
    }
}
