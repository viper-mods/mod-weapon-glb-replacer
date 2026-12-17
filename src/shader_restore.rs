//! Exact RAGE9 shader texture slot save/restore with streaming texture ref pinning.
//!
//! Fixes black skin after `SWAP RESTORED` caused by two bugs in `viper::native_mesh`'s
//! `ShaderTextureBackup` (pinned to `ccc29904`):
//! 1. `ShaderTextureBackup::restore()` erroneously dereferenced `*(data + 0x10)` as an extra
//!    indirection when `data = *(shader + SHADER_DATA)` (`+0x10`) is *already* the `u64[]` slot
//!    table read directly by `grcInstanceData::GetTextureView(data, slot)` (`0x04EE12A0`) and
//!    `grmShader::SetTextureBySlot(shader, slot, ...)` (`0x04F66840`). Because `*(data + 0x10)`
//!    read slot #2's value as a pointer, the readability check failed and silently skipped
//!    restoring all 59 `DiffuseTex` / `BumpTex` / `SpecTex` slots.
//! 2. Streamed ped skin textures store a tagged streaming reference (`0x8000_0000_0000_0000 | ref`)
//!    in `data[slot]`. When `SetTextureByHash` overwrites the slot, `SetTextureBySlot` calls
//!    `STREAMING_TEX_REF_RELEASE(ref, 0x20)`. Without pinning `ref` via `STREAMING_TEX_REF_ADDREF`
//!    before overwriting and passing `streaming_ref` back on restore, RAGE9 evicts the skin
//!    texture and leaves the ped black until save reload.

use alloc::vec::Vec;
use viper::native_mesh;

const SG_SHADERS: usize = 0x10;
const SG_COUNT: usize = 0x18;
const SHADER_DATA: usize = 0x10;
const MAX_GROUP_SHADERS: usize = 128;

const VAR_TYPE_TEXTURE: u8 = 0;
const HASH_DIFFUSE_TEX: u32 = 0xC8E8_C282;
const HASH_BUMP_TEX: u32 = 0xD7C3_8241;
const HASH_SPEC_TEX: u32 = 0xC1C0_1CC4;
const HASH_ALT_DIFFUSE: u32 = native_mesh::HASH_ALT_DIFFUSE;

/// Bit 63 in `grcInstanceData[slot]` marks a RAGE9 streaming texture reference pointer.
pub const STREAMING_REF_TAG: u64 = 0x8000_0000_0000_0000;
pub const STREAMING_REF_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

/// Extra ped detail / micro-bump / SSS / skin / dirt / wear overlay sampler hashes neutralized
/// on custom `.glb` / `.vrm` swaps so host clothing weave and skin pores never bleed through.
pub const HASH_DETAIL_TEX: u32 = 0x7C00_55B9;
pub const HASH_DETAIL_BUMP: u32 = 0x0CD2_7763;
pub const HASH_ZERO_OVERLAYS: [u32; 6] = [
    0x12F4_EBEB,
    0x0814_A7FC,
    0x5078_6037,
    0xF758_9342,
    0x7190_CD19,
    0xCDB6_A6B5,
];

/// All ped sampler variable hashes overwritten by native mesh / body-pack texture binding
/// (diffuse, bump, spec, alt-diffuse/SHINE_2, detail, detail-bump, and 6 skin/wrinkle/dirt masks).
pub const PED_SAMPLER_HASHES: [u32; 12] = [
    HASH_DIFFUSE_TEX,
    HASH_BUMP_TEX,
    HASH_SPEC_TEX,
    HASH_ALT_DIFFUSE,
    HASH_DETAIL_TEX,
    HASH_DETAIL_BUMP,
    0x12F4_EBEB,
    0x0814_A7FC,
    0x5078_6037,
    0xF758_9342,
    0x7190_CD19,
    0xCDB6_A6B5,
];

#[inline]
fn plausible(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_8000_0000_0000
}

/// Decodes a raw 64-bit `data[slot]` word into `Some(streaming_ref)` if tagged, or `None`.
#[inline]
pub const fn decode_streaming_ref(raw: u64) -> Option<usize> {
    if (raw & STREAMING_REF_TAG) != 0 {
        let ptr = (raw & STREAMING_REF_MASK) as usize;
        if ptr >= 0x1_0000 {
            return Some(ptr);
        }
    }
    None
}

/// Computes the `view` argument to pass to `grmShader::SetTextureBySlot` (`0x04F66840`).
///
/// In GTA VI 1.0.2.1 (`0x144F66873: test r9, r9; je 0x144F668AF`), a zero `view` short-circuits
/// BEFORE checking `streaming_ref` (`rcx`). When `streaming_ref != 0`, `0x144F6687B` jumps past
/// dereferencing `view` and writes `STREAMING_REF_TAG | streaming_ref` directly, so passing a
/// non-zero sentinel `1` when `prev_view == 0 && streaming_ref != 0` ensures the streaming ref is
/// always restored without dereferencing the sentinel.
#[inline]
pub const fn restore_view_arg(prev_view: usize, streaming_ref: usize) -> usize {
    if prev_view != 0 {
        prev_view
    } else if streaming_ref != 0 {
        1
    } else {
        0
    }
}

/// Snapshot of one shader sampler slot prior to overwriting it with a custom texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedSlot {
    pub shader: usize,
    pub slot: u16,
    pub var_type: u8,
    pub var_hash: u32,
    pub orig_raw: u64,
    pub prev_view: usize,
    /// Non-zero when `orig_raw` carried `STREAMING_REF_TAG`; we hold +1 refcount until restored.
    pub streaming_ref: usize,
    /// Raw slot value observed after our swap bound its custom texture (0 if not yet bound).
    pub bound_raw: u64,
}

/// Abstraction over RAGE9 shader memory/native calls so `ShaderSlotGuard` logic is 100% testable
/// on host without a live game process.
pub trait ShaderSlotOps {
    fn shader_data(&self, shader: usize) -> Option<usize>;
    fn read_slot_raw(&self, data: usize, slot: u16) -> Option<u64>;
    fn get_texture_view(&self, data: usize, slot: u16) -> usize;
    fn is_our_view(&self, view: usize) -> bool;
    fn addref_streaming(&mut self, ref_ptr: usize);
    fn release_streaming(&mut self, ref_ptr: usize);
    fn set_texture_by_slot(
        &mut self,
        shader: usize,
        slot: u16,
        var_type: u8,
        view: usize,
        streaming_ref: usize,
    );
}

/// Live game implementation of [`ShaderSlotOps`].
struct LiveShaderOps;

impl ShaderSlotOps for LiveShaderOps {
    fn shader_data(&self, shader: usize) -> Option<usize> {
        if !plausible(shader) || !viper::native_vehicle::is_readable(shader, 0x40) {
            return None;
        }
        let data = unsafe { core::ptr::read_unaligned((shader + SHADER_DATA) as *const usize) };
        plausible(data).then_some(data)
    }

    fn read_slot_raw(&self, data: usize, slot: u16) -> Option<u64> {
        let addr = data.checked_add((slot as usize) * 8)?;
        if !viper::native_vehicle::is_readable(addr, 8) {
            return None;
        }
        Some(unsafe { core::ptr::read_unaligned(addr as *const u64) })
    }

    fn get_texture_view(&self, data: usize, slot: u16) -> usize {
        native_mesh::instance_get_texture_view(data, slot)
    }

    fn is_our_view(&self, view: usize) -> bool {
        native_mesh::OUR_VIEWS.contains(view)
    }

    fn addref_streaming(&mut self, ref_ptr: usize) {
        native_mesh::streaming_tex_ref_addref(ref_ptr);
    }

    fn release_streaming(&mut self, ref_ptr: usize) {
        native_mesh::streaming_tex_ref_release(ref_ptr);
    }

    fn set_texture_by_slot(
        &mut self,
        shader: usize,
        slot: u16,
        var_type: u8,
        view: usize,
        streaming_ref: usize,
    ) {
        native_mesh::shader_set_texture_by_slot(shader, slot, var_type, view, streaming_ref);
    }
}

/// Statistics returned by [`ShaderSlotGuard::restore_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreStats {
    pub total: usize,
    pub restored: usize,
    pub streaming_refs_restored: usize,
    pub skipped_unreadable: usize,
    pub skipped_unchanged: usize,
}

/// Saves and pins every original texture slot across one or more `grmShaderGroup*`s before a
/// custom mesh texture is bound, and restores all of them cleanly on revert.
#[derive(Clone, Debug, Default)]
pub struct ShaderSlotGuard {
    pub slots: Vec<CapturedSlot>,
}

impl ShaderSlotGuard {
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Captures a single `(shader, slot, var_hash)` entry using `ops`, pinning any tagged
    /// streaming texture reference so RAGE9 cannot evict it when overwritten.
    pub fn capture_slot_with<O: ShaderSlotOps>(
        &mut self,
        ops: &mut O,
        shader: usize,
        slot: u16,
        var_hash: u32,
    ) -> bool {
        if self.slots.iter().any(|s| s.shader == shader && s.slot == slot) {
            return false;
        }
        let Some(data) = ops.shader_data(shader) else {
            return false;
        };
        let Some(orig_raw) = ops.read_slot_raw(data, slot) else {
            return false;
        };
        let prev_view = ops.get_texture_view(data, slot);
        // If this slot ALREADY holds one of our runtime views (e.g. shared shader across swaps),
        // do not overwrite the original backup with our temporary view.
        if ops.is_our_view(prev_view) {
            return false;
        }
        let streaming_ref = decode_streaming_ref(orig_raw).unwrap_or(0);
        if streaming_ref != 0 {
            ops.addref_streaming(streaming_ref);
        }
        self.slots.push(CapturedSlot {
            shader,
            slot,
            var_type: VAR_TYPE_TEXTURE,
            var_hash,
            orig_raw,
            prev_view,
            streaming_ref,
            bound_raw: 0,
        });
        true
    }

    /// Captures all ped sampler slots (`DiffuseTex`, `BumpTex`, `SpecTex`, `HASH_ALT_DIFFUSE`)
    /// across `shader_groups` BEFORE custom textures are bound.
    pub fn capture_groups(&mut self, shader_groups: &[usize], hashes: &[u32]) -> usize {
        let mut ops = LiveShaderOps;
        let mut captured = 0usize;
        for &sg in shader_groups {
            if !plausible(sg) || !viper::native_vehicle::is_readable(sg, SG_COUNT + 2) {
                continue;
            }
            let sh_arr = unsafe { core::ptr::read_unaligned((sg + SG_SHADERS) as *const usize) };
            let sh_cnt = (unsafe { core::ptr::read_unaligned((sg + SG_COUNT) as *const u16) }
                as usize)
                .min(MAX_GROUP_SHADERS);
            if !plausible(sh_arr)
                || sh_cnt == 0
                || !viper::native_vehicle::is_readable(sh_arr, sh_cnt * 8)
            {
                continue;
            }
            for si in 0..sh_cnt {
                let shader =
                    unsafe { core::ptr::read_unaligned((sh_arr + si * 8) as *const usize) };
                if !plausible(shader) {
                    continue;
                }
                for &var_hash in hashes {
                    let Some(slot) =
                        native_mesh::shader_var_slot(shader, var_hash, VAR_TYPE_TEXTURE)
                    else {
                        continue;
                    };
                    if self.capture_slot_with(&mut ops, shader, slot, var_hash) {
                        captured += 1;
                    }
                }
            }
        }
        if captured > 0 {
            let pinned = self.slots.iter().filter(|s| s.streaming_ref != 0).count();
            viper::dlog!(
                "weapon-glb-replacer: shader_guard captured {captured} slots (total={}, pinned_streaming_refs={pinned})",
                self.slots.len()
            );
        }
        captured
    }

    /// Records the post-bind raw slot values after `tick_texture` binds custom textures so restore
    /// can positively identify every slot we modified even if `OUR_VIEWS` is full.
    pub fn snapshot_bound_with<O: ShaderSlotOps>(&mut self, ops: &O) -> usize {
        let mut changed = 0usize;
        for s in &mut self.slots {
            if s.bound_raw != 0 {
                continue;
            }
            let Some(data) = ops.shader_data(s.shader) else {
                continue;
            };
            let Some(cur_raw) = ops.read_slot_raw(data, s.slot) else {
                continue;
            };
            if cur_raw != s.orig_raw {
                s.bound_raw = cur_raw;
                changed += 1;
            }
        }
        changed
    }

    /// Live-game wrapper around [`Self::snapshot_bound_with`].
    pub fn snapshot_bound(&mut self) -> usize {
        let ops = LiveShaderOps;
        self.snapshot_bound_with(&ops)
    }

    /// Restores every captured slot to its exact original native view / streaming reference and
    /// releases all pinned streaming refcounts. Drains `self.slots` so double-restore is a no-op.
    pub fn restore_with<O: ShaderSlotOps>(&mut self, ops: &mut O) -> RestoreStats {
        let mut stats = RestoreStats {
            total: self.slots.len(),
            ..RestoreStats::default()
        };
        for s in self.slots.drain(..) {
            let Some(data) = ops.shader_data(s.shader) else {
                stats.skipped_unreadable += 1;
                if s.streaming_ref != 0 {
                    ops.release_streaming(s.streaming_ref);
                }
                continue;
            };
            let Some(cur_raw) = ops.read_slot_raw(data, s.slot) else {
                stats.skipped_unreadable += 1;
                if s.streaming_ref != 0 {
                    ops.release_streaming(s.streaming_ref);
                }
                continue;
            };
            let cur_view = ops.get_texture_view(data, s.slot);
            let is_modified = cur_raw != s.orig_raw;
            let matches_ours = (s.bound_raw != 0 && cur_raw == s.bound_raw)
                || ops.is_our_view(cur_view)
                || (s.bound_raw == 0 && is_modified);

            if is_modified && matches_ours {
                let view_arg = restore_view_arg(s.prev_view, s.streaming_ref);
                ops.set_texture_by_slot(s.shader, s.slot, s.var_type, view_arg, s.streaming_ref);
                stats.restored += 1;
                if s.streaming_ref != 0 {
                    stats.streaming_refs_restored += 1;
                }
            } else {
                stats.skipped_unchanged += 1;
            }

            if s.streaming_ref != 0 {
                ops.release_streaming(s.streaming_ref);
            }
        }
        stats
    }

    /// Live-game wrapper around [`Self::restore_with`].
    pub fn restore(&mut self) -> RestoreStats {
        let mut ops = LiveShaderOps;
        let stats = self.restore_with(&mut ops);
        if stats.total > 0 {
            viper::dlog!(
                "weapon-glb-replacer: shader_guard restored {}/{} slots (streaming_refs={}, unchanged={}, unreadable={})",
                stats.restored,
                stats.total,
                stats.streaming_refs_restored,
                stats.skipped_unchanged,
                stats.skipped_unreadable
            );
        }
        stats
    }

    /// Releases any pinned streaming references without touching live shader memory (used when a
    /// drawable has already streamed out).
    pub fn discard_with<O: ShaderSlotOps>(&mut self, ops: &mut O) {
        for s in self.slots.drain(..) {
            if s.streaming_ref != 0 {
                ops.release_streaming(s.streaming_ref);
            }
        }
    }

    pub fn discard(&mut self) {
        let mut ops = LiveShaderOps;
        self.discard_with(&mut ops);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;

    #[derive(Default)]
    struct MockOps {
        shader_to_data: BTreeMap<usize, usize>,
        slots: BTreeMap<(usize, u16), u64>,
        raw_to_view: BTreeMap<u64, usize>,
        our_views: Vec<usize>,
        refcounts: BTreeMap<usize, i32>,
        set_calls: Vec<(usize, u16, u8, usize, usize)>,
    }

    impl MockOps {
        fn set_slot(&mut self, shader: usize, data: usize, slot: u16, raw: u64, view: usize) {
            self.shader_to_data.insert(shader, data);
            self.slots.insert((data, slot), raw);
            self.raw_to_view.insert(raw, view);
        }

        /// Simulates RAGE9's `grmShader::SetTextureBySlot` (`0x144F66840`) exact refcount semantics.
        fn simulate_overwrite(&mut self, shader: usize, slot: u16, new_view: usize) {
            let data = self.shader_to_data[&shader];
            let old_raw = self.slots[&(data, slot)];
            self.slots.insert((data, slot), new_view as u64);
            self.raw_to_view.insert(new_view as u64, new_view);
            self.our_views.push(new_view);
            if let Some(old_ref) = decode_streaming_ref(old_raw) {
                *self.refcounts.entry(old_ref).or_insert(0) -= 1;
            }
        }
    }

    impl ShaderSlotOps for MockOps {
        fn shader_data(&self, shader: usize) -> Option<usize> {
            self.shader_to_data.get(&shader).copied()
        }
        fn read_slot_raw(&self, data: usize, slot: u16) -> Option<u64> {
            self.slots.get(&(data, slot)).copied()
        }
        fn get_texture_view(&self, data: usize, slot: u16) -> usize {
            let raw = self.slots.get(&(data, slot)).copied().unwrap_or(0);
            self.raw_to_view.get(&raw).copied().unwrap_or(0)
        }
        fn is_our_view(&self, view: usize) -> bool {
            view != 0 && self.our_views.contains(&view)
        }
        fn addref_streaming(&mut self, ref_ptr: usize) {
            *self.refcounts.entry(ref_ptr).or_insert(0) += 1;
        }
        fn release_streaming(&mut self, ref_ptr: usize) {
            *self.refcounts.entry(ref_ptr).or_insert(0) -= 1;
        }
        fn set_texture_by_slot(
            &mut self,
            shader: usize,
            slot: u16,
            var_type: u8,
            view: usize,
            streaming_ref: usize,
        ) {
            self.set_calls.push((shader, slot, var_type, view, streaming_ref));
            let data = self.shader_to_data[&shader];
            let old_raw = self.slots.get(&(data, slot)).copied().unwrap_or(0);
            if view != 0 && streaming_ref != 0 {
                self.slots.insert((data, slot), STREAMING_REF_TAG | (streaming_ref as u64));
                *self.refcounts.entry(streaming_ref).or_insert(0) += 1;
            } else {
                self.slots.insert((data, slot), view as u64);
            }
            if let Some(old_ref) = decode_streaming_ref(old_raw) {
                *self.refcounts.entry(old_ref).or_insert(0) -= 1;
            }
        }
    }

    #[test]
    fn captures_pins_and_restores_all_59_slots_with_balanced_streaming_refs() {
        let mut ops = MockOps::default();
        let mut guard = ShaderSlotGuard::default();

        // Simulate 59 DiffuseTex/BumpTex/SpecTex slots on Jason (mix of streamed & direct views).
        for i in 0..59usize {
            let shader = 0x1000_0000 + i * 0x80;
            let data = 0x2000_0000 + i * 0x80;
            let slot = (i % 7) as u16;
            if i % 2 == 0 {
                let sref = 0x3000_0000 + i * 0x20;
                ops.refcounts.insert(sref, 1);
                let view = if i == 0 { 0 } else { 0x4000_0000 + i * 0x20 };
                ops.set_slot(shader, data, slot, STREAMING_REF_TAG | (sref as u64), view);
            } else {
                let view = 0x5000_0000 + i * 0x20;
                ops.set_slot(shader, data, slot, view as u64, view);
            }
            assert!(guard.capture_slot_with(&mut ops, shader, slot, HASH_DIFFUSE_TEX));
        }
        assert_eq!(guard.slots.len(), 59);

        // Overwrite all 59 slots with our custom texture; every streamed texture must stay >= 1!
        let custom_view = 0x7000_1234;
        for i in 0..59usize {
            let shader = 0x1000_0000 + i * 0x80;
            let slot = (i % 7) as u16;
            ops.simulate_overwrite(shader, slot, custom_view);
            if i % 2 == 0 {
                let sref = 0x3000_0000 + i * 0x20;
                assert_eq!(ops.refcounts[&sref], 1, "streaming ref must stay pinned during swap");
            }
        }
        assert_eq!(guard.snapshot_bound_with(&ops), 59);

        // Restore all 59 slots and verify original raw words + balanced refcounts (== 1).
        let stats = guard.restore_with(&mut ops);
        assert_eq!(stats.total, 59);
        assert_eq!(stats.restored, 59);
        assert_eq!(stats.streaming_refs_restored, 30);
        assert_eq!(stats.skipped_unreadable, 0);
        assert_eq!(stats.skipped_unchanged, 0);

        for i in 0..59usize {
            let data = 0x2000_0000 + i * 0x80;
            let slot = (i % 7) as u16;
            if i % 2 == 0 {
                let sref = 0x3000_0000 + i * 0x20;
                assert_eq!(ops.slots[&(data, slot)], STREAMING_REF_TAG | (sref as u64));
                assert_eq!(ops.refcounts[&sref], 1, "streaming ref must return to exact initial refcount");
            } else {
                let view = 0x5000_0000 + i * 0x20;
                assert_eq!(ops.slots[&(data, slot)], view as u64);
            }
        }

        // Second restore must be a clean no-op (idempotent).
        let second = guard.restore_with(&mut ops);
        assert_eq!(second.total, 0);
        assert_eq!(second.restored, 0);
    }

    #[test]
    fn restore_view_arg_uses_nonzero_sentinel_when_streaming_ref_has_null_view() {
        assert_eq!(restore_view_arg(0x1234_5678, 0), 0x1234_5678);
        assert_eq!(restore_view_arg(0x1234_5678, 0x9999_0000), 0x1234_5678);
        assert_eq!(restore_view_arg(0, 0x9999_0000), 1);
        assert_eq!(restore_view_arg(0, 0), 0);
    }

    #[test]
    fn skips_duplicate_and_already_bound_slots_and_releases_ref_when_unreadable() {
        let mut ops = MockOps::default();
        let mut guard = ShaderSlotGuard::default();
        let sref = 0x3000_1000;
        ops.refcounts.insert(sref, 1);
        ops.set_slot(0x1000_0000, 0x2000_0000, 2, STREAMING_REF_TAG | (sref as u64), 0x4000_0000);

        assert!(guard.capture_slot_with(&mut ops, 0x1000_0000, 2, HASH_DIFFUSE_TEX));
        assert!(!guard.capture_slot_with(&mut ops, 0x1000_0000, 2, HASH_DIFFUSE_TEX));

        // Simulate shader streamed out before restore.
        ops.shader_to_data.remove(&0x1000_0000);
        let stats = guard.restore_with(&mut ops);
        assert_eq!(stats.skipped_unreadable, 1);
        assert_eq!(stats.restored, 0);
        assert_eq!(ops.refcounts[&sref], 1, "pinned ref still released when shader streamed out");
    }
}
