# Changelog

## v0.1.1

- **Fixed modular weapon part models (e.g. `w_ar_duke_01_stock_01`) staying `[WAIT]` and not replacing**:
  - Added direct RAGE9 streaming asset-store resolution across **`DrawableStore`** (`zdr`, `0x0A92_E7D0`), **`FragmentStore`** (`zft`, `0x0A92_E8A0`), and **`DwdStore`** (`zdd`, `0x0A92_E700`) — modular gun attachments (stocks, barrels, magazines, scopes, suppressors, grips, flashlights) live directly in these streaming stores rather than only as separate `CObject` entities.
  - Added multi-namespace `atHash64_Ns` (`0x04F6_6800`, namespaces `0..16`) + `_hi`/`+hi` high-detail variant resolution AND loaded-slot embedded resource-name matching (`<name>.#dr` / `.#ft` / `.#dd`), so named targets like `w_ar_duke_01_stock_01` (with or without `.ydr`/`.#dr` suffix, any case) and 32-bit/64-bit hex hashes match immediately when resident.
  - Deepened `CWeapon` / `CWeaponComponent` / `CDrawHandler` sub-drawable traversal so attached gun part drawables appear individually with their real asset name + hex hash in **F7 -> Equipped Weapon & Parts** and `equipped_weapon_hashes.txt`.
  - Fixed `[LIVE]` vs `[WAIT]` status tracking when a mapping resolves via a 64-bit store key or embedded name, and added clear per-mapping status tags (`[LIVE]`, `[WAIT]`, `[ERR]`, `[OFF]`) + non-spammy diagnostic logging in `viper_weapon_glb_replacer.log`.

## v0.1.0

- Initial release of **Weapon GLB Replacer** for GTA VI (VIper).
- Native RAGE9 `rmcDrawable` / `grmModel` / `grmGeometry` + 4-layer GPU VRAM flush (`sga_flush`) replacement engine for any in-game weapon or weapon-part / attachment model by 32-bit/64-bit hex hash or model name (auto-hashed via GTA JOAAT32 lowercase).
- Supports both rigid weapon attachments and lightly rigged weapon meshes (slide, bolt, trigger, magazine bone palette matching, or clean bone-0 rigid binding).
- Multi-material PBR RGBA8 diffuse + sRGB-precompensated normal atlas builder (`tex_atlas`) with streaming-ref-pinned shader restoration (`shader_restore`).
- `weapon_models.toml` configuration (auto-created with documented examples on first run) supporting per-part `scale` (uniform or `[x, y, z]`), `offset` (meters), `rotation` (degrees XYZ), `flip_winding`, `auto_align`, and `enabled`.
- In-game Scaleform menu (`F7` default hotkey, rebindable via `viper.toml` / Key Bindings): inspects currently held weapon + all attached components, 1-click `.glb` assignment, live Scale / Offset / Rotation fine-tuning with instant GPU re-flush, `equipped_weapon_hashes.txt` Blender bounds dumper, hot config reload, and clean original restore.
- Custom VIper Launcher configuration UI (`ui/index.html`) with live JOAAT32 hash calculator and visual mapping editor.
