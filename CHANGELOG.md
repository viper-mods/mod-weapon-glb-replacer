# Changelog

## v0.1.0

- Initial release of **Weapon GLB Replacer** for GTA VI (VIper).
- Native RAGE9 `rmcDrawable` / `grmModel` / `grmGeometry` + 4-layer GPU VRAM flush (`sga_flush`) replacement engine for any in-game weapon or weapon-part / attachment model by 32-bit/64-bit hex hash or model name (auto-hashed via GTA JOAAT32 lowercase).
- Supports both rigid weapon attachments and lightly rigged weapon meshes (slide, bolt, trigger, magazine bone palette matching, or clean bone-0 rigid binding).
- Multi-material PBR RGBA8 diffuse + sRGB-precompensated normal atlas builder (`tex_atlas`) with streaming-ref-pinned shader restoration (`shader_restore`).
- `weapon_models.toml` configuration (auto-created with documented examples on first run) supporting per-part `scale` (uniform or `[x, y, z]`), `offset` (meters), `rotation` (degrees XYZ), `flip_winding`, `auto_align`, and `enabled`.
- In-game Scaleform menu (`F7` default hotkey, rebindable via `viper.toml` / Key Bindings): inspects currently held weapon + all attached components, 1-click `.glb` assignment, live Scale / Offset / Rotation fine-tuning with instant GPU re-flush, `equipped_weapon_hashes.txt` Blender bounds dumper, hot config reload, and clean original restore.
- Custom VIper Launcher configuration UI (`ui/index.html`) with live JOAAT32 hash calculator and visual mapping editor.
