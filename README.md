# Weapon GLB Replacer (`viper-weapon-glb-replacer`)

Replace any in-game GTA VI weapon or weapon-part / attachment model (receiver, barrel, magazine/clip, scope, suppressor, grip, flashlight, stock) by its **hex hash** (`0x12345678`) or **model name** (auto-hashed with GTA JOAAT32 lowercase) using custom `.glb` 3D meshes.

## Quick Start

1. Drop your custom `.glb` meshes into `<game>\mods\weapon_models\`.
2. Launch GTA VI with VIper and equip any weapon.
3. Press **F7** (rebindable via `[keys] menu = "..."` in `viper.toml` or VIper Launcher Key Bindings):
   - Open **Equipped Weapon & Parts** to see the exact hex hash, vertex count, rig info, and meter dimensions of your held gun and every attached part.
   - Pick any `.glb` from `mods\weapon_models\` with 1 click and fine-tune **Scale**, **Offset**, and **Rotation** live in-game.
   - Click **Save Mapping to `weapon_models.toml`** to persist across sessions.
   - Click **Dump Equipped Weapon Hashes** to generate `equipped_weapon_hashes.txt` with exact Blender bounds (`min`, `max`, `size`, `center` in meters) and ready-to-paste TOML snippets.

## `mods\weapon_models.toml` Format

```toml
enabled = true

[[replace]]
hash = "0x12345678"
glb = "my_suppressor.glb"
scale = [1.0, 1.0, 1.0]
offset = [0.0, 0.0, 0.0]
rotation = [0.0, 0.0, 0.0]
flip_winding = false
auto_align = false
enabled = true
```
