//! Weapon GLB Replacer for GTA VI (VIper `#![no_std]` mod).
//!
//! Replaces any in-game weapon or weapon-component / attachment model (receiver, barrel,
//! magazine/clip, scope, suppressor, grip, flashlight, etc.) by hex hash (`0x12345678`) or model
//! name (auto-hashed via GTA JOAAT32 lowercase) with a custom `.glb` 3D mesh from
//! `<game>\mods\weapon_models\`.
//!
//! - Native RAGE9 `rmcDrawable` / `grmModel` / `grmGeometry` in-place vertex + meshlet +
//!   multi-material PBR texture atlas replacement with 4-layer GPU VRAM flush (`sga_flush`).
//! - Supports both rigid gun parts and lightly rigged weapon meshes (slide, bolt, trigger, mag).
//! - Continuous streaming persistence + 100% clean original buffer & shader texture restore on
//!   revert, disable, or hot-reload unload.
//! - In-game Scaleform menu (`F7` default hotkey, rebindable via `[keys] menu = "..."` in
//!   `viper.toml` / VIper Launcher Key Bindings).

#![cfg_attr(not(test), no_std)]

extern crate alloc;

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;

use viper::schedule::Flow;
use viper::{Game, Key, Mod};

pub mod asset_store;
pub mod config;
pub mod engine;
pub mod menu;
pub mod mesh_pack;
pub mod sga_flush;
pub mod shader_restore;
pub mod tex_atlas;
pub mod tex_decode;
pub mod weapon_scan;

use crate::engine::WeaponGlbEngine;
use crate::menu::WeaponMenu;

viper::register!(register);

fn register(m: &mut Mod) {
    m.author("VIper Community")
        .description("Replace any in-game GTA VI weapon or gun-part model by hex hash or model name with a custom .glb 3D mesh (F7 menu).");

    // Read optional Launcher UI `[mod]` overrides (`enabled`, `mapping_0`..`mapping_63`).
    let launcher_enabled = m.setting("enabled").and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    });
    let mut launcher_mappings: Vec<String> = Vec::new();
    for i in 0..64 {
        let key = format!("mapping_{i}");
        if let Some(val) = m.setting(&key) {
            if !val.trim().is_empty() {
                launcher_mappings.push(val.to_string());
            }
        }
    }

    let menu_key = m.key_setting("menu").unwrap_or("F7").to_string();
    let shared = Rc::new(RefCell::new(WeaponGlbEngine::new(
        launcher_enabled,
        launcher_mappings,
    )));

    // F7 default hotkey, rebindable via `[keys] menu = "..."` in viper.toml / Key Bindings.
    m.menu(Key::F7, WeaponMenu::new(Rc::clone(&shared)));

    // Optional unbound quick actions for users who want direct hotkeys.
    {
        let eng = Rc::clone(&shared);
        m.unbound_action("dump_weapon_hashes", move |g: &Game<'_>| {
            let (n, ok) = eng.borrow_mut().dump_equipped_hashes(g);
            g.notify(&if ok {
                format!("Dumped {n} weapon part(s) to equipped_weapon_hashes.txt")
            } else {
                String::from("Failed to write equipped_weapon_hashes.txt")
            })
        });
    }
    {
        let eng = Rc::clone(&shared);
        m.unbound_action("reload_weapon_models", move |g: &Game<'_>| {
            let (glbs, maps) = eng.borrow_mut().reload_and_reapply(g);
            g.notify(&format!(
                "Weapon GLB Replacer reloaded ({maps} mappings, {glbs} .glb files)"
            ))
        });
    }
    {
        let eng = Rc::clone(&shared);
        m.unbound_action("restore_all_weapons", move |g: &Game<'_>| {
            let n = eng.borrow_mut().restore_all();
            g.notify(&format!("Restored {n} weapon/part drawable(s) to original."))
        });
    }

    // Start background watcher once the player enters the world.
    {
        let eng = Rc::clone(&shared);
        let key_hint = menu_key.clone();
        m.on_start(move |g: &Game<'_>| {
            {
                let mut e = eng.borrow_mut();
                e.init_files_and_config();
                e.apply_all_resident(g);
            }
            viper::log!(
                "weapon-glb-replacer: started (press {key_hint} to open Weapon GLB Replacer menu)"
            );
            let tick_eng = Rc::clone(&eng);
            g.every(100, move |g| {
                tick_eng.borrow_mut().tick(g);
                Ok(Flow::Continue)
            });
            Ok(())
        });
    }

    // Cleanly restore every patched weapon/part drawable & texture on hot-reload unload.
    {
        let eng = Rc::clone(&shared);
        m.on_unload(move |_g: &Game<'_>| {
            let n = eng.borrow_mut().restore_all();
            viper::log!("weapon-glb-replacer: unloaded cleanly ({n} drawable(s) restored)");
            Ok(())
        });
    }
}
