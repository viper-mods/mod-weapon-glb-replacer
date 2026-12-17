//! In-game Scaleform menu (`F7` default hotkey, rebindable in `viper.toml` / Key Bindings)
//! for inspecting equipped weapons & attachments, assigning `.glb` models by hash with 1 click,
//! fine-tuning Scale / Offset / Rotation live, dumping `equipped_weapon_hashes.txt`, and
//! saving/restoring cleanly (`#![no_std]` + `alloc`).

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use viper::menu::{Event, Menu, MenuHandler, Page, Row};
use viper::{Game, Result};

use crate::config::{HashTarget, TransformSpec, WeaponMapping};
use crate::engine::WeaponGlbEngine;

const PAGE_MAIN: u32 = 1;
const PAGE_EQUIPPED: u32 = 2;
const PAGE_MAPPINGS: u32 = 3;
const PAGE_EDITOR: u32 = 4;

/// State of the currently edited hash inside `PAGE_EDITOR`.
#[derive(Clone, Debug)]
struct EditorState {
    target: HashTarget,
    hash_u64: u64,
    role_hint: String,
    bounds_hint: String,
    glb: String,
    transform: TransformSpec,
    enabled: bool,
}

impl EditorState {
    fn to_mapping(&self) -> WeaponMapping {
        WeaponMapping {
            target: self.target.clone(),
            glb: self.glb.clone(),
            transform: self.transform,
            enabled: self.enabled,
            label: self.role_hint.clone(),
        }
    }
}

pub struct WeaponMenu {
    engine: Rc<RefCell<WeaponGlbEngine>>,
    editor: Option<EditorState>,
    equipped_filter: String,
    mappings_filter: String,
    /// Filtered indices matching the current `PAGE_EQUIPPED` list (row index - 1 -> scan index).
    equipped_indices: Vec<usize>,
    /// Filtered indices matching the current `PAGE_MAPPINGS` list (row index -> mapping index).
    mapping_indices: Vec<usize>,
    /// Current options in the `GLB Model` list row (`["(None / Original)", "a.glb", ...]`).
    glb_choices: Vec<String>,
}

impl WeaponMenu {
    pub fn new(engine: Rc<RefCell<WeaponGlbEngine>>) -> Self {
        Self {
            engine,
            editor: None,
            equipped_filter: String::new(),
            mappings_filter: String::new(),
            equipped_indices: Vec::new(),
            mapping_indices: Vec::new(),
            glb_choices: Vec::new(),
        }
    }

    fn build_main_page(&mut self, g: &Game<'_>) -> Page {
        let mut eng = self.engine.borrow_mut();
        if !eng.initialized {
            eng.init_files_and_config();
        }
        eng.refresh_equipped_scan(g);
        let enabled = eng.config.enabled;
        let parts_n = eng.last_scan.len();
        let mappings_n = eng.config.mappings.len();
        let active_n = eng.active_count();
        let glbs_n = eng.glb_files.len();

        let rows = vec![
            Row::toggle("Mod Enabled", enabled)
                .id("mod_enabled")
                .description(format!(
                    "Active swaps: {active_n} | Available .glb files: {glbs_n} (mods\\weapon_models\\)"
                )),
            Row::submenu(format!("Equipped Weapon & Parts ({parts_n})"))
                .id("equipped")
                .detail(if parts_n == 0 {
                    "Hold a gun".to_string()
                } else {
                    format!("{parts_n} found")
                })
                .description(
                    "Inspect held weapon + all attached components (receiver, clip, scope, suppressor, grip, flashlight) with exact hex hashes.",
                ),
            Row::submenu(format!("Configured Mappings ({mappings_n})"))
                .id("mappings")
                .detail(format!("{active_n} live"))
                .description("View, edit, or remove hash -> .glb entries from weapon_models.toml."),
            Row::action("Dump Equipped Weapon Hashes")
                .id("dump")
                .detail("equipped_weapon_hashes.txt")
                .description(
                    "Writes all equipped gun & part hex hashes + exact meter bounds for Blender.",
                ),
            Row::action("Rescan weapon_models/ & Reload Config")
                .id("reload")
                .detail(format!("{glbs_n} .glb"))
                .description("Refreshes mods\\weapon_models\\ and reloads mods\\weapon_models.toml."),
            Row::action("Restore All Originals")
                .id("restore_all")
                .detail(format!("{active_n} active"))
                .description("Cleanly restores all original weapon meshes and textures."),
        ];
        Page::new(PAGE_MAIN, "Weapon GLB Replacer", rows)
    }

    fn build_equipped_rows(&mut self) -> Vec<Row> {
        let eng = self.engine.borrow();
        let filter = self.equipped_filter.to_ascii_lowercase();
        self.equipped_indices.clear();

        let mut rows = vec![Row::action("Refresh Equipped Weapon Scan")
            .id("rescan_parts")
            .detail(format!("{} part(s)", eng.last_scan.len()))
            .description("Re-scans held weapon, CWeapon components, and attached gun parts.")];

        if eng.last_scan.is_empty() {
            rows.push(
                Row::action("(No equipped weapon parts detected)")
                    .id("noop_empty")
                    .description("Equip a firearm and select Refresh Equipped Weapon Scan."),
            );
            return rows;
        }

        for (idx, part) in eng.last_scan.iter().enumerate() {
            let id_label = part.display_id();
            let role = part.role.label();
            let existing = eng
                .config
                .find_any_with_name(part.model_hash, part.asset_name.as_deref());
            let is_live = eng.is_part_active(part.model_hash, part.asset_name.as_deref());

            let search_hay = format!(
                "{id_label} {role} {}",
                existing.map(|m| m.glb.as_str()).unwrap_or("")
            )
            .to_ascii_lowercase();
            if !filter.is_empty() && !search_hay.contains(&filter) {
                continue;
            }
            self.equipped_indices.push(idx);

            let prefix = if is_live { "[LIVE] " } else { "" };
            let detail = match existing {
                Some(m) if !m.glb.is_empty() => {
                    if m.enabled {
                        m.glb.clone()
                    } else {
                        format!("{} (off)", m.glb)
                    }
                }
                _ => format!("{}v {}", part.verts, part.rig_label()),
            };
            let bounds_txt = match part.bounds {
                Some(b) => {
                    let sz = b.size();
                    format!(" | size {:.2}x{:.2}x{:.2}m", sz[0], sz[1], sz[2])
                }
                None => String::new(),
            };
            rows.push(
                Row::submenu(format!("{prefix}{id_label} — {role}"))
                    .detail(detail)
                    .description(format!(
                        "Verts: {} | Meshlets: {} | Rig: {}{bounds_txt}. Select to assign a .glb & tune live.",
                        part.verts,
                        part.meshlets,
                        part.rig_label()
                    )),
            );
        }

        rows
    }

    fn build_mappings_rows(&mut self) -> Vec<Row> {
        let eng = self.engine.borrow();
        let filter = self.mappings_filter.to_ascii_lowercase();
        self.mapping_indices.clear();

        if eng.config.mappings.is_empty() {
            return vec![Row::action("(No mappings configured yet)")
                .id("noop_empty")
                .description(
                    "Open Equipped Weapon & Parts to assign a .glb, or edit mods\\weapon_models.toml.",
                )];
        }

        let mut rows = Vec::new();
        for (idx, m) in eng.config.mappings.iter().enumerate() {
            let label = m.target.display_label();
            let hay = format!("{label} {} {}", m.glb, m.label).to_ascii_lowercase();
            if !filter.is_empty() && !hay.contains(&filter) {
                continue;
            }
            self.mapping_indices.push(idx);
            let status = eng.mapping_status(m);
            let tag = status.short_tag();
            rows.push(
                Row::submenu(format!("[{tag}] {label}"))
                    .detail(m.glb.clone())
                    .description(format!(
                        "{} | Scale [{:.2},{:.2},{:.2}] Offset [{:.2},{:.2},{:.2}]m",
                        status.summary(),
                        m.transform.scale[0],
                        m.transform.scale[1],
                        m.transform.scale[2],
                        m.transform.offset[0],
                        m.transform.offset[1],
                        m.transform.offset[2],
                    )),
            );
        }
        rows
    }

    fn build_editor_page(&mut self) -> Option<Page> {
        let ed = self.editor.as_ref()?.clone();
        let eng = self.engine.borrow();

        let mut choices = vec![String::from("(None / Original)")];
        for f in &eng.glb_files {
            choices.push(f.clone());
        }
        if !ed.glb.is_empty() && !choices.iter().any(|c| c.eq_ignore_ascii_case(&ed.glb)) {
            choices.push(ed.glb.clone());
        }
        let glb_idx = if ed.glb.is_empty() {
            0
        } else {
            choices
                .iter()
                .position(|c| c.eq_ignore_ascii_case(&ed.glb))
                .unwrap_or(0)
        };
        self.glb_choices = choices.clone();

        let t = ed.transform;
        let uniform_scale = ((t.scale[0] + t.scale[1] + t.scale[2]) / 3.0) as f64;
        let title = format!("Part {}", ed.target.hex_string());
        let info_desc = if ed.bounds_hint.is_empty() {
            format!("Target: {} ({})", ed.target.display_label(), ed.role_hint)
        } else {
            format!(
                "Target: {} | {} | {}",
                ed.target.display_label(),
                ed.role_hint,
                ed.bounds_hint
            )
        };

        let rows = vec![
            Row::list("GLB Model", choices, glb_idx)
                .id("glb_pick")
                .wrap(true)
                .description(info_desc),
            Row::toggle("Enabled", ed.enabled)
                .id("part_enabled")
                .description("Toggle this hash replacement live."),
            Row::float("Scale (Uniform)", uniform_scale, 0.05, 20.0, 0.05)
                .id("scale_uniform")
                .description("Uniformly scales X, Y, Z together with instant GPU re-flush."),
            Row::float("Scale X", t.scale[0] as f64, -20.0, 20.0, 0.05).id("scale_x"),
            Row::float("Scale Y", t.scale[1] as f64, -20.0, 20.0, 0.05).id("scale_y"),
            Row::float("Scale Z", t.scale[2] as f64, -20.0, 20.0, 0.05).id("scale_z"),
            Row::float("Offset X (m)", t.offset[0] as f64, -5.0, 5.0, 0.01).id("off_x"),
            Row::float("Offset Y (m)", t.offset[1] as f64, -5.0, 5.0, 0.01).id("off_y"),
            Row::float("Offset Z (m)", t.offset[2] as f64, -5.0, 5.0, 0.01).id("off_z"),
            Row::float("Rotation X (deg)", t.rotation[0] as f64, -180.0, 180.0, 5.0).id("rot_x"),
            Row::float("Rotation Y (deg)", t.rotation[1] as f64, -180.0, 180.0, 5.0).id("rot_y"),
            Row::float("Rotation Z (deg)", t.rotation[2] as f64, -180.0, 180.0, 5.0).id("rot_z"),
            Row::toggle("Flip Winding", t.flip_winding)
                .id("flip_winding")
                .description("Flip triangle winding if the mesh appears inside-out."),
            Row::toggle("Auto-Align to Host Bounds", t.auto_align)
                .id("auto_align")
                .description("Center custom .glb onto the original part's bounding box before Offset."),
            Row::action("Save Mapping to weapon_models.toml")
                .id("save_toml")
                .description("Persists this part's .glb and Scale/Offset/Rotation to mods\\weapon_models.toml."),
            Row::action("Restore This Part")
                .id("restore_part")
                .description("Immediately reverts this weapon/part back to its original GTA VI mesh & textures."),
            Row::action("Remove Mapping")
                .id("delete_mapping")
                .description("Restores original mesh and deletes this entry from weapon_models.toml."),
        ];

        Some(Page::new(PAGE_EDITOR, title, rows))
    }

    fn apply_editor_live(&self, g: &Game<'_>) {
        let Some(ed) = self.editor.as_ref() else {
            return;
        };
        let mut eng = self.engine.borrow_mut();
        if ed.glb.is_empty() || !ed.enabled {
            eng.restore_target(&ed.target.canonical_key(), ed.hash_u64);
            if !ed.glb.is_empty() {
                eng.config.upsert(ed.to_mapping());
            }
        } else {
            eng.upsert_and_apply(g, ed.to_mapping());
        }
    }

    fn open_editor_for_part(&mut self, scan_idx: usize, menu: &mut Menu) {
        let (target, hash_u64, role_hint, bounds_hint, existing) = {
            let eng = self.engine.borrow();
            let Some(part) = eng.last_scan.get(scan_idx) else {
                return;
            };
            let btxt = match part.bounds {
                Some(b) => {
                    let sz = b.size();
                    format!("Bounds {:.3}x{:.3}x{:.3}m", sz[0], sz[1], sz[2])
                }
                None => String::new(),
            };
            let existing = eng
                .config
                .find_any_with_name(part.model_hash, part.asset_name.as_deref())
                .cloned();
            let default_target = part
                .asset_name
                .as_deref()
                .and_then(HashTarget::parse)
                .unwrap_or_else(|| HashTarget::from_live_hash(part.model_hash));
            (
                existing
                    .as_ref()
                    .map(|m| m.target.clone())
                    .unwrap_or(default_target),
                part.model_hash,
                part.role.label().to_string(),
                btxt,
                existing,
            )
        };

        self.editor = Some(EditorState {
            target,
            hash_u64,
            role_hint,
            bounds_hint,
            glb: existing.as_ref().map(|m| m.glb.clone()).unwrap_or_default(),
            transform: existing.as_ref().map(|m| m.transform).unwrap_or_default(),
            enabled: existing.as_ref().map(|m| m.enabled).unwrap_or(true),
        });
        if let Some(page) = self.build_editor_page() {
            menu.push(page);
        }
    }

    fn open_editor_for_mapping(&mut self, map_idx: usize, menu: &mut Menu) {
        let existing = {
            let eng = self.engine.borrow();
            eng.config.mappings.get(map_idx).cloned()
        };
        let Some(m) = existing else {
            return;
        };
        let h = m.target.canonical_u64();
        self.editor = Some(EditorState {
            target: m.target,
            hash_u64: h,
            role_hint: if m.label.is_empty() {
                String::from("Configured Mapping")
            } else {
                m.label
            },
            bounds_hint: String::new(),
            glb: m.glb,
            transform: m.transform,
            enabled: m.enabled,
        });
        if let Some(page) = self.build_editor_page() {
            menu.push(page);
        }
    }
}

impl MenuHandler for WeaponMenu {
    fn open(&mut self, g: &Game<'_>) -> Result<Page> {
        Ok(self.build_main_page(g))
    }

    fn event(&mut self, g: &Game<'_>, menu: &mut Menu, event: Event) -> Result<()> {
        match event {
            Event::Toggled { page, on, .. } => {
                let id = event.row_id(menu);
                if page == PAGE_MAIN && id == Some("mod_enabled") {
                    self.engine.borrow_mut().set_enabled(g, on);
                    let _ = self.engine.borrow().save_config_to_disk();
                    let _ = g.notify(if on {
                        "Weapon GLB Replacer enabled."
                    } else {
                        "Weapon GLB Replacer disabled — originals restored."
                    });
                } else if page == PAGE_EDITOR {
                    if let Some(ed) = self.editor.as_mut() {
                        match id {
                            Some("part_enabled") => ed.enabled = on,
                            Some("flip_winding") => ed.transform.flip_winding = on,
                            Some("auto_align") => ed.transform.auto_align = on,
                            _ => return Ok(()),
                        }
                    }
                    self.apply_editor_live(g);
                }
            }

            Event::Changed {
                page,
                row_id,
                value,
                ..
            } if page == PAGE_EDITOR => {
                let mut changed = false;
                let mut sync_uniform = false;
                if let Some(ed) = self.editor.as_mut() {
                    match row_id {
                        Some("glb_pick") => {
                            if let Some(idx) = value.as_index() {
                                ed.glb = if idx == 0 {
                                    String::new()
                                } else {
                                    self.glb_choices.get(idx).cloned().unwrap_or_default()
                                };
                                changed = true;
                            }
                        }
                        Some("scale_uniform") => {
                            if let Some(v) = value.as_f64() {
                                let s = v as f32;
                                ed.transform.scale = [s, s, s];
                                changed = true;
                                sync_uniform = true;
                            }
                        }
                        Some("scale_x") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.scale[0] = v as f32;
                                changed = true;
                            }
                        }
                        Some("scale_y") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.scale[1] = v as f32;
                                changed = true;
                            }
                        }
                        Some("scale_z") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.scale[2] = v as f32;
                                changed = true;
                            }
                        }
                        Some("off_x") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.offset[0] = v as f32;
                                changed = true;
                            }
                        }
                        Some("off_y") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.offset[1] = v as f32;
                                changed = true;
                            }
                        }
                        Some("off_z") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.offset[2] = v as f32;
                                changed = true;
                            }
                        }
                        Some("rot_x") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.rotation[0] = v as f32;
                                changed = true;
                            }
                        }
                        Some("rot_y") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.rotation[1] = v as f32;
                                changed = true;
                            }
                        }
                        Some("rot_z") => {
                            if let Some(v) = value.as_f64() {
                                ed.transform.rotation[2] = v as f32;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                if sync_uniform {
                    if let Some(page_ref) = self.build_editor_page() {
                        if let Some(cur) = menu.page_mut() {
                            let sel = cur.selected();
                            cur.set_rows(page_ref.rows);
                            cur.select(sel);
                        }
                    }
                }
                if changed {
                    self.apply_editor_live(g);
                }
            }

            Event::Search { page, text } => {
                if page == PAGE_EQUIPPED {
                    self.equipped_filter = text;
                    let rows = self.build_equipped_rows();
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(rows);
                    }
                } else if page == PAGE_MAPPINGS {
                    self.mappings_filter = text;
                    let rows = self.build_mappings_rows();
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(rows);
                    }
                }
            }

            Event::Selected { page, row } => {
                let id = event.row_id(menu);
                match (page, id) {
                    (PAGE_MAIN, Some("equipped")) => {
                        self.engine.borrow_mut().refresh_equipped_scan(g);
                        self.equipped_filter.clear();
                        let rows = self.build_equipped_rows();
                        menu.push(Page::new(PAGE_EQUIPPED, "Equipped Weapon & Parts", rows).with_search());
                    }
                    (PAGE_MAIN, Some("mappings")) => {
                        self.mappings_filter.clear();
                        let rows = self.build_mappings_rows();
                        menu.push(Page::new(PAGE_MAPPINGS, "Configured Mappings", rows).with_search());
                    }
                    (PAGE_MAIN, Some("dump")) => {
                        let (n, ok) = self.engine.borrow_mut().dump_equipped_hashes(g);
                        if ok {
                            let _ = g.notify(&format!(
                                "Dumped {n} weapon part(s) + bounds to equipped_weapon_hashes.txt"
                            ));
                        } else {
                            let _ = g.notify("Failed to write equipped_weapon_hashes.txt");
                        }
                    }
                    (PAGE_MAIN, Some("reload")) => {
                        let (glbs, maps) = self.engine.borrow_mut().reload_and_reapply(g);
                        let _ = g.notify(&format!(
                            "Reloaded weapon_models.toml ({maps} mappings, {glbs} .glb files)"
                        ));
                    }
                    (PAGE_MAIN, Some("restore_all")) => {
                        let n = self.engine.borrow_mut().restore_all();
                        let _ = g.notify(&format!(
                            "Restored {n} replaced weapon/part drawable(s) to original."
                        ));
                    }
                    (PAGE_EQUIPPED, Some("rescan_parts")) => {
                        self.engine.borrow_mut().refresh_equipped_scan(g);
                        let rows = self.build_equipped_rows();
                        if let Some(p) = menu.page_mut() {
                            p.set_rows(rows);
                        }
                    }
                    (PAGE_EQUIPPED, None) if row > 0 => {
                        if let Some(&scan_idx) = self.equipped_indices.get(row - 1) {
                            self.open_editor_for_part(scan_idx, menu);
                        }
                    }
                    (PAGE_MAPPINGS, None) => {
                        if let Some(&map_idx) = self.mapping_indices.get(row) {
                            self.open_editor_for_mapping(map_idx, menu);
                        }
                    }
                    (PAGE_EDITOR, Some("save_toml")) => {
                        if let Some(ed) = self.editor.as_ref() {
                            if ed.glb.is_empty() {
                                let _ = g.notify("Select a .glb model first before saving.");
                            } else {
                                let mut eng = self.engine.borrow_mut();
                                eng.config.upsert(ed.to_mapping());
                                let ok = eng.save_config_to_disk();
                                let _ = g.notify(if ok {
                                    "Saved mapping to mods\\weapon_models.toml"
                                } else {
                                    "Failed to save mods\\weapon_models.toml"
                                });
                            }
                        }
                    }
                    (PAGE_EDITOR, Some("restore_part")) => {
                        if let Some(ed) = self.editor.as_mut() {
                            let k = ed.target.canonical_key();
                            let h = ed.hash_u64;
                            ed.enabled = false;
                            let n = self.engine.borrow_mut().restore_target(&k, h);
                            let _ = g.notify(&format!("Restored part ({n} drawable(s) reverted)."));
                        }
                    }
                    (PAGE_EDITOR, Some("delete_mapping")) => {
                        if let Some(ed) = self.editor.as_mut() {
                            let k = ed.target.canonical_key();
                            let h = ed.hash_u64;
                            ed.glb.clear();
                            ed.enabled = false;
                            let mut eng = self.engine.borrow_mut();
                            eng.restore_target(&k, h);
                            eng.config.mappings.retain(|m| {
                                m.target.canonical_key() != k && !m.target.matches(h)
                            });
                            let _ = eng.save_config_to_disk();
                            let _ = g.notify("Removed mapping & restored original part.");
                        }
                    }
                    _ => {}
                }
            }

            _ => {}
        }
        Ok(())
    }
}
