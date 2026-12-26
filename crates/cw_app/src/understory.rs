//! Harvesting the understory with the `H` key (R8 stage 3), and what was harvested in a world.
//!
//! The drawn shrubs have no voxels (ADR 0009); the biomass belongs to the stands of the simulated
//! plants under them. So a harvest is a request to the plants
//! ([`PlantsHandle::request_harvest`]): the next tick takes the biomass out of the stands, books
//! its exact C, N, P and K as harvested, and the mass goes to the player's inventory here. The
//! drawing follows the result: a bush whose stand has nothing to pick keeps its berries, a shrub
//! is cleared either way. No mass is ever made.
//!
//! What was picked and cleared is kept in `understory_edits.ron` in the world directory; a picked
//! bush fruits again after a season.

use crate::audio::Cue;
use crate::survival::SharedPlayer;
use cw_audio::SfxKind;
use cw_data::MaterialRegistry;
use cw_render_smooth::SmoothRenderer;
use cw_render_smooth::scatter::{ScatterEdits, ScatterHit, ScatterKey};
use cw_sim_plants::{HarvestRequest, HarvestResult, PlantsHandle};
use std::path::{Path, PathBuf};

/// The save next to the world's other files.
pub const SAVE_FILE: &str = "understory_edits.ron";
/// Reach around a bush when picking, m, and the most one picking takes, kg.
const PICK_RADIUS_M: f64 = 1.5;
const PICK_MAX_KG: f64 = 0.25;
/// Reach around a shrub when clearing it, m, and the most one clearing takes, kg.
const CLEAR_RADIUS_M: f64 = 1.0;
const CLEAR_MAX_KG: f64 = 2.0;
/// Game days until a picked bush fruits again without a climate (a season of the 120 day year).
pub const DEFAULT_REGROW_DAYS: f64 = 30.0;
/// Frames between looks for bushes that fruit again.
const REGROW_EVERY_FRAMES: u32 = 120;
/// How long the outcome of a harvest stays on the screen, s.
const STATUS_S: f64 = 3.0;

/// A harvest the plants have not answered yet.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    id: u64,
    key: ScatterKey,
    fruit: bool,
}

/// What a served harvest does to the drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drawn {
    Picked(ScatterKey),
    Cleared(ScatterKey),
    Unchanged,
}

/// The harvests in flight and the save of the understory edits.
#[derive(Default)]
pub struct UnderstoryTool {
    save_path: Option<PathBuf>,
    pending: Vec<Pending>,
    next_id: u64,
    frames: u32,
    status: String,
    status_left_s: f64,
    /// What there is to hear, until the app plays it.
    pub cues: Vec<Cue>,
}

impl UnderstoryTool {
    /// The tool of the world in `dir` (nothing is saved without one); the saved edits are handed
    /// to the renderer. A file that cannot be read is set aside, not overwritten.
    pub fn new(dir: Option<&Path>, smooth: Option<&mut SmoothRenderer>) -> Self {
        let save_path = dir.map(|d| d.join(SAVE_FILE));
        if let (Some(path), Some(smooth)) = (save_path.as_deref(), smooth)
            && path.exists()
        {
            match load(path) {
                Ok(edits) => {
                    tracing::info!(
                        picked = edits.picked_count(),
                        cleared = edits.cleared_count(),
                        "understory edits loaded"
                    );
                    smooth.set_understory_edits(edits);
                }
                Err(e) => {
                    let aside = path.with_extension("ron.bad");
                    tracing::error!(
                        "cannot load {}: {e:#}; moved to {}",
                        path.display(),
                        aside.display()
                    );
                    if let Err(e) = std::fs::rename(path, &aside) {
                        tracing::error!("cannot set {} aside: {e}", path.display());
                    }
                }
            }
        }
        Self {
            save_path,
            ..Self::default()
        }
    }

    /// Whether harvests wait for the next tick.
    pub fn is_waiting(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Harvests the drawn shrub `hit`: berries off a fruiting bush, or the whole shrub. Without
    /// simulated plants there is no biomass: a shrub is only cleared from view.
    pub fn harvest(
        &mut self,
        hit: &ScatterHit,
        plants: Option<&PlantsHandle>,
        smooth: &mut SmoothRenderer,
    ) {
        let Some(plants) = plants else {
            if hit.fruiting {
                self.say("No simulated plants: nothing to pick".into());
            } else if smooth.mark_shrub_cleared(hit.key) {
                self.say("Shrub cleared".into());
                self.cues.push(Cue::hand(SfxKind::HarvestRustle));
                self.save(smooth);
            }
            return;
        };
        if let Some(request) = self.ask(hit) {
            plants.request_harvest(request);
        }
    }

    /// The request for `hit`, or `None` while one for the same item is waiting.
    fn ask(&mut self, hit: &ScatterHit) -> Option<HarvestRequest> {
        if self.pending.iter().any(|p| p.key == hit.key) {
            return None;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.pending.push(Pending {
            id,
            key: hit.key,
            fruit: hit.fruiting,
        });
        let (radius_m, max_kg) = if hit.fruiting {
            (PICK_RADIUS_M, PICK_MAX_KG)
        } else {
            (CLEAR_RADIUS_M, CLEAR_MAX_KG)
        };
        Some(HarvestRequest {
            id,
            x_m: f64::from(hit.pos_m[0]),
            z_m: f64::from(hit.pos_m[2]),
            radius_m,
            max_kg,
            prefer_fruit: hit.fruiting,
        })
    }

    /// Settles the request a result answers: what changes in the drawing.
    fn settle(&mut self, result: &HarvestResult) -> Drawn {
        let Some(at) = self.pending.iter().position(|p| p.id == result.id) else {
            return Drawn::Unchanged;
        };
        let p = self.pending.remove(at);
        match (p.fruit, result.harvest.is_empty()) {
            (true, true) => Drawn::Unchanged,
            (true, false) => Drawn::Picked(p.key),
            (false, _) => Drawn::Cleared(p.key),
        }
    }

    /// Takes the served harvests: their mass goes to the inventory, the drawing follows, and the
    /// edits are saved. `game_day` dates the pickings.
    pub fn collect(
        &mut self,
        plants: &PlantsHandle,
        player: &SharedPlayer,
        registry: &MaterialRegistry,
        mut smooth: Option<&mut SmoothRenderer>,
        game_day: f64,
    ) {
        for result in plants.take_harvests() {
            for part in &result.harvest.parts {
                player.receive(part.material, part.mass_mg);
            }
            let ug = result.harvest.elements_ug();
            tracing::info!(
                mass_mg = result.harvest.mass_mg(),
                c_ug = ug[0],
                n_ug = ug[1],
                p_ug = ug[2],
                k_ug = ug[3],
                "understory harvested"
            );
            let drawn = self.settle(&result);
            if drawn != Drawn::Unchanged {
                self.cues.push(Cue::hand(SfxKind::HarvestRustle));
            }
            self.say(outcome_text(&result, drawn, registry));
            let Some(smooth) = smooth.as_deref_mut() else {
                continue;
            };
            match drawn {
                Drawn::Picked(key) => {
                    smooth.mark_fruit_harvested(key, game_day);
                }
                Drawn::Cleared(key) => {
                    smooth.mark_shrub_cleared(key);
                }
                Drawn::Unchanged => continue,
            }
            self.save(smooth);
        }
    }

    /// Now and then: lets the bushes picked `cooldown_days` ago fruit again.
    pub fn regrow(&mut self, smooth: &mut SmoothRenderer, game_day: f64, cooldown_days: f64) {
        self.frames = (self.frames + 1) % REGROW_EVERY_FRAMES;
        if self.frames != 0 {
            return;
        }
        let bushes = smooth.regrow_understory_fruit(game_day, cooldown_days);
        if bushes > 0 {
            tracing::info!(bushes, "berry bushes fruit again");
            self.save(smooth);
        }
    }

    /// Writes the edits (persistent worlds only).
    pub fn save(&self, smooth: &SmoothRenderer) {
        if let Some(path) = self.save_path.as_deref()
            && let Err(e) = store(path, smooth.understory_edits())
        {
            tracing::error!("cannot save {}: {e:#}", path.display());
        }
    }

    fn say(&mut self, text: String) {
        self.status = text;
        self.status_left_s = STATUS_S;
    }

    /// Shows the outcome of the last harvest under the crosshair for a moment.
    pub fn hud(&mut self, ctx: &egui::Context, dt_s: f64) {
        if self.status_left_s <= 0.0 {
            return;
        }
        self.status_left_s -= dt_s;
        cw_ui::crosshair_toast(ctx, "understory_harvest", &self.status);
    }
}

/// What to tell the player.
fn outcome_text(result: &HarvestResult, drawn: Drawn, registry: &MaterialRegistry) -> String {
    let parts: Vec<String> = result
        .harvest
        .parts
        .iter()
        .map(|p| {
            let name = registry
                .get(p.material)
                .map_or("unknown", |m| m.name.as_str());
            format!("{:.1} g {name}", p.mass_mg as f64 / 1.0e3)
        })
        .collect();
    match (parts.is_empty(), drawn) {
        (false, _) => format!("+ {}", parts.join(", ")),
        (true, Drawn::Cleared(_)) => "Shrub cleared, no biomass to keep".into(),
        (true, _) => "Nothing ripe to pick here".into(),
    }
}

fn load(path: &Path) -> anyhow::Result<ScatterEdits> {
    Ok(ScatterEdits::from_ron(&std::fs::read_to_string(path)?)?)
}

/// Writes the file atomically. No edits and no file yet: nothing to write.
fn store(path: &Path, edits: &ScatterEdits) -> anyhow::Result<()> {
    if edits.is_empty() && !path.exists() {
        return Ok(());
    }
    let tmp = path.with_extension("ron.tmp");
    std::fs::write(&tmp, edits.to_ron()?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::ChunkPos;
    use cw_game::Inventory;
    use cw_sim_plants::{PlantLayer, PlantsConfig, SoilColumn};
    use std::sync::Arc;

    fn hit(item: u64, fruiting: bool) -> ScatterHit {
        ScatterHit {
            key: ScatterKey {
                chunk: ChunkPos::new(0, 0, 0),
                item,
            },
            pos_m: [1.0, 0.0, 1.0],
            distance_m: 1.0,
            fruiting,
        }
    }

    /// The whole path of the mass: stand -> request -> result -> inventory, with the books of
    /// the plants closed and the drawing following the yield.
    #[test]
    fn the_biomass_that_leaves_the_plants_is_what_the_inventory_gets() {
        let mats = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let reg = Arc::new(cw_data::PlantRegistry::load_bundled(&mats).expect("plants"));
        let mut layer = PlantLayer::new(Arc::clone(&reg), PlantsConfig::default());
        layer.add_column(
            (2, 2),
            SoilColumn {
                available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
                organic_ug: [0; 4],
            },
        );
        let bush = reg.id_of("berry_bush").expect("bush");
        let planted = layer.plant_without_voxels((2, 2), bush, 200_000);
        let living = layer.totals().living;

        let mut tool = UnderstoryTool::default();
        let mut inventory = Inventory::new();
        let mut serve = |tool: &mut UnderstoryTool, h: ScatterHit| {
            let r = tool.ask(&h).expect("a new request");
            assert!(tool.ask(&h).is_none(), "one request per item at a time");
            let result = HarvestResult {
                id: r.id,
                harvest: layer.harvest_understory_at(
                    &mats,
                    r.x_m,
                    r.z_m,
                    r.radius_m,
                    r.max_kg,
                    r.prefer_fruit,
                ),
            };
            for p in &result.harvest.parts {
                inventory.add(p.material, p.mass_mg).expect("room");
            }
            let drawn = tool.settle(&result);
            assert!(!tool.is_waiting());
            (result, drawn)
        };
        let (picked, drawn) = serve(&mut tool, hit(1, true));
        assert_eq!(drawn, Drawn::Picked(hit(1, true).key));
        assert!(outcome_text(&picked, drawn, &mats).contains("g berries"));
        let (cleared, drawn) = serve(&mut tool, hit(1, false));
        assert_eq!(drawn, Drawn::Cleared(hit(1, false).key));
        // Nothing is left: another bush keeps its berries, another shrub goes without a yield.
        let (none, drawn) = serve(&mut tool, hit(2, true));
        assert!(none.harvest.is_empty());
        assert_eq!(drawn, Drawn::Unchanged);
        let (_, drawn) = serve(&mut tool, hit(3, false));
        assert_eq!(drawn, Drawn::Cleared(hit(3, false).key));

        assert_eq!(inventory.mass_mg(), planted);
        let berries = mats.id_of("berries").expect("berries");
        assert_eq!(inventory.material_mg(berries), picked.harvest.mass_mg());
        let (a, b) = (picked.harvest.elements_ug(), cleared.harvest.elements_ug());
        for e in 0..4 {
            assert_eq!(u128::from(a[e] + b[e]), living[e]);
            assert_eq!(layer.ledger().harvested[e], living[e]);
        }
        assert!(layer.check().is_empty(), "{:?}", layer.check());
    }

    #[test]
    fn the_edits_file_round_trips_and_a_world_without_edits_gets_none() {
        let dir = std::env::temp_dir().join(format!("cw_understory_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(SAVE_FILE);
        let mut edits = ScatterEdits::default();
        store(&path, &edits).expect("nothing to write");
        assert!(!path.exists());
        edits.harvest(hit(4, true).key, 12.5);
        edits.clear(hit(5, false).key);
        store(&path, &edits).expect("writes");
        assert_eq!(load(&path).expect("reads"), edits);
        // Regrown bushes leave the file too, down to an empty one.
        edits.regrow_fruit(12.5 + DEFAULT_REGROW_DAYS, DEFAULT_REGROW_DAYS);
        store(&path, &edits).expect("writes");
        assert_eq!(load(&path).expect("reads").picked_count(), 0);
        std::fs::write(&path, "broken").expect("write");
        assert!(load(&path).is_err());
        UnderstoryTool::new(Some(&dir), None);
        assert!(path.exists(), "untouched without the smooth renderer");
        std::fs::remove_dir_all(&dir).expect("clean up");
    }
}
