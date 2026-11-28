# cw_game

Game rules above the simulations (PLAN section 6, `docs/milestones/M6.md`, ADR 0006). Plain structs, no ECS (M7 brings one if creatures need it). Everything is headless and tested without a window.

**Layering.** Sits under `cw_app` and above `cw_physics`. Depends on `cw_core`, `cw_data`, `cw_physics`, `cw_voxel`, `serde`, `ron`, `thiserror`. It must never depend on a `cw_sim_*` crate: what the player needs from a simulation arrives through a narrow port (today the water port of `cw_physics::character`; the atmosphere and hydro ports of task C go in `cw_sim`). `cw_app` wires the two together.

**Public API (M6 task A)**
- `Player`: the body and the mode. `new(&PlayerData, feet_m, Mode)`, `from_save`, `to_save(yaw_deg, pitch_deg)`, `tick(&PlayerInput, world, classes, water, dt_s)` (a 20 Hz tick; nothing happens in fly mode), `mode()`, `body()` (`CharacterState`), `report()` (`StepReport` of the last tick), `eye_m()`, `eye_interpolated_m(alpha)` (the camera between two ticks), `toggle_mode(camera_eye_m)`, `follow_camera(eye_m)` (fly mode: the body stays under the camera), `take_events()`, `pose_hash()`.
- `Mode`: `Survival` (a body with the character controller) or `Fly` (the free camera and the debug brush; needs and damage are suspended).
- `PlayerInput`: forward / right (-1..1), the yaw of the view, sprint, jump (or swim up), swim down. Sampled once per frame by the app and applied at the next tick.
- `PlayerEvent::Landed { impact_speed_m_s, injurious }`: for the health model of task C; `injurious` is above `injury.fall_injury_speed_m_s` of `player.ron`.
- `PlayerSave` (`player.ron` in the save directory): `read(dir) -> Option` (no file: an old world, the caller starts a new player at the spawn point), `write(dir)` (atomic), `parse`. Versioned (`PLAYER_FILE_VERSION` 1): a newer file is an error, later tasks add inventory, needs and health as version 2 with a migration of 1.
- `PlayerScript`: the headless input script (`cw_headless --player-script`). One line per change of input: `TICK forward=1 right=0 yaw=90 sprint=1 jump=0 down=0`, `start X Y Z`.

**Tests:** determinism (the same script gives the same pose hash, different inputs a different one), script parsing, key directions, landing events and the injury threshold, fly mode and mode toggling, the eye between ticks, the freeze while chunks are missing, the player file (round trip, old world, newer version, broken and non-finite values).
