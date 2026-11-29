//! The headless player script: the inputs of a player, tick by tick.
//!
//! Text format, one directive per line, `#` starts a comment:
//! ```text
//! start X Y Z                       feet position in metres (optional)
//! TICK forward=1 yaw=90 sprint=1    from this tick on, until the next line
//! ```
//! Keys: `forward` and `right` (-1 to 1), `yaw` (degrees, 0 looks along +z, positive towards
//! +x), `pitch` (degrees, positive looks up), `sprint`, `jump`, `down`, `dig`, `place`, `drink`
//! (0 or 1). Keys left out are 0; a line replaces the whole input.
//!
//! **Targets (M6 task E).** Two more keys make a script independent of where exactly the body
//! stands, which depends on the terrain and cannot be known when the script is written:
//! - `look=X,Y,Z` aims the view at the world point (metres) from the eye, every tick; it
//!   replaces `yaw` and `pitch`;
//! - `goto=X,Z` walks towards the point (metres) on the ground plane at full speed (`forward` and
//!   `right` follow from the view, so `look` and `goto` combine) and slows down over
//!   the last [`SLOW_RADIUS_M`] and stops within [`ARRIVAL_RADIUS_M`] of it. Without `look`, the view turns towards the point.
//!
//! **Actions (M6 task E)** are one-off commands, carried out once at that tick in the order of
//! the file, without touching the held input:
//! ```text
//! TICK eat NAME        eat a bite of the material NAME from the inventory
//! TICK craft NAME      start the recipe NAME (`recipes.ron`)
//! TICK cancel          cancel the crafting job
//! TICK tool NAME       take the tool of definition NAME (`tools.ron`) from the inventory into the hand
//! TICK tool hand       the bare hand
//! TICK select NAME     select the material NAME for placing
//! TICK build X0 Y0 Z0 X1 Y1 Z1 NAME
//!                      place the material NAME from the inventory into every free air cell of
//!                      the box (metres, a cell is `floor(m * 10)`, upper corner excluded), as
//!                      one voxel mass per cell, exactly like the hands do
//! TICK shot NAME       the app takes a screenshot called NAME (when it runs with `--demo-out`)
//! TICK mark NAME       a named event in the demo's time series and plots
//! TICK end             the demo run ends here
//! ```
//! To light a fire: `tool fire_starter`, then hold `dig=1` aimed at the fuel (the fire starter is
//! the tool with the ignite action). `drink=1` drinks from the water in reach. Names are
//! resolved by the app against the data; an unknown name is logged and skipped. `build` stands
//! in for the dozens of aimed placements that closing a doorway takes (a placement needs a hit
//! surface next to the cell, and an open doorway has none). The headless tool has no inventory
//! and ignores actions.

use crate::player::PlayerInput;
use cw_core::glam::DVec3;
use thiserror::Error;

/// How close `goto` gets to its point, in metres: the walk slows down over the last
/// [`SLOW_RADIUS_M`] so that the body comes to rest on the point.
pub const ARRIVAL_RADIUS_M: f64 = 0.02;
/// Distance from its `goto` point at which the walk starts to slow down, in metres.
pub const SLOW_RADIUS_M: f64 = 0.3;

/// A script that does not parse.
#[derive(Debug, Error)]
#[error("player script line {line}: {message}")]
pub struct ScriptError {
    /// 1-based line number.
    pub line: usize,
    /// What is wrong.
    pub message: String,
}

/// A one-off command of a script, by name (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptAction {
    /// Eat a bite of the named material.
    Eat(String),
    /// Start the named recipe.
    Craft(String),
    /// Cancel the crafting job.
    CancelCraft,
    /// Take the named tool in hand (`None`: the bare hand).
    Tool(Option<String>),
    /// Select the named material for placing.
    Select(String),
    /// Place the named material into the free cells of a box (voxel coordinates, upper corner
    /// excluded).
    Build {
        /// Lower corner.
        lo: [i32; 3],
        /// Upper corner, excluded.
        hi: [i32; 3],
        /// Material name.
        material: String,
    },
    /// A screenshot of the demo, by name.
    Shot(String),
    /// A named event of the demo.
    Mark(String),
    /// End of the demo run.
    End,
}

/// One input line: the keys, and the targets that are resolved against the body each tick.
#[derive(Clone, Debug, Default, PartialEq)]
struct Step {
    input: PlayerInput,
    look_m: Option<DVec3>,
    goto_m: Option<(f64, f64)>,
}

/// The inputs of a player over time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerScript {
    start_m: Option<DVec3>,
    steps: Vec<(u64, Step)>,
    actions: Vec<(u64, ScriptAction)>,
}

fn floats<const N: usize>(text: &str) -> Result<[f64; N], String> {
    let v: Vec<f64> = text
        .split(',')
        .map(|w| w.trim().parse::<f64>().map_err(|e| format!("`{w}`: {e}")))
        .collect::<Result<_, _>>()?;
    <[f64; N]>::try_from(v).map_err(|v| format!("expected {N} numbers, got {}", v.len()))
}

impl PlayerScript {
    /// Parses the text of a script. Ticks must not decrease.
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let mut script = Self::default();
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            let err = |message: String| ScriptError { line, message };
            let body = raw.split('#').next().unwrap_or("").trim();
            if body.is_empty() {
                continue;
            }
            let mut words = body.split_whitespace();
            let first = words.next().unwrap_or("");
            if first == "start" {
                let v: Vec<f64> = words
                    .map(|w| w.parse::<f64>().map_err(|e| err(format!("`{w}`: {e}"))))
                    .collect::<Result<_, _>>()?;
                let [x, y, z] = v[..] else {
                    return Err(err("start needs X Y Z".into()));
                };
                script.start_m = Some(DVec3::new(x, y, z));
                continue;
            }
            let tick: u64 = first
                .parse()
                .map_err(|_| err(format!("expected a tick number or `start`, got `{first}`")))?;
            if script.steps.last().is_some_and(|(t, _)| *t > tick)
                || script.actions.last().is_some_and(|(t, _)| *t > tick)
            {
                return Err(err("ticks must not decrease".into()));
            }
            let rest: Vec<&str> = words.clone().collect();
            if let Some(&verb) = rest.first()
                && !verb.contains('=')
            {
                let action = Self::parse_action(verb, &rest[1..]).map_err(err)?;
                script.actions.push((tick, action));
                continue;
            }
            let mut step = Step::default();
            for word in words {
                let (key, value) = word
                    .split_once('=')
                    .ok_or_else(|| err(format!("expected key=value, got `{word}`")))?;
                match key {
                    "look" => {
                        let [x, y, z] =
                            floats::<3>(value).map_err(|e| err(format!("look: {e}")))?;
                        step.look_m = Some(DVec3::new(x, y, z));
                        continue;
                    }
                    "goto" => {
                        let [x, z] = floats::<2>(value).map_err(|e| err(format!("goto: {e}")))?;
                        step.goto_m = Some((x, z));
                        continue;
                    }
                    _ => {}
                }
                let num: f32 = value.parse().map_err(|e| err(format!("`{word}`: {e}")))?;
                let input = &mut step.input;
                match key {
                    "forward" => input.forward = num.clamp(-1.0, 1.0),
                    "right" => input.right = num.clamp(-1.0, 1.0),
                    "yaw" => input.yaw_rad = num.to_radians(),
                    "pitch" => input.pitch_rad = num.to_radians(),
                    "dig" => input.dig = num != 0.0,
                    "place" => input.place = num != 0.0,
                    "drink" => input.drink = num != 0.0,
                    "sprint" => input.sprint = num != 0.0,
                    "jump" => input.jump = num != 0.0,
                    "down" => input.swim_down = num != 0.0,
                    other => return Err(err(format!("unknown key `{other}`"))),
                }
            }
            script.steps.push((tick, step));
        }
        Ok(script)
    }

    fn parse_action(verb: &str, args: &[&str]) -> Result<ScriptAction, String> {
        let one = |what: &str| match args {
            [name] => Ok((*name).to_owned()),
            _ => Err(format!("`{verb}` needs {what}")),
        };
        Ok(match verb {
            "eat" => ScriptAction::Eat(one("a material name")?),
            "craft" => ScriptAction::Craft(one("a recipe name")?),
            "cancel" if args.is_empty() => ScriptAction::CancelCraft,
            "tool" => match one("a tool name or `hand`")?.as_str() {
                "hand" => ScriptAction::Tool(None),
                name => ScriptAction::Tool(Some(name.to_owned())),
            },
            "select" => ScriptAction::Select(one("a material name")?),
            "shot" => ScriptAction::Shot(one("a name")?),
            "mark" => ScriptAction::Mark(one("a name")?),
            "end" if args.is_empty() => ScriptAction::End,
            "build" => {
                let [a, b, c, d, e, f, name] = args else {
                    return Err("`build` needs X0 Y0 Z0 X1 Y1 Z1 NAME".into());
                };
                let cell = |w: &str| {
                    w.parse::<f64>()
                        .map(|m| (m * 10.0).floor() as i32)
                        .map_err(|e| format!("`{w}`: {e}"))
                };
                ScriptAction::Build {
                    lo: [cell(a)?, cell(b)?, cell(c)?],
                    hi: [cell(d)?, cell(e)?, cell(f)?],
                    material: (*name).to_owned(),
                }
            }
            other => return Err(format!("unknown action `{other}`")),
        })
    }

    /// The start position of the feet, if the script gives one.
    pub fn start_m(&self) -> Option<DVec3> {
        self.start_m
    }

    /// The actions of exactly `tick`, in the order of the file.
    pub fn actions_at(&self, tick: u64) -> impl Iterator<Item = &ScriptAction> {
        let lo = self.actions.partition_point(|(t, _)| *t < tick);
        self.actions[lo..]
            .iter()
            .take_while(move |(t, _)| *t == tick)
            .map(|(_, a)| a)
    }

    fn step_at(&self, tick: u64) -> Option<&Step> {
        let n = self.steps.partition_point(|(t, _)| *t <= tick);
        n.checked_sub(1).map(|i| &self.steps[i].1)
    }

    /// The keys in force at `tick`: the last line at or before it, or no input. The targets
    /// (`look`, `goto`) are not resolved; see [`PlayerScript::input_for`].
    pub fn input_at(&self, tick: u64) -> PlayerInput {
        self.step_at(tick)
            .map_or_else(PlayerInput::default, |s| s.input)
    }

    /// The input at `tick` for a body whose feet are at `feet_m` and eye at `eye_m`: the keys,
    /// with the view turned to the `look` point and the walk directed at the `goto` point.
    pub fn input_for(&self, tick: u64, feet_m: DVec3, eye_m: DVec3) -> PlayerInput {
        let Some(step) = self.step_at(tick) else {
            return PlayerInput::default();
        };
        let mut input = step.input;
        if let Some(target) = step.look_m {
            let d = target - eye_m;
            input.yaw_rad = d.x.atan2(d.z) as f32;
            input.pitch_rad = d.y.atan2(d.x.hypot(d.z)) as f32;
        }
        if let Some((x, z)) = step.goto_m {
            let (dx, dz) = (x - feet_m.x, z - feet_m.z);
            let dist = dx.hypot(dz);
            if dist > ARRIVAL_RADIUS_M {
                if step.look_m.is_none() {
                    input.yaw_rad = dx.atan2(dz) as f32;
                }
                // The view's forward is (sin yaw, cos yaw), its right (-cos yaw, sin yaw), as in
                // `PlayerInput::to_character`.
                let (s, c) = f64::from(input.yaw_rad).sin_cos();
                let (ux, uz) = (dx / dist, dz / dist);
                let speed = (dist / SLOW_RADIUS_M).min(1.0);
                input.forward = (speed * (ux * s + uz * c)) as f32;
                input.right = (speed * (-ux * c + uz * s)) as f32;
            } else {
                input.forward = 0.0;
                input.right = 0.0;
            }
        }
        input
    }
}
