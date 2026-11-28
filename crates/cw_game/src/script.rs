//! The headless player script: the inputs of a player, tick by tick.
//!
//! Text format, one directive per line, `#` starts a comment:
//! ```text
//! start X Y Z                       feet position in metres (optional)
//! TICK forward=1 yaw=90 sprint=1    from this tick on, until the next line
//! ```
//! Keys: `forward` and `right` (-1 to 1), `yaw` (degrees, 0 looks along +z, positive towards
//! +x), `pitch` (degrees, positive looks up), `sprint`, `jump`, `down`, `dig`, `place`, `drink` (0 or 1). Keys left out are 0; a line replaces the whole input.

use crate::player::PlayerInput;
use cw_core::glam::DVec3;
use thiserror::Error;

/// A script that does not parse.
#[derive(Debug, Error)]
#[error("player script line {line}: {message}")]
pub struct ScriptError {
    /// 1-based line number.
    pub line: usize,
    /// What is wrong.
    pub message: String,
}

/// The inputs of a player over time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerScript {
    start_m: Option<DVec3>,
    steps: Vec<(u64, PlayerInput)>,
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
            if script.steps.last().is_some_and(|(t, _)| *t > tick) {
                return Err(err("ticks must not decrease".into()));
            }
            let mut input = PlayerInput::default();
            for word in words {
                let (key, value) = word
                    .split_once('=')
                    .ok_or_else(|| err(format!("expected key=value, got `{word}`")))?;
                let num: f32 = value.parse().map_err(|e| err(format!("`{word}`: {e}")))?;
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
            script.steps.push((tick, input));
        }
        Ok(script)
    }

    /// The start position of the feet, if the script gives one.
    pub fn start_m(&self) -> Option<DVec3> {
        self.start_m
    }

    /// The input in force at `tick`: the last line at or before it, or no input.
    pub fn input_at(&self, tick: u64) -> PlayerInput {
        let n = self.steps.partition_point(|(t, _)| *t <= tick);
        n.checked_sub(1)
            .map_or_else(PlayerInput::default, |i| self.steps[i].1)
    }
}
