//! Cache logic of the shadow cascades: when a cascade's depth map can be reused.
//!
//! Cascade 0 is cheap and drawn every frame. Cascades 1 and 2 keep their depth maps while the sun,
//! the part of the world they cover and what they draw stay put; the cached map is then sampled
//! with its own matrix (shifted to the live camera, see [`relative_to`]) so shadows never slide.
//! At most one of the two is re-rendered per frame, so a fast flight spreads the cost out.
//! Cascade 1 caches only its static casters; moving boxes are drawn over a copy each frame
//! (see [`plan_overlay`]), so an animal walking by never invalidates the terrain shadow map.

use cw_core::glam::{DVec3, Mat4, Vec3};

/// Sun directions closer than this (as a vector difference) count as unchanged.
pub(crate) const SUN_EPSILON: f32 = 1.0e-4;

/// How far the sun may move (as a vector difference) before a cached cascade is due again: the
/// day's sun covers it in about half a second, in which the shadow of a point 20 m up moves
/// 2.4 cm. Without it a sun in motion would redraw a cached cascade on nearly every frame.
pub(crate) const SUN_DRIFT: f32 = 1.2e-3;

/// A sun that moved further than this since the render has jumped (a preset, a slider, a time
/// lapse): the map is redrawn at once.
pub(crate) const SUN_JUMP: f32 = 1.0e-2;

/// Distance the centre of a cascade's slice may drift before its depth map is re-rendered, in
/// metres, per cascade (cascade 0 is never cached). The slice centre moves when the camera
/// moves horizontally or turns.
pub(crate) const CENTRE_DRIFT_M: [f32; 3] = [0.0, 2.0, 8.0];

/// Fewest frames between two drift-driven re-renders of the last cascade. The far slice moves
/// slowly across the screen and its texels are coarse, so refreshing it every fourth frame at
/// most is invisible and trims the average shadow cost.
pub(crate) const LAST_CASCADE_COOLDOWN_FRAMES: u32 = 4;

/// Fewest frames between two re-renders of cascade `i` that were only caused by re-meshed regions
/// (streaming chunks, edits) or a rebuilt far clipmap inside it. A new chunk's shadow arriving a
/// few frames late is invisible; redrawing the whole map for every chunk is not affordable.
pub(crate) const REGION_REFRESH_COOLDOWN_FRAMES: [u32; 3] = [0, 40, 60];

/// The same for in-place terrain edits (an existing chunk re-meshed with slightly different
/// triangles: erosion and settling in a riverbed, small digs far from the player). They move
/// the surface by centimetres, so the coarse cascades can show them late; a streaming chunk
/// ([`ShadowChange::Structural`]) cannot wait that long.
pub(crate) const EDIT_REFRESH_COOLDOWN_FRAMES: [u32; 3] = [0, 120, 600];

/// How a re-meshed region changed what the shadow cascades draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ShadowChange {
    /// An existing chunk's terrain triangles changed in place.
    Edit,
    /// A chunk with terrain appeared or vanished (streaming, large blasts), or the far
    /// clipmap was rebuilt.
    Structural,
}

/// What a cached cascade depth map was rendered for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedCascade {
    /// View-projection matrix of the render; it maps positions relative to `cam`.
    pub view_proj: Mat4,
    /// Camera position (world metres) the matrix is relative to.
    pub cam: DVec3,
    /// World position of the centre of the slice the map covers.
    pub centre: DVec3,
    /// Sun direction of the render.
    pub sun: Vec3,
    /// World size of one texel of the map in metres.
    pub texel_m: f32,
    /// Depth range of the matrix in metres.
    pub depth_range_m: f32,
    /// Stamp of the scene content (trees, boxes) drawn into the map.
    pub content: u64,
}

/// How overdue the re-render of cascade `index` is: `0.0` fresh, `>= 1.0` stale (larger is more
/// overdue), `f32::INFINITY` when it must be re-rendered (never rendered, sun jumped,
/// content changed).
pub(crate) fn staleness(
    cache: Option<&CachedCascade>,
    index: usize,
    live_centre: DVec3,
    live_sun: Vec3,
    content: u64,
) -> f32 {
    let Some(c) = cache else {
        return f32::INFINITY;
    };
    let sun = (c.sun - live_sun).length();
    if c.content != content || sun > SUN_JUMP {
        return f32::INFINITY;
    }
    let sun = if sun > SUN_EPSILON {
        sun / SUN_DRIFT
    } else {
        0.0
    };
    let drift = (live_centre - c.centre).length() as f32;
    sun.max(drift / CENTRE_DRIFT_M[index].max(1.0e-3))
}

/// Which of the cascades 1 and 2 to re-render this frame given their staleness: at most one,
/// the most overdue (cascade 1 on a tie). Entries below `1.0` are never chosen.
pub(crate) fn pick_staggered(stale: [f32; 2]) -> [bool; 2] {
    let first = stale[0] >= 1.0 && stale[0] >= stale[1];
    let second = stale[1] >= 1.0 && !first;
    [first, second]
}

/// Applies the cooldown of the last cascade (index 1 of `stale`, cascade 2): a merely drifted map
/// (finite staleness) waits until `frames_since_render` reaches
/// [`LAST_CASCADE_COOLDOWN_FRAMES`]. Infinite staleness (first render, teleport, sun change,
/// changed content) still snaps immediately.
pub(crate) fn amortize_last(stale: [f32; 2], frames_since_render: u32) -> [f32; 2] {
    let mut out = stale;
    if out[1].is_finite() && frames_since_render < LAST_CASCADE_COOLDOWN_FRAMES {
        out[1] = out[1].min(0.999);
    }
    out
}

/// What to do with cascade 1's live depth layer this frame, given its static-only cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OverlayPlan {
    /// Copy the static-only depth map over the live layer first.
    pub copy: bool,
    /// Draw the dynamic casters on top of the live layer afterwards.
    pub overlay: bool,
    /// Signature of the dynamic casters the live layer holds once the plan ran (`None`: none).
    pub applied: Option<u64>,
}

/// Plans the dynamic overlay of cascade 1. `static_redrawn`: the static map was just re-rendered
/// (so the live layer is stale); `casters`/`signature`: dynamic casters overlapping the cascade
/// and their state hash; `applied`: what the live layer holds right now.
pub(crate) fn plan_overlay(
    static_redrawn: bool,
    casters: usize,
    signature: u64,
    applied: Option<u64>,
) -> OverlayPlan {
    if casters == 0 {
        return OverlayPlan {
            copy: static_redrawn || applied.is_some(),
            overlay: false,
            applied: None,
        };
    }
    if !static_redrawn && applied == Some(signature) {
        return OverlayPlan {
            copy: false,
            overlay: false,
            applied,
        };
    }
    OverlayPlan {
        copy: true,
        overlay: true,
        applied: Some(signature),
    }
}

/// Whether a cascade that was forced by changed regions may be re-rendered now, `age` frames after
/// its last render.
pub(crate) fn forced_refresh_due(index: usize, age: u32, change: ShadowChange) -> bool {
    let cooldown = match change {
        ShadowChange::Edit => EDIT_REFRESH_COOLDOWN_FRAMES[index],
        ShadowChange::Structural => REGION_REFRESH_COOLDOWN_FRAMES[index],
    };
    age >= cooldown
}

/// The cached matrix expressed for positions relative to the live camera `cam` (the matrix was
/// made for positions relative to `cached_cam`).
pub(crate) fn relative_to(view_proj: Mat4, cached_cam: DVec3, cam: DVec3) -> Mat4 {
    view_proj * Mat4::from_translation((cam - cached_cam).as_vec3())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cached() -> CachedCascade {
        CachedCascade {
            view_proj: Mat4::from_scale(Vec3::splat(0.01)),
            cam: DVec3::new(100.0, 50.0, 100.0),
            centre: DVec3::new(160.0, 50.0, 100.0),
            sun: Vec3::new(0.0, 1.0, 0.0),
            texel_m: 0.1,
            depth_range_m: 500.0,
            content: 7,
        }
    }

    #[test]
    fn the_dynamic_overlay_is_only_redone_when_needed() {
        // Nothing moving and a clean layer: nothing to do.
        let p = plan_overlay(false, 0, 0, None);
        assert_eq!((p.copy, p.overlay, p.applied), (false, false, None));
        // A fresh static map with no casters is just copied.
        assert!(plan_overlay(true, 0, 0, None).copy);
        // A caster appears: copy and overlay.
        let p = plan_overlay(false, 2, 9, None);
        assert_eq!((p.copy, p.overlay, p.applied), (true, true, Some(9)));
        // The same casters standing still: the layer is already right.
        let p = plan_overlay(false, 2, 9, Some(9));
        assert_eq!((p.copy, p.overlay, p.applied), (false, false, Some(9)));
        // They moved, or the static map was redrawn underneath them.
        assert!(plan_overlay(false, 2, 10, Some(9)).overlay);
        assert!(plan_overlay(true, 2, 9, Some(9)).overlay);
        // The last caster left: the layer is restored from the static map.
        let p = plan_overlay(false, 0, 0, Some(9));
        assert_eq!((p.copy, p.overlay, p.applied), (true, false, None));
    }

    #[test]
    fn region_driven_refreshes_wait_out_their_cooldown() {
        use ShadowChange::{Edit, Structural};
        assert!(forced_refresh_due(0, 0, Structural));
        assert!(!forced_refresh_due(
            1,
            REGION_REFRESH_COOLDOWN_FRAMES[1] - 1,
            Structural
        ));
        assert!(forced_refresh_due(
            1,
            REGION_REFRESH_COOLDOWN_FRAMES[1],
            Structural
        ));
        // In-place edits wait much longer than streaming chunks, most of all in the last cascade.
        assert!(!forced_refresh_due(
            2,
            REGION_REFRESH_COOLDOWN_FRAMES[2],
            Edit
        ));
        assert!(forced_refresh_due(2, EDIT_REFRESH_COOLDOWN_FRAMES[2], Edit));
        assert!(EDIT_REFRESH_COOLDOWN_FRAMES[1] > REGION_REFRESH_COOLDOWN_FRAMES[1]);
    }

    #[test]
    fn a_steady_cascade_is_reused() {
        let c = cached();
        let s = staleness(Some(&c), 1, c.centre, c.sun, 7);
        assert_eq!(s, 0.0);
        assert_eq!(pick_staggered([s, s]), [false, false]);
        // A small drift stays below the threshold.
        let s = staleness(Some(&c), 1, c.centre + DVec3::new(1.0, 0.0, 0.0), c.sun, 7);
        assert!(s > 0.0 && s < 1.0);
    }

    #[test]
    fn it_is_invalidated_by_sun_motion_drift_content_and_first_use() {
        let c = cached();
        assert!(staleness(None, 1, c.centre, c.sun, 7).is_infinite());
        let sun = Vec3::new(0.0, 1.0, 0.02).normalize();
        assert!(staleness(Some(&c), 1, c.centre, sun, 7).is_infinite());
        // Below the sun epsilon nothing happens.
        let sun = Vec3::new(0.0, 1.0, 0.00001).normalize();
        assert_eq!(staleness(Some(&c), 1, c.centre, sun, 7), 0.0);
        assert!(staleness(Some(&c), 1, c.centre, c.sun, 8).is_infinite());
        let moved = c.centre + DVec3::new(2.5, 0.0, 0.0);
        assert!(staleness(Some(&c), 1, moved, c.sun, 7) >= 1.0);
        // Cascade 2 tolerates 8 m.
        assert!(staleness(Some(&c), 2, moved, c.sun, 7) < 1.0);
        assert!(staleness(Some(&c), 2, c.centre + DVec3::new(9.0, 0.0, 0.0), c.sun, 7) >= 1.0);
    }

    #[test]
    fn the_sun_of_the_day_redraws_a_cascade_about_twice_a_second() {
        // A day of 40 minutes at 60 frames per second, ten seconds long.
        let step = std::f32::consts::TAU / 2400.0 / 60.0;
        let mut c = cached();
        let mut renders = 0;
        for frame in 1..=600 {
            let a = step * frame as f32;
            let sun = Vec3::new(0.0, a.cos(), a.sin());
            if staleness(Some(&c), 1, c.centre, sun, 7) >= 1.0 {
                c.sun = sun;
                renders += 1;
            }
            assert!((c.sun - sun).length() < SUN_DRIFT);
        }
        assert!((15..=25).contains(&renders), "{renders}");
    }

    #[test]
    fn at_most_one_cascade_is_rendered_per_frame() {
        assert_eq!(
            pick_staggered([f32::INFINITY, f32::INFINITY]),
            [true, false]
        );
        assert_eq!(pick_staggered([1.5, 3.0]), [false, true]);
        assert_eq!(pick_staggered([3.0, 1.5]), [true, false]);
        assert_eq!(pick_staggered([0.5, 1.2]), [false, true]);
        assert_eq!(pick_staggered([0.5, 0.9]), [false, false]);
    }

    #[test]
    fn cascade_two_refreshes_at_most_every_fourth_frame_while_moving() {
        // Drifted far past the threshold: held back until the cooldown ran out.
        let drifting = [0.5, 3.0];
        for age in 0..LAST_CASCADE_COOLDOWN_FRAMES {
            assert_eq!(pick_staggered(amortize_last(drifting, age)), [false, false]);
        }
        assert_eq!(
            pick_staggered(amortize_last(drifting, LAST_CASCADE_COOLDOWN_FRAMES)),
            [false, true]
        );
        // Simulated flight: the number of refreshes over 40 frames is at most 10.
        let (mut age, mut renders) = (LAST_CASCADE_COOLDOWN_FRAMES, 0);
        for _ in 0..40 {
            if pick_staggered(amortize_last(drifting, age))[1] {
                renders += 1;
                age = 0;
            }
            age += 1;
        }
        assert!(renders <= 10, "{renders}");
        // Snaps immediately on first render, teleport or sun change (infinite staleness).
        let snap = [0.0, f32::INFINITY];
        assert_eq!(pick_staggered(amortize_last(snap, 0)), [false, true]);
        // A steady cascade is unaffected.
        assert_eq!(amortize_last([0.0, 0.2], 0), [0.0, 0.2]);
    }

    #[test]
    fn the_cached_matrix_follows_the_live_camera() {
        let c = cached();
        let cam = c.cam + DVec3::new(3.0, 0.0, -2.0);
        let m = relative_to(c.view_proj, c.cam, cam);
        // A world point seen from the live camera lands where the cached render put it.
        let world = DVec3::new(130.0, 55.0, 90.0);
        let live = (world - cam).as_vec3();
        let cached_rel = (world - c.cam).as_vec3();
        let a = m.project_point3(live);
        let b = c.view_proj.project_point3(cached_rel);
        assert!((a - b).length() < 1.0e-5, "{a} {b}");
    }
}
