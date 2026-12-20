//! Cache logic of the shadow cascades: when a cascade's depth map can be reused.
//!
//! Cascade 0 is cheap and drawn every frame. Cascades 1 and 2 keep their depth maps while the sun,
//! the part of the world they cover and what they draw stay put; the cached map is then sampled
//! with its own matrix (shifted to the live camera, see [`relative_to`]) so shadows never slide.
//! At most one of the two is re-rendered per frame, so a fast flight spreads the cost out.

use cw_core::glam::{DVec3, Mat4, Vec3};

/// Sun directions closer than this (as a vector difference) count as unchanged.
pub(crate) const SUN_EPSILON: f32 = 1.0e-4;

/// Distance the centre of a cascade's slice may drift before its depth map is re-rendered, in
/// metres, per cascade (cascade 0 is never cached). The slice centre moves when the camera
/// moves horizontally or turns.
pub(crate) const CENTRE_DRIFT_M: [f32; 3] = [0.0, 2.0, 8.0];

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
/// overdue), `f32::INFINITY` when it must be re-rendered (never rendered, sun moved, content
/// changed).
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
    if c.content != content || (c.sun - live_sun).length() > SUN_EPSILON {
        return f32::INFINITY;
    }
    let drift = (live_centre - c.centre).length() as f32;
    drift / CENTRE_DRIFT_M[index].max(1.0e-3)
}

/// Which of the cascades 1 and 2 to re-render this frame given their staleness: at most one,
/// the most overdue (cascade 1 on a tie). Entries below `1.0` are never chosen.
pub(crate) fn pick_staggered(stale: [f32; 2]) -> [bool; 2] {
    let first = stale[0] >= 1.0 && stale[0] >= stale[1];
    let second = stale[1] >= 1.0 && !first;
    [first, second]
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
        let sun = Vec3::new(0.0, 1.0, 0.001).normalize();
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
