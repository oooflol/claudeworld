//! View frustum planes (Gribb-Hartmann) and box culling.

use cw_core::glam::{Mat4, Vec3, Vec4};

/// Six inward-facing clip planes `(n, d)` with `n . p + d >= 0` inside.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts the planes of a view-projection matrix with clip depth in `[0, w]` (wgpu), for
    /// perspective or orthographic, standard or reverse-Z (an infinite far plane yields a plane
    /// that accepts everything). Points are in the space the matrix expects.
    pub fn from_view_proj(m: Mat4) -> Self {
        let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
        Self {
            planes: [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2],
        }
    }

    /// Whether the box `[min, max]` touches the frustum (conservative: never culls a visible box).
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        let centre = (min + max) * 0.5;
        let half = (max - min) * 0.5;
        self.planes.iter().all(|p| {
            let n = Vec3::new(p.x, p.y, p.z);
            // The corner furthest along the plane normal.
            n.dot(centre) + n.abs().dot(half) + p.w >= 0.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The camera sits at the origin looking down -z, so the view matrix is the identity.

    /// Right-handed perspective with clip depth in `[0, w]` (near maps to 0).
    fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y * 0.5).tan();
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, far / (near - far), -1.0),
            Vec4::new(0.0, 0.0, near * far / (near - far), 0.0),
        )
    }

    /// The renderer's projection: reverse-Z (near maps to 1) with an infinite far plane.
    fn perspective_infinite_reverse(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
        let f = 1.0 / (fov_y * 0.5).tan();
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        )
    }

    /// Centred orthographic box `half` wide and high, depth `near..far` along -z.
    fn orthographic(half: f32, near: f32, far: f32) -> Mat4 {
        Mat4::from_cols(
            Vec4::new(1.0 / half, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / half, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0 / (near - far), 0.0),
            Vec4::new(0.0, 0.0, near / (near - far), 1.0),
        )
    }

    fn boxed(c: Vec3) -> (Vec3, Vec3) {
        (c - Vec3::splat(1.0), c + Vec3::splat(1.0))
    }

    fn check(f: &Frustum) {
        // Looking down -z from the origin; far plane at 100 m where the projection has one.
        let visible = |c: Vec3| {
            let (lo, hi) = boxed(c);
            f.intersects_aabb(lo, hi)
        };
        assert!(visible(Vec3::new(0.0, 0.0, -10.0)), "in front");
        assert!(visible(Vec3::new(0.0, 0.0, -50.0)), "far in front");
        assert!(!visible(Vec3::new(0.0, 0.0, 10.0)), "behind the camera");
        assert!(!visible(Vec3::new(-200.0, 0.0, -10.0)), "off left");
        assert!(!visible(Vec3::new(200.0, 0.0, -10.0)), "off right");
        assert!(!visible(Vec3::new(0.0, 200.0, -10.0)), "above");
        assert!(!visible(Vec3::new(0.0, -200.0, -10.0)), "below");
    }

    #[test]
    fn perspective_frustum_culls_boxes_outside() {
        let m = perspective(60f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let f = Frustum::from_view_proj(m);
        check(&f);
        let beyond = Vec3::new(0.0, 0.0, -500.0);
        assert!(
            !f.intersects_aabb(beyond - Vec3::ONE, beyond + Vec3::ONE),
            "beyond far"
        );
        // A box straddling the near plane or a side plane still counts as visible.
        assert!(f.intersects_aabb(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)));
        assert!(f.intersects_aabb(Vec3::new(5.0, -1.0, -12.0), Vec3::new(30.0, 1.0, -8.0)));
    }

    #[test]
    fn reverse_z_infinite_frustum_never_culls_by_distance() {
        let m = perspective_infinite_reverse(60f32.to_radians(), 16.0 / 9.0, 0.1);
        let f = Frustum::from_view_proj(m);
        check(&f);
        let far = Vec3::new(0.0, 0.0, -50_000.0);
        assert!(f.intersects_aabb(far - Vec3::ONE, far + Vec3::ONE));
    }

    #[test]
    fn orthographic_frustum_is_a_box() {
        let m = orthographic(10.0, 0.0, 100.0);
        let f = Frustum::from_view_proj(m);
        let at = |c: Vec3| f.intersects_aabb(c - Vec3::ONE, c + Vec3::ONE);
        assert!(at(Vec3::new(0.0, 0.0, -50.0)));
        assert!(!at(Vec3::new(30.0, 0.0, -50.0)));
        assert!(!at(Vec3::new(0.0, 0.0, -300.0)));
        assert!(!at(Vec3::new(0.0, 0.0, 20.0)));
    }
}
