//! Tests for the surface detail group.

use cw_data::{DetailPattern, MaterialRegistry, SurfaceDetail, ValidationKind};

#[test]
fn bundled_rocks_and_soils_have_detail() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    let detail = |n: &str| reg.get(reg.id_of(n).expect(n)).expect(n).detail.clone();
    assert_eq!(detail("granite").pattern, DetailPattern::Grain);
    assert_eq!(detail("sand").pattern, DetailPattern::Speckle);
    assert_eq!(detail("oak_wood").pattern, DetailPattern::Streak);
    assert_eq!(detail("water").pattern, DetailPattern::None);
}

#[test]
fn detail_ranges_are_validated() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    let mut m = reg
        .get(reg.id_of("granite").expect("granite"))
        .expect("m")
        .clone();
    assert!(m.validate().is_ok());
    m.detail = SurfaceDetail {
        contrast: 0.6,
        ..m.detail
    };
    assert!(matches!(m.validate(), Err(ValidationKind::BadDetail(_))));
    m.detail = SurfaceDetail {
        contrast: 0.1,
        roughness: 0.0,
        ..m.detail
    };
    assert!(matches!(m.validate(), Err(ValidationKind::BadDetail(_))));
}
