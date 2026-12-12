//! Checks (without a GPU) that every shader parses and validates, and that the uniform structs
//! the shaders declare have exactly the size and member offsets of their Rust mirrors.

use cw_render::shaders;
use cw_render::smoke::SmokeUniform;
use cw_render::uniforms::{DynamicBoxGpu, FrameUniform, MaterialGpu};
use cw_render::water::WaterUniform;
use naga::{Module, TypeInner};
use std::mem::{offset_of, size_of};

fn parse(name: &str, source: &str) -> Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name} failed validation: {}", e.emit_to_string(source)));
    module
}

/// Returns `(span, [(member name, offset)])` of the struct called `name`.
fn struct_layout(module: &Module, name: &str) -> (u32, Vec<(String, u32)>) {
    for (_, ty) in module.types.iter() {
        if ty.name.as_deref() == Some(name)
            && let TypeInner::Struct { members, span } = &ty.inner
        {
            let members = members
                .iter()
                .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                .collect();
            return (*span, members);
        }
    }
    panic!("struct {name} not found in shader");
}

#[test]
fn shaders_validate() {
    parse("primary", &shaders::primary());
    parse("lighting", &shaders::lighting());
    parse("taa", &shaders::taa());
    parse("shadow", &shaders::shadow());
    parse("far", &shaders::far());
    parse("dynamic", &shaders::dynamic());
    parse("water blocks", &shaders::water_blocks());
    parse("water library", &shaders::water_library());
    parse("smoke grid", &shaders::smoke_grid());
    parse("smoke", &shaders::smoke());
    parse("smoke composite", &shaders::smoke_composite());
}

#[test]
fn smoke_params_match_shader() {
    let module = parse("smoke grid", &shaders::smoke_grid());
    let (span, members) = struct_layout(&module, "SmokeParams");
    assert_eq!(span as usize, size_of::<SmokeUniform>());
    let expected = [
        ("dims", offset_of!(SmokeUniform, dims)),
        ("blocks", offset_of!(SmokeUniform, blocks)),
        ("oslot", offset_of!(SmokeUniform, oslot)),
        ("sweep", offset_of!(SmokeUniform, sweep)),
        ("offset", offset_of!(SmokeUniform, offset)),
        ("optics", offset_of!(SmokeUniform, optics)),
        ("ov", offset_of!(SmokeUniform, ov)),
        ("coef", offset_of!(SmokeUniform, coef)),
        ("gas", offset_of!(SmokeUniform, gas)),
        ("cv", offset_of!(SmokeUniform, cv)),
    ];
    assert_eq!(members.len(), expected.len());
    for ((name, offset), (want_name, want_offset)) in members.iter().zip(expected) {
        assert_eq!(name, want_name);
        assert_eq!(*offset as usize, want_offset, "offset of {name}");
    }
}

#[test]
fn water_params_match_shader() {
    let module = parse("water library", &shaders::water_library());
    let (span, members) = struct_layout(&module, "WaterParams");
    assert_eq!(span as usize, size_of::<WaterUniform>());
    let expected = [
        ("info", offset_of!(WaterUniform, info)),
        ("geom", offset_of!(WaterUniform, geom)),
        ("origin", offset_of!(WaterUniform, origin)),
        ("cam", offset_of!(WaterUniform, cam)),
    ];
    assert_eq!(members.len(), expected.len());
    for ((name, offset), (want_name, want_offset)) in members.iter().zip(expected) {
        assert_eq!(name, want_name);
        assert_eq!(*offset as usize, want_offset, "offset of {name}");
    }
}

#[test]
fn dynamic_box_struct_matches_shader() {
    let module = parse("dynamic", &shaders::dynamic());
    let (span, members) = struct_layout(&module, "DynBox");
    assert_eq!(span as usize, size_of::<DynamicBoxGpu>());
    let expected = [
        ("center_mat", offset_of!(DynamicBoxGpu, center_mat)),
        ("half_id", offset_of!(DynamicBoxGpu, half_id)),
        ("rot", offset_of!(DynamicBoxGpu, rot)),
        ("motion", offset_of!(DynamicBoxGpu, motion)),
        ("spin", offset_of!(DynamicBoxGpu, spin)),
    ];
    assert_eq!(members.len(), expected.len());
    for ((name, offset), (want_name, want_offset)) in members.iter().zip(expected) {
        assert_eq!(name, want_name);
        assert_eq!(*offset as usize, want_offset, "offset of {name}");
    }
}

#[test]
fn frame_uniform_matches_shader() {
    let module = parse("primary", &shaders::primary());
    let (span, members) = struct_layout(&module, "Frame");
    assert_eq!(span as usize, size_of::<FrameUniform>());
    let expected = [
        ("inv_view_proj", offset_of!(FrameUniform, inv_view_proj)),
        ("camera_pos", offset_of!(FrameUniform, camera_pos)),
        ("sun_dir", offset_of!(FrameUniform, sun_dir)),
        ("origin_brick", offset_of!(FrameUniform, origin_brick)),
        ("brick_dims", offset_of!(FrameUniform, brick_dims)),
        ("chunk_dims", offset_of!(FrameUniform, chunk_dims)),
        ("screen", offset_of!(FrameUniform, screen)),
        ("params", offset_of!(FrameUniform, params)),
        ("lod", offset_of!(FrameUniform, lod)),
        ("jitter", offset_of!(FrameUniform, jitter)),
        ("prev_view_proj", offset_of!(FrameUniform, prev_view_proj)),
        ("prev_camera_pos", offset_of!(FrameUniform, prev_camera_pos)),
        ("out_screen", offset_of!(FrameUniform, out_screen)),
        ("win_wrap", offset_of!(FrameUniform, win_wrap)),
        ("far_a", offset_of!(FrameUniform, far_a)),
        ("far_b", offset_of!(FrameUniform, far_b)),
        ("far_origin", offset_of!(FrameUniform, far_origin)),
        ("far_levels", offset_of!(FrameUniform, far_levels)),
        ("lod_mid", offset_of!(FrameUniform, lod_mid)),
    ];
    assert_eq!(members.len(), expected.len());
    for ((name, offset), (want_name, want_offset)) in members.iter().zip(expected) {
        assert_eq!(name, want_name);
        assert_eq!(*offset as usize, want_offset, "offset of {name}");
    }
}

#[test]
fn material_struct_matches_shader() {
    let module = parse("primary", &shaders::primary());
    let (span, members) = struct_layout(&module, "MaterialGpu");
    assert_eq!(span as usize, size_of::<MaterialGpu>());
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].1 as usize, offset_of!(MaterialGpu, albedo_flags));
    assert_eq!(members[1].1 as usize, offset_of!(MaterialGpu, detail));
}

#[test]
fn slot_constants_are_generated_from_rust() {
    let header = shaders::header();
    assert!(header.contains("const SLOT_WORDS: u32 = 99u;"));
    assert!(header.contains("const SOLID_FLAG: u32 = 0x80000000u;"));
    assert!(header.contains("const MATERIAL_MASK: u32 = 0xfffu;"));
}
