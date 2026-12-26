//! The season colours of a species or a scatter rule: does it stay green, what colour does it turn
//! to in autumn and does it blossom in spring.
//!
//! The colours are data (`plants.ron`, `scatter.ron`). They reach the shaders as two numbers per
//! instance ([`SeasonLook::codes`]), which `smooth_season.wgsl` blends with the season weights of
//! [`crate::weather::season_weights`]. A plant without data falls back to the season class of its
//! leaf style ([`crate::foliage_tex::style_season`]).

use cw_data::{PlantSpecies, ScatterRule};

/// WGSL of the season colours; needs `hue_like` of the terrain shader.
pub(crate) const SEASON_WGSL: &str = include_str!("../assets/shaders/smooth_season.wgsl");

/// Code of a plant without a tint (`SEASON_CODE_DEFAULT` in the shader).
const CODE_DEFAULT: f32 = -1.0;
/// Code of an evergreen (`SEASON_CODE_EVERGREEN` in the shader).
const CODE_EVERGREEN: f32 = -2.0;

/// How the foliage of one plant follows the year.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeasonLook {
    /// Keeps its colour all year.
    pub evergreen: bool,
    /// Autumn colour, sRGB bytes.
    pub autumn_srgb: Option<[u8; 3]>,
    /// Colour of the spring blossom, sRGB bytes.
    pub blossom_srgb: Option<[u8; 3]>,
}

/// A colour as an integer below 2^24, which an `f32` holds exactly.
fn pack([r, g, b]: [u8; 3]) -> f32 {
    (u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b)) as f32
}

impl SeasonLook {
    /// The look of a plant species.
    pub fn of_species(s: &PlantSpecies) -> Self {
        Self {
            evergreen: s.evergreen,
            autumn_srgb: s.autumn_tint_srgb,
            blossom_srgb: s.blossom_tint_srgb,
        }
    }

    /// The look of the items of a scatter rule.
    pub fn of_rule(r: &ScatterRule) -> Self {
        Self {
            evergreen: false,
            autumn_srgb: r.autumn_tint_srgb,
            blossom_srgb: r.blossom_tint_srgb,
        }
    }

    /// The autumn and the blossom code of the shader instances.
    pub fn codes(&self) -> [f32; 2] {
        let autumn = match self.autumn_srgb {
            _ if self.evergreen => CODE_EVERGREEN,
            Some(c) => pack(c),
            None => CODE_DEFAULT,
        };
        [autumn, self.blossom_srgb.map_or(CODE_DEFAULT, pack)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weather::season_weights;
    use cw_data::{MaterialRegistry, PlantRegistry};
    use wgpu::util::DeviceExt;

    fn look(name: &str) -> SeasonLook {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let plants = PlantRegistry::load_bundled(&mats).expect("plants");
        let id = plants.id_of(name).expect("species");
        SeasonLook::of_species(plants.get(id).expect("species"))
    }

    #[test]
    fn codes_are_exact_and_match_the_shader_constants() {
        let l = SeasonLook {
            evergreen: false,
            autumn_srgb: Some([255, 254, 253]),
            blossom_srgb: Some([0, 0, 1]),
        };
        assert_eq!(l.codes(), [0x00FF_FEFD as f32, 1.0]);
        assert_eq!(l.codes()[0] as u32, 0x00FF_FEFD);
        assert_eq!(SeasonLook::default().codes(), [CODE_DEFAULT; 2]);
        for (name, v) in [("DEFAULT", CODE_DEFAULT), ("EVERGREEN", CODE_EVERGREEN)] {
            let line = format!("const SEASON_CODE_{name}: f32 = {v:.1};");
            assert!(SEASON_WGSL.contains(&line), "{line}");
        }
        assert_eq!(look("scots_pine").codes()[0], CODE_EVERGREEN);
        // The larch is a conifer that turns.
        assert!(look("larch").codes()[0] > 0.0);
    }

    /// Runs `coded_foliage` of the real shader on (colour, code, year phase, plant hash) inputs.
    fn shade(gpu: &cw_gpu::HeadlessGpu, inputs: &[([f32; 3], f32, f32, f32)]) -> Vec<[f32; 3]> {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        let from = terrain.find("// Linear luminance.").expect("luma");
        let to = terrain.find("// Foliage colour `c`").expect("hue_like");
        let source = format!(
            "{}\n{SEASON_WGSL}\n
            struct Item {{ c: vec4<f32>, w: vec4<f32> }}
            @group(0) @binding(0) var<storage, read_write> items: array<Item>;
            @compute @workgroup_size(1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                let it = items[id.x];
                items[id.x].c = vec4<f32>(coded_foliage(it.c.rgb, it.c.w, it.w.xyz, it.w.w), 0.0);
            }}",
            &terrain[from..to]
        );
        let data: Vec<[f32; 8]> = inputs
            .iter()
            .map(|&(c, code, phase, h)| {
                let [spring, _, autumn, winter] = season_weights(phase);
                [c[0], c[1], c[2], code, spring, autumn, winter, h]
            })
            .collect();
        let (device, queue) = (&gpu.device, &gpu.queue);
        let items = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("season items"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let size = items.size();
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("season readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("season test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("season test"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: items.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(inputs.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&items, 0, &back, 0, size);
        queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| assert!(r.is_ok()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = back.slice(..).get_mapped_range().to_vec();
        bytemuck::cast_slice::<u8, [f32; 8]>(&bytes)
            .iter()
            .map(|v| [v[0], v[1], v[2]])
            .collect()
    }

    #[test]
    fn each_species_turns_to_its_own_autumn_colour() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        const LEAF: [f32; 3] = [0.10, 0.19, 0.05];
        const SPRING: f32 = 0.07;
        const SUMMER: f32 = 0.30;
        const AUTUMN: f32 = 0.57;
        let run = |name: &str, phase: f32, h: f32| (LEAF, look(name).codes()[0], phase, h);
        let mut inputs = Vec::new();
        for h in [0.05, 0.4, 0.9] {
            for (name, phase) in [
                ("scots_pine", AUTUMN),
                ("conifer", 0.80),
                ("oak", SUMMER),
                ("birch", SPRING),
                ("birch", AUTUMN),
                ("oak", AUTUMN),
                ("larch", AUTUMN),
                ("willow", AUTUMN),
            ] {
                inputs.push(run(name, phase, h));
            }
        }
        let out = shade(&gpu, &inputs);
        assert_eq!(out, shade(&gpu, &inputs), "deterministic");
        for o in out.chunks_exact(8) {
            let [
                pine,
                spruce,
                oak_summer,
                birch_spring,
                birch,
                oak,
                larch,
                willow,
            ] = <[[f32; 3]; 8]>::try_from(o).expect("eight cases");
            // Evergreens in autumn and winter, and every leaf in summer, are untouched.
            for c in [pine, spruce, oak_summer] {
                assert_eq!(c, LEAF);
            }
            // The spring flush is brighter and still green.
            assert!(birch_spring[1] > LEAF[1] && birch_spring[1] > birch_spring[0]);
            // Golden: red and green high and close, no blue. Russet: red well above green.
            let rg = |c: [f32; 3]| c[0] / c[1];
            assert!((1.0..2.1).contains(&rg(birch)), "birch {birch:?}");
            assert!(birch[2] < 0.3 * birch[1], "birch {birch:?}");
            assert!(rg(oak) > 1.4 * rg(birch), "oak {oak:?} birch {birch:?}");
            assert!(
                rg(larch) > rg(birch) && rg(larch) < rg(oak),
                "larch {larch:?}"
            );
            // The willow pales: the least red and the least saturated of them.
            assert!(
                rg(willow) < rg(birch) && willow[2] > birch[2],
                "willow {willow:?}"
            );
        }
    }
}
