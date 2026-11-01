//! The water surface march on the real GPU against a CPU reference: rays from above hit the
//! bilinear water level field of a small hydro grid (with a rotated toroidal slot origin) at the
//! same distance as a dense CPU sampling of the same field. Skipped when no GPU is available.

use cw_render::shaders;
use cw_render::water::WaterUniform;
use wgpu::util::DeviceExt;

const N: usize = 48;
const CS: f32 = 0.4;
const ORIGIN_SLOT: (u32, u32) = (5, 9);
const MIN_DEPTH_M: f32 = 0.002;
const RAYS: usize = 4096;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok()?;
    let required_limits = cw_gpu::render_limits(&adapter.limits());
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("water test device"),
        required_limits,
        ..Default::default()
    }))
    .ok()
}

/// Ground height (m) of cell (i, j): hills, with a basin that holds water.
fn ground_m(i: usize, j: usize) -> f32 {
    1.0 + 0.5 * (i as f32 * 0.31).sin() + 0.4 * (j as f32 * 0.23).cos()
}

const LEVEL_M: f32 = 1.2;

fn depth_m(i: usize, j: usize) -> f32 {
    (LEVEL_M - ground_m(i, j)).max(0.0)
}

/// Bilinear (level, depth) at hydro-local (x, z) metres, as the shader defines it.
fn bilinear(x: f32, z: f32) -> (f32, f32) {
    let u = x / CS - 0.5;
    let v = z / CS - 0.5;
    let (fu, fv) = (u.floor(), v.floor());
    let (fx, fz) = (u - fu, v - fv);
    let node = |i: i32, j: i32| {
        let i = i.clamp(0, N as i32 - 1) as usize;
        let j = j.clamp(0, N as i32 - 1) as usize;
        (ground_m(i, j), depth_m(i, j))
    };
    let (i, j) = (fu as i32, fv as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (a, b, c, d) = (
        node(i, j),
        node(i + 1, j),
        node(i, j + 1),
        node(i + 1, j + 1),
    );
    let g = mix(mix(a.0, b.0, fx), mix(c.0, d.0, fx), fz);
    let w = mix(mix(a.1, b.1, fx), mix(c.1, d.1, fx), fz);
    (g + w, w)
}

fn cpu_march(o: [f32; 3], d: [f32; 3], t_max: f32) -> Option<f32> {
    let lo = 0.5 * CS;
    let hi = (N as f32 - 0.5) * CS;
    let inside = |t: f32| {
        let (x, z) = (o[0] + d[0] * t, o[2] + d[2] * t);
        x >= lo && x <= hi && z >= lo && z <= hi
    };
    let wet = |t: f32| {
        let (x, z) = (o[0] + d[0] * t, o[2] + d[2] * t);
        let (level, depth) = bilinear(x, z);
        inside(t) && o[1] + d[1] * t < level && depth > MIN_DEPTH_M
    };
    let step = 0.0005;
    let mut t = 0.0;
    while t < t_max {
        if wet(t) {
            // Bisect between the last dry sample and this one.
            let (mut a, mut b) = ((t - step).max(0.0), t);
            for _ in 0..30 {
                let m = 0.5 * (a + b);
                if wet(m) {
                    b = m;
                } else {
                    a = m;
                }
            }
            return Some(b);
        }
        t += step;
    }
    None
}

#[test]
fn gpu_water_march_matches_cpu_reference() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    // Grid buffers in toroidal layout.
    let mut gd = vec![[0i32; 2]; N * N];
    for j in 0..N {
        for i in 0..N {
            let slot = ((j + ORIGIN_SLOT.1 as usize) % N) * N + (i + ORIGIN_SLOT.0 as usize) % N;
            gd[slot] = [
                (ground_m(i, j) * 1.0e6).round() as i32,
                (depth_m(i, j) * 1.0e6).round() as i32,
            ];
        }
    }
    let nb = (N as u32 - 1).div_ceil(8);
    let nb2 = nb.div_ceil(8);
    let blocks_len = u64::from(nb * nb + nb2 * nb2 + 1);
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let gd_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gd"),
        contents: bytemuck::cast_slice(&gd),
        usage: storage,
    });
    let flux_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flux"),
        size: (N * N * 16) as u64,
        usage: storage,
        mapped_at_creation: false,
    });
    let blocks_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("blocks"),
        size: blocks_len * 4,
        usage: storage,
        mapped_at_creation: false,
    });
    let uniform = WaterUniform {
        info: [N as u32, ORIGIN_SLOT.0, ORIGIN_SLOT.1, 1],
        geom: [CS, nb as f32, 0.0, 0.0],
        origin: [0.0; 4],
        cam: [0.0, 100.0, 0.0, 0.0],
    };
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("uniform"),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // Rays: random start above the water inside the window, random downward / grazing direction.
    let mut seed = 0x1234_5678_u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };
    // The march is limited to the ground hit, as in the lighting pass (rays below the ground
    // never matter).
    let ground_hit = |o: [f32; 3], d: [f32; 3]| {
        let mut t = 0.0;
        while t < 40.0 {
            let (x, z) = (o[0] + d[0] * t, o[2] + d[2] * t);
            let (level, depth) = bilinear(x, z);
            if o[1] + d[1] * t < level - depth {
                return t;
            }
            t += 0.0005;
        }
        40.0
    };
    let mut rays: Vec<[f32; 8]> = Vec::new();
    for _ in 0..RAYS {
        let o = [
            1.0 + rnd() * (N as f32 * CS - 2.0),
            1.6 + rnd() * 3.0,
            1.0 + rnd() * (N as f32 * CS - 2.0),
        ];
        let (az, el) = (rnd() * std::f32::consts::TAU, 0.05 + rnd() * 1.4);
        let d = [el.cos() * az.cos(), -el.sin(), el.cos() * az.sin()];
        rays.push([o[0], o[1], o[2], ground_hit(o, d), d[0], d[1], d[2], 0.0]);
    }
    let ray_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("rays"),
        contents: bytemuck::cast_slice(&rays),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hits"),
        size: (RAYS * 4) as u64,
        usage: storage,
        mapped_at_creation: false,
    });
    let read_back = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read back"),
        size: (RAYS * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let uni = wgpu::BufferBindingType::Uniform;
    let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[entry(0, uni), entry(1, ro), entry(3, rw)],
    });
    let trace_g2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[entry(0, uni), entry(1, ro), entry(2, ro), entry(3, ro)],
    });
    let trace_g0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[entry(0, ro), entry(1, rw)],
    });
    let bind = |layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::Buffer)]| {
        let e: Vec<_> = entries
            .iter()
            .map(|(b, buf)| wgpu::BindGroupEntry {
                binding: *b,
                resource: buf.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &e,
        })
    };
    let build_bind = bind(&build_bgl, &[(0, &uni_buf), (1, &gd_buf), (3, &blocks_buf)]);
    let g2 = bind(
        &trace_g2,
        &[
            (0, &uni_buf),
            (1, &gd_buf),
            (2, &flux_buf),
            (3, &blocks_buf),
        ],
    );
    let g0 = bind(&trace_g0, &[(0, &ray_buf), (1, &hit_buf)]);

    let trace_src = format!(
        "{}\n{}",
        shaders::water_library(),
        "struct Ray { o: vec4<f32>, d: vec4<f32> }
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
@group(0) @binding(1) var<storage, read_write> hits: array<f32>;
@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= arrayLength(&rays)) { return; }
    let r = rays[g.x];
    hits[g.x] = w_march(r.o.xyz, r.d.xyz, r.o.w);
}"
    );
    let module = |label, src: String| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    };
    let build_mod = module("build", shaders::water_blocks());
    let trace_mod = module("trace", trace_src);
    let pipeline = |label, layout: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: m,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let build_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[None, None, Some(&build_bgl)],
        immediate_size: 0,
    });
    let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&trace_g0), None, Some(&trace_g2)],
        immediate_size: 0,
    });
    let p_build = pipeline("build", &build_layout, &build_mod, "main");
    let p_l2 = pipeline("build l2", &build_layout, &build_mod, "main_l2");
    let p_trace = pipeline("trace", &trace_layout, &trace_mod, "trace");

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_bind_group(2, &build_bind, &[]);
        pass.set_pipeline(&p_build);
        pass.dispatch_workgroups(nb.div_ceil(8), nb.div_ceil(8), 1);
        pass.set_pipeline(&p_l2);
        pass.dispatch_workgroups(nb2.div_ceil(8), nb2.div_ceil(8), 1);
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&p_trace);
        pass.set_bind_group(0, &g0, &[]);
        pass.set_bind_group(2, &g2, &[]);
        pass.dispatch_workgroups((RAYS as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&hit_buf, 0, &read_back, 0, (RAYS * 4) as u64);
    queue.submit([enc.finish()]);
    let slice = read_back.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let hits: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();

    let (mut both, mut bad, mut miss_gpu, mut miss_cpu) = (0, 0, 0, 0);
    for (r, &gpu) in rays.iter().zip(&hits) {
        let cpu = cpu_march([r[0], r[1], r[2]], [r[4], r[5], r[6]], r[3]);
        match (cpu, gpu >= 0.0) {
            (Some(c), true) => {
                both += 1;
                if (c - gpu).abs() > 0.01 {
                    if bad < 8 {
                        eprintln!("ray {r:?}: cpu {c}, gpu {gpu}");
                    }
                    bad += 1;
                }
            }
            (Some(_), false) => miss_gpu += 1,
            (None, true) => miss_cpu += 1,
            (None, false) => {}
        }
    }
    eprintln!(
        "hits on both {both}, distance mismatches {bad}, gpu missed {miss_gpu}, cpu missed {miss_cpu}"
    );
    assert!(both > 300, "test scene has too few water hits: {both}");
    // Rays grazing a shoreline may legitimately differ by the sampling step of the reference.
    let tolerated = RAYS / 200;
    assert!(
        bad + miss_gpu + miss_cpu <= tolerated,
        "bad {bad}, gpu missed {miss_gpu}, cpu missed {miss_cpu}"
    );
}
