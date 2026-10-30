//! The winit application: window lifecycle, fixed-timestep simulation and rendering.

use crate::stats::FrameStats;
use anyhow::{Context, Result, anyhow};
use cw_core::consts::TICK_RATE_HZ;
use cw_core::time::{SimTick, TICK_DT_S};
use cw_gpu::{Frame, GpuConfig, GpuContext};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Sky colour in sRGB, used as the clear colour.
const SKY_SRGB: [f64; 3] = [0.53, 0.75, 0.92];
/// Upper bound on simulation ticks per rendered frame (prevents a spiral of death).
const MAX_TICKS_PER_FRAME: u32 = 5;
/// Frames rendered in `--smoke-test` mode.
const SMOKE_TEST_FRAMES: u32 = 120;
/// Give up on the smoke test if it takes longer than this.
const SMOKE_TEST_TIMEOUT: Duration = Duration::from_secs(60);

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Everything that exists only while a window is open.
struct Gfx {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct App {
    smoke_test: bool,
    gfx: Option<Gfx>,
    error: Option<anyhow::Error>,
    stats: FrameStats,
    last_frame: Instant,
    accumulator_s: f64,
    tick: SimTick,
    frames_presented: u32,
    smoke_start: Option<Instant>,
    started: Instant,
}

/// Runs the application until the window closes (or the smoke test completes).
pub fn run(smoke_test: bool) -> Result<()> {
    let event_loop = EventLoop::new().context("cannot create event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        smoke_test,
        gfx: None,
        error: None,
        stats: FrameStats::default(),
        last_frame: Instant::now(),
        accumulator_s: 0.0,
        tick: SimTick(0),
        frames_presented: 0,
        smoke_start: None,
        started: Instant::now(),
    };
    tracing::info!(
        smoke_test,
        tick_rate_hz = TICK_RATE_HZ,
        "starting claudeworld"
    );
    event_loop.run_app(&mut app).context("event loop failed")?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl App {
    fn create_gfx(event_loop: &ActiveEventLoop) -> Result<Gfx> {
        let attrs = Window::default_attributes()
            .with_title("Claudeworld")
            .with_inner_size(LogicalSize::new(1600.0, 900.0))
            .with_resizable(true);
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("cannot create window")?,
        );
        let size = window.inner_size();
        let gpu = pollster::block_on(GpuContext::new(
            window.clone(),
            size.width,
            size.height,
            GpuConfig::default(),
        ))
        .context("cannot initialise GPU")?;

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            gpu.config.format,
            egui_wgpu::RendererOptions::default(),
        );
        Ok(Gfx {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
        })
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: anyhow::Error) {
        self.error = Some(error);
        event_loop.exit();
    }

    /// Advances the simulation by one fixed step.
    fn sim_tick(&mut self) {
        self.tick = self.tick.next();
    }

    /// Runs as many fixed simulation steps as the elapsed time requires, capped per frame.
    fn advance_simulation(&mut self, dt_s: f64) {
        self.accumulator_s += dt_s;
        let mut ticks = 0;
        while self.accumulator_s >= TICK_DT_S && ticks < MAX_TICKS_PER_FRAME {
            self.sim_tick();
            self.accumulator_s -= TICK_DT_S;
            ticks += 1;
        }
        if ticks == MAX_TICKS_PER_FRAME {
            // Fell behind: drop the backlog rather than spiralling.
            self.accumulator_s = self.accumulator_s.min(TICK_DT_S);
        }
    }

    fn draw(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt_s = now.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        self.stats.record(dt_s);
        self.advance_simulation(dt_s);

        if self.smoke_test && self.started.elapsed() > SMOKE_TEST_TIMEOUT {
            self.fail(
                event_loop,
                anyhow!("smoke test timed out before rendering enough frames"),
            );
            return;
        }

        let (fps, frame_ms, tick) = (self.stats.fps(), self.stats.frame_ms(), self.tick.0);
        let Some(gfx) = self.gfx.as_mut() else { return };

        let adapter = gfx.gpu.adapter_info();
        let input = gfx.egui_state.take_egui_input(&gfx.window);
        let output = gfx.egui_ctx.run_ui(input, |ui| {
            egui::Window::new("Debug")
                .resizable(false)
                .show(ui.ctx(), |ui| {
                    ui.label(format!("FPS: {fps:.0}"));
                    ui.label(format!("Frame: {frame_ms:.2} ms"));
                    ui.label(format!("Sim tick: {tick}"));
                    ui.label(format!("GPU: {} ({:?})", adapter.name, adapter.backend));
                });
        });
        gfx.egui_state
            .handle_platform_output(&gfx.window, output.platform_output);
        let paint_jobs = gfx
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);

        // Texture uploads must happen every frame, even when the frame is skipped, because
        // egui sends each texture update exactly once.
        for (id, delta) in &output.textures_delta.set {
            gfx.egui_renderer
                .update_texture(&gfx.gpu.device, &gfx.gpu.queue, *id, delta);
        }
        let frame = match gfx.gpu.acquire_frame() {
            Ok(Frame::Ready(frame)) => Some(frame),
            Ok(Frame::Skip) => None,
            Err(e) => {
                self.fail(event_loop, e.into());
                return;
            }
        };
        let Some(frame) = frame else {
            for id in &output.textures_delta.free {
                gfx.egui_renderer.free_texture(id);
            }
            std::thread::sleep(Duration::from_millis(5));
            return;
        };

        let device = &gfx.gpu.device;
        let queue = &gfx.gpu.queue;
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gfx.gpu.config.width, gfx.gpu.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame encoder"),
        });
        let extra_buffers =
            gfx.egui_renderer
                .update_buffers(device, queue, &mut encoder, &paint_jobs, &screen);
        {
            let [r, g, b] = SKY_SRGB.map(srgb_to_linear);
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            gfx.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        queue.submit(extra_buffers.into_iter().chain(Some(encoder.finish())));
        gfx.window.pre_present_notify();
        frame.present();
        for id in &output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }

        self.frames_presented += 1;
        if self.smoke_test {
            self.smoke_progress(event_loop);
        }
    }

    fn smoke_progress(&mut self, event_loop: &ActiveEventLoop) {
        // Timing starts at the first presented frame, which excludes window/GPU setup.
        let start = *self.smoke_start.get_or_insert_with(Instant::now);
        if self.frames_presented >= SMOKE_TEST_FRAMES {
            let intervals = f64::from(self.frames_presented - 1).max(1.0);
            let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / intervals;
            tracing::info!(
                frames = self.frames_presented,
                avg_frame_ms = format!("{avg_ms:.2}"),
                sim_ticks = self.tick.0,
                "smoke test finished"
            );
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match Self::create_gfx(event_loop) {
            Ok(gfx) => {
                self.last_frame = Instant::now();
                self.gfx = Some(gfx);
            }
            Err(e) => self.fail(event_loop, e),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(gfx) = self.gfx.as_mut() {
            let _ = gfx.egui_state.on_window_event(&gfx.window, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape) =>
            {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.draw(event_loop),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gfx) = self.gfx.as_ref() {
            gfx.window.request_redraw();
        }
    }
}
