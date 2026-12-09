//! Measures persistent GPU content, excluding load, setup, and readback.
//! Run release builds on a physical device. Completion samples include CPU
//! submission, driver scheduling, and GPU execution; they are not GPU timestamps.

mod shared;

use std::error::Error;
use std::io::stdout;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use clap::Parser;
use nami::{Binding, Signal};
use waterui_graphics::OffscreenSize;
use waterui_graphics::backend::GpuContentLeaf;
use waterui_graphics::backend::cherenkov::Next;
use waterui_graphics::gpu::runtime::GpuContentRenderer;
use waterui_graphics::gpu::{Display, FrameTime, GpuRuntime, RedrawHandle, wgpu};
use waterui_model3d::{Model, Model3D, OrbitCamera};

use shared::CommonArgs;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    #[command(flatten)]
    common: CommonArgs,
    /// Number of measured frames.
    #[arg(long, default_value = "300")]
    frames: NonZeroU32,
    /// Additional unmeasured frames after the explicit readiness frame.
    #[arg(long, default_value_t = 60)]
    warmup: u32,
    /// Change the camera by this many radians per frame; zero tests static idle.
    #[arg(long, default_value_t = 0.0)]
    orbit_step: f32,
}

fn completed(device: &wgpu::Device) -> Result<()> {
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_secs(10)),
    })?;
    Ok(())
}

fn summary(samples: &mut [f64]) -> serde_json::Value {
    samples.sort_by(f64::total_cmp);
    let rank = |percent: usize| (samples.len() * percent).div_ceil(100) - 1;
    serde_json::json!({
        "min": samples[0], "p50": samples[rank(50)],
        "p95": samples[rank(95)], "max": samples[samples.len() - 1],
    })
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[expect(
    clippy::cast_precision_loss,
    reason = "render sizes are bounded by GPU texture limits, far below 2^24"
)]
fn aspect(width: u32, height: u32) -> f32 {
    width as f32 / height as f32
}

/// One persistent render target driven frame by frame, the way a host does.
struct Driver {
    surface: GpuContentLeaf,
    renderer: GpuContentRenderer,
    camera: Binding<OrbitCamera>,
    orbit_step: f32,
    size: OffscreenSize,
    elapsed: Duration,
}

impl Driver {
    const DELTA: Duration = Duration::from_nanos(16_666_667);

    /// Advances the camera and the clock, renders, and reports whether the
    /// content asked for another frame.
    fn frame(&mut self) -> Result<bool> {
        if self.orbit_step != 0.0 {
            let mut next = self.camera.snapshot();
            next.set_yaw(next.yaw() + self.orbit_step)?;
            self.camera.set(next);
        }
        self.surface.frame();
        self.elapsed += Self::DELTA;
        let rendered = self.renderer.render_frame(
            self.size,
            Display {
                scale: 1.0,
                headroom: 1.0,
            },
            FrameTime::now(),
        )?;
        Ok(!matches!(rendered.next(), Next::Idle))
    }
}

struct Measurement {
    frame_requests: u64,
    wake_requests: u64,
    submit_ms: Vec<f64>,
    completed_ms: Vec<f64>,
}

/// Runs the warmup and measured frames after readiness; every frame waits
/// for GPU completion before the next one starts.
fn measure(
    driver: &mut Driver,
    device: &wgpu::Device,
    args: &Args,
    wakes: &AtomicU64,
) -> Result<Measurement> {
    let mut frame_requests = 0u64;
    for _ in 0..args.warmup {
        frame_requests += u64::from(driver.frame()?);
        completed(device)?;
    }
    let samples = args.frames.get() as usize;
    let mut submit_ms = Vec::with_capacity(samples);
    let mut completed_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        frame_requests += u64::from(driver.frame()?);
        let submitted = Instant::now();
        completed(device)?;
        let done = Instant::now();
        submit_ms.push(milliseconds(submitted.duration_since(start)));
        completed_ms.push(milliseconds(done.duration_since(start)));
    }
    Ok(Measurement {
        frame_requests,
        wake_requests: wakes.load(Ordering::Relaxed),
        submit_ms,
        completed_ms,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    shared::init_tracing();
    if !args.orbit_step.is_finite() {
        return Err("--orbit-step must be finite".into());
    }
    let runtime = pollster::block_on(GpuRuntime::new())?;
    let context = runtime.context();
    shared::require_hardware_adapter(context.adapter())?;
    let load_started = Instant::now();
    let model = pollster::block_on(Model::load(args.common.model.clone()))?;
    let asset_load_ms = milliseconds(load_started.elapsed());
    let workload = shared::workload_stats(&std::fs::read(&args.common.model)?)?;
    let size_px = (args.common.width.get(), args.common.height.get());
    let size = OffscreenSize::try_from_pixels(size_px.0, size_px.1).ok_or("zero-size render")?;
    let camera = nami::binding(shared::camera(
        &model,
        &args.common,
        aspect(size_px.0, size_px.1),
    )?);
    let playback = shared::playback(&model, args.common.clip.as_deref(), args.common.time, false)?;
    let animated = args.common.clip.is_some();
    let static_scene = !animated && args.orbit_step == 0.0;
    let mut surface = Model3D::new(model)
        .camera(camera.clone())
        .playback(nami::binding(playback))
        .into_surface();
    let wakes = Arc::new(AtomicU64::new(0));
    let count = Arc::clone(&wakes);
    let setup_started = Instant::now();
    let renderer = pollster::block_on(GpuContentRenderer::new(
        &runtime,
        context.clone(),
        surface.take_engine_content(),
        size,
        RedrawHandle::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
        }),
    ))?;
    let setup_cpu_ms = milliseconds(setup_started.elapsed());
    let mut driver = Driver {
        surface,
        renderer,
        camera,
        orbit_step: args.orbit_step,
        size,
        elapsed: Duration::ZERO,
    };
    // Always initialize fully, including --warmup=0. Setup uploads and the
    // first frame's requests are excluded from idle and timing accounting.
    driver.frame()?;
    completed(context.device())?;
    let setup_and_first_frame_ms = milliseconds(setup_started.elapsed());
    wakes.store(0, Ordering::Relaxed);
    let mut measured = measure(&mut driver, context.device(), &args, &wakes)?;
    let idle = measured.frame_requests == 0 && measured.wake_requests == 0;
    let output = serde_json::json!({
        "adapter": shared::adapter_report(context.adapter()), "workload": workload,
        "config": {
            "model": args.common.model, "width": size_px.0, "height": size_px.1,
            "format": format!("{FORMAT:?}"), "samples": args.frames.get(),
            "warmup": args.warmup, "readiness_frames": 1,
            "clip": args.common.clip, "orbit_step": args.orbit_step,
            "animation_delta_seconds": Driver::DELTA.as_secs_f64(),
        },
        "checks": {
            "frame_redraw_requests": measured.frame_requests,
            "host_wake_requests": measured.wake_requests,
            "static_idle": static_scene.then_some(idle),
        },
        "timing": {
            "cpu_submit_ms": summary(&mut measured.submit_ms),
            "completed_frame_ms": summary(&mut measured.completed_ms),
        },
        "initialization": {
            "asset_load_ms": asset_load_ms,
            "setup_cpu_ms": setup_cpu_ms,
            "setup_and_first_completed_frame_ms": setup_and_first_frame_ms,
        },
    });
    serde_json::to_writer_pretty(stdout(), &output)?;
    if static_scene && !idle {
        return Err("static content kept requesting redraws after readiness".into());
    }
    if animated && measured.frame_requests == 0 {
        return Err("playing animation failed to request another frame".into());
    }
    Ok(())
}
