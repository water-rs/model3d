//! Opt-in hardware GPU validation. Runs on a physical device or Metal CI.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use waterui_graphics::OffscreenSize;
use waterui_graphics::backend::cherenkov::Next;
use waterui_graphics::gpu::interop::GpuContentBox;
use waterui_graphics::gpu::runtime::GpuContentRenderer;
use waterui_graphics::gpu::{Display, FrameTime, GpuRuntime, RedrawHandle, wgpu};
use waterui_model3d::{Model, Model3D};

#[test]
#[ignore = "requires a hardware GPU; run explicitly with --ignored"]
fn static_content_stays_idle_and_recreates_all_device_resources() {
    let mut document = support::document();
    document["materials"] = serde_json::json!([
        {"alphaMode": "OPAQUE"},
        {"alphaMode": "MASK", "doubleSided": true},
        {"alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 0.5]}}
    ]);
    document["meshes"][0]["primitives"] = serde_json::json!([
        {"attributes": {"POSITION": 0}, "material": 0},
        {"attributes": {"POSITION": 0}, "material": 1},
        {"attributes": {"POSITION": 0}, "material": 2}
    ]);
    let model = pollster::block_on(Model::from_glb(support::glb(&document))).unwrap();
    let mut surface = Model3D::new(model).into_surface();
    let runtime = pollster::block_on(GpuRuntime::new()).expect("hardware GPU runtime");
    let size = OffscreenSize::try_from_pixels(256, 256).expect("non-zero test size");
    let display = Display {
        scale: 1.0,
        headroom: 1.0,
    };
    let wakes = Arc::new(AtomicU64::new(0));
    let mut context = runtime.context();
    for pass in 0..2 {
        assert_ne!(
            context.adapter().get_info().device_type,
            wgpu::DeviceType::Cpu
        );
        let count = Arc::clone(&wakes);
        let mut renderer = pollster::block_on(GpuContentRenderer::new(
            &runtime,
            context.clone(),
            GpuContentBox::new(surface.engine_content()),
            size,
            RedrawHandle::new(move || {
                count.fetch_add(1, Ordering::Relaxed);
            }),
        ))
        .expect("GPU content renderer mounts");
        for index in 0..3 {
            surface.frame();
            let frame_result = renderer
                .render_frame(size, display, FrameTime::now())
                .expect("frame renders");
            context
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(Duration::from_secs(10)),
                })
                .unwrap();
            if index > 0 {
                assert!(
                    matches!(frame_result.next(), Next::Idle),
                    "paused static scene requested another frame: {:?}",
                    frame_result.next()
                );
                assert_eq!(
                    wakes.load(Ordering::Relaxed),
                    0,
                    "static scene woke the host"
                );
            }
            wakes.store(0, Ordering::Relaxed);
        }
        if pass == 0 {
            let generation = context.generation();
            context.mark_device_lost_for_testing("device recreation test");
            context = pollster::block_on(runtime.context_after(generation))
                .expect("rebuilt context after device loss");
        }
    }
}
