//! Offline visual gallery previews for [`waterui_model3d::Model3D`].
//!
//! Each `#[preview]` builds a self-contained glTF 2.0 GLB buffer in memory via
//! [`Model::from_glb`], so `water preview --all` renders without external asset
//! downloads.

use std::io::Cursor;
use std::time::Duration;

use glam::{Quat, Vec3};
use image::{ImageEncoder as _, RgbaImage, codecs::png::PngEncoder};
use serde_json::{Value, json};
use waterui::app::{App, Windows};
use waterui::graphics::color::{Srgb, working};
use waterui::prelude::*;
use waterui::preview;
use waterui::reactive::binding;
use waterui_model3d::{Interaction, Lighting, Model, Model3D, OrbitCamera, Playback};

/// Helper accumulating tightly packed glTF buffer views and accessors for
/// procedural in-memory GLB fixtures.
struct GlbBuilder {
    bin: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl GlbBuilder {
    const fn new() -> Self {
        Self {
            bin: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        let idx = self.buffer_views.len();
        let mut view = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.buffer_views.push(view);
        idx
    }

    fn push_f32_accessor(
        &mut self,
        values: &[f32],
        accessor_type: &str,
        components: usize,
        min_max: Option<([f32; 3], [f32; 3])>,
        target: Option<u32>,
    ) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let view = self.push_bytes(&bytes, target);
        let count = values.len() / components;
        let idx = self.accessors.len();
        let mut acc = json!({
            "bufferView": view,
            "componentType": 5126,
            "count": count,
            "type": accessor_type,
        });
        if let Some((min, max)) = min_max {
            acc["min"] = json!(min);
            acc["max"] = json!(max);
        }
        self.accessors.push(acc);
        idx
    }

    fn push_scalar_times(&mut self, times: &[f32]) -> usize {
        let min = times.iter().copied().fold(f32::INFINITY, f32::min);
        let max = times.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut bytes = Vec::with_capacity(times.len() * 4);
        for &t in times {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        let view = self.push_bytes(&bytes, None);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5126,
            "count": times.len(),
            "type": "SCALAR",
            "min": [min],
            "max": [max],
        }));
        idx
    }

    fn push_indices(&mut self, indices: &[u16]) -> usize {
        let mut bytes = Vec::with_capacity(indices.len() * 2);
        for &i in indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
        let view = self.push_bytes(&bytes, Some(34963));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5123,
            "count": indices.len(),
            "type": "SCALAR",
        }));
        idx
    }

    fn push_mesh_data(&mut self, mesh: &MeshSpec) -> Value {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut pos_flat = Vec::with_capacity(mesh.positions.len() * 3);
        for &p in &mesh.positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
            pos_flat.extend_from_slice(&p);
        }
        let mut nrm_flat = Vec::with_capacity(mesh.normals.len() * 3);
        for &n in &mesh.normals {
            nrm_flat.extend_from_slice(&n);
        }
        let mut uv_flat = Vec::with_capacity(mesh.uvs.len() * 2);
        for &uv in &mesh.uvs {
            uv_flat.extend_from_slice(&uv);
        }
        let pos_acc = self.push_f32_accessor(&pos_flat, "VEC3", 3, Some((min, max)), Some(34962));
        let nrm_acc = self.push_f32_accessor(&nrm_flat, "VEC3", 3, None, Some(34962));
        let uv_acc = self.push_f32_accessor(&uv_flat, "VEC2", 2, None, Some(34962));
        let idx_acc = self.push_indices(&mesh.indices);
        json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
            },
            "indices": idx_acc,
        })
    }

    fn finish(mut self, mut document: Value) -> Vec<u8> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        document["asset"] = json!({"version": "2.0"});
        document["buffers"] = json!([{"byteLength": self.bin.len()}]);
        document["bufferViews"] = Value::Array(self.buffer_views);
        document["accessors"] = Value::Array(self.accessors);

        let mut json_bytes = serde_json::to_vec(&document).expect("serialize glTF JSON");
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_len = u32::try_from(12 + 8 + json_bytes.len() + 8 + self.bin.len())
            .expect("GLB payload fits u32");
        let mut glb = Vec::with_capacity(total_len as usize);
        for word in [
            0x4654_6C67_u32,
            2,
            total_len,
            u32::try_from(json_bytes.len()).expect("JSON chunk fits u32"),
            0x4E4F_534A,
        ] {
            glb.extend_from_slice(&word.to_le_bytes());
        }
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(
            &u32::try_from(self.bin.len())
                .expect("BIN chunk fits u32")
                .to_le_bytes(),
        );
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&self.bin);
        glb
    }
}

struct MeshSpec {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u16>,
}

impl MeshSpec {
    const fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_quad(&mut self, corners: [[f32; 3]; 4], normal: [f32; 3]) {
        let base = u16::try_from(self.positions.len()).expect("vertex count fits u16");
        self.positions.extend_from_slice(&corners);
        self.normals.extend_from_slice(&[normal; 4]);
        self.uvs
            .extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn push_tri(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
        let base = u16::try_from(self.positions.len()).expect("vertex count fits u16");
        self.positions
            .extend_from_slice(&[a.to_array(), b.to_array(), c.to_array()]);
        self.normals.extend_from_slice(&[n; 3]);
        self.uvs
            .extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    fn box_mesh(center: [f32; 3], half: [f32; 3]) -> Self {
        let mut mesh = Self::new();
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = half;
        // +Z front
        mesh.push_quad(
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            [0.0, 0.0, 1.0],
        );
        // -Z back
        mesh.push_quad(
            [
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
            ],
            [0.0, 0.0, -1.0],
        );
        // +X right
        mesh.push_quad(
            [
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
            ],
            [1.0, 0.0, 0.0],
        );
        // -X left
        mesh.push_quad(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz - hz],
            ],
            [-1.0, 0.0, 0.0],
        );
        // +Y top
        mesh.push_quad(
            [
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
            ],
            [0.0, 1.0, 0.0],
        );
        // -Y bottom
        mesh.push_quad(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz + hz],
            ],
            [0.0, -1.0, 0.0],
        );
        mesh
    }

    fn octahedron(center: Vec3, radius: f32, height: f32) -> Self {
        let mut mesh = Self::new();
        let top = center + Vec3::new(0.0, height, 0.0);
        let bottom = center - Vec3::new(0.0, height, 0.0);
        let ring = [
            center + Vec3::new(radius, 0.0, 0.0),
            center + Vec3::new(0.0, 0.0, -radius),
            center + Vec3::new(-radius, 0.0, 0.0),
            center + Vec3::new(0.0, 0.0, radius),
        ];
        for i in 0..4 {
            let next = (i + 1) % 4;
            mesh.push_tri(ring[i], ring[next], top);
            mesh.push_tri(ring[next], ring[i], bottom);
        }
        mesh
    }
}

fn load_glb(bytes: Vec<u8>) -> Model {
    pollster::block_on(Model::from_glb(bytes)).expect("procedural GLB should load")
}

fn fitted_camera(model: &Model, yaw: f32, pitch: f32) -> OrbitCamera {
    let mut cam = OrbitCamera::fit(&model.bounds(), 1.0).expect("model bounds must be finite");
    cam.set_yaw(yaw).expect("valid yaw");
    cam.set_pitch(pitch).expect("valid pitch");
    cam
}

fn checkerboard_mask_png() -> Vec<u8> {
    let mut img = RgbaImage::new(4, 4);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let border = x == 0 || y == 0 || x == 3 || y == 3;
        let checker = (x + y) % 2 == 0;
        *px = if border || checker {
            image::Rgba([235, 240, 248, 255])
        } else {
            image::Rgba([0, 0, 0, 0])
        };
    }
    let mut png = Vec::new();
    PngEncoder::new(Cursor::new(&mut png))
        .write_image(img.as_raw(), 4, 4, image::ExtendedColorType::Rgba8)
        .expect("encode PNG");
    png
}

/// Opaque metallic-roughness PBR hero octahedron above a matte slate plinth.
fn build_opaque_pbr_glb() -> Vec<u8> {
    let mut b = GlbBuilder::new();
    let mut hero = b.push_mesh_data(&MeshSpec::octahedron(Vec3::new(0.0, 0.45, 0.0), 0.72, 0.95));
    hero["material"] = json!(0);
    let mut plinth = b.push_mesh_data(&MeshSpec::box_mesh([0.0, -0.68, 0.0], [0.95, 0.16, 0.95]));
    plinth["material"] = json!(1);

    b.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0}, {"mesh": 1}],
        "meshes": [
            {"primitives": [hero]},
            {"primitives": [plinth]},
        ],
        "materials": [
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.92, 0.68, 0.24, 1.0],
                    "metallicFactor": 0.9,
                    "roughnessFactor": 0.25,
                }
            },
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.22, 0.26, 0.34, 1.0],
                    "metallicFactor": 0.15,
                    "roughnessFactor": 0.78,
                }
            }
        ]
    }))
}

/// Opaque core framed by an alpha-masked checkerboard shield and a translucent
/// alpha-blended front plate.
fn build_alpha_modes_glb() -> Vec<u8> {
    let mut b = GlbBuilder::new();
    let png = checkerboard_mask_png();
    let img_view = b.push_bytes(&png, None);

    let mut core = b.push_mesh_data(&MeshSpec::box_mesh([0.0, 0.0, -0.25], [0.55, 0.55, 0.55]));
    core["material"] = json!(0);

    let mut mask_shield = MeshSpec::new();
    mask_shield.push_quad(
        [
            [-0.85, -0.85, 0.42],
            [0.85, -0.85, 0.42],
            [0.85, 0.85, 0.42],
            [-0.85, 0.85, 0.42],
        ],
        [0.0, 0.0, 1.0],
    );
    let mut mask_prim = b.push_mesh_data(&mask_shield);
    mask_prim["material"] = json!(1);

    let mut blend_pane = MeshSpec::new();
    blend_pane.push_quad(
        [
            [-0.45, -0.75, 0.85],
            [0.95, -0.55, 0.55],
            [0.95, 0.75, 0.55],
            [-0.45, 0.75, 0.85],
        ],
        [0.25, 0.0, 0.97],
    );
    let mut blend_prim = b.push_mesh_data(&blend_pane);
    blend_prim["material"] = json!(2);

    b.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [{"mesh": 0}, {"mesh": 1}, {"mesh": 2}],
        "meshes": [
            {"primitives": [core]},
            {"primitives": [mask_prim]},
            {"primitives": [blend_prim]},
        ],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.16, 0.54, 0.92, 1.0],
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.4,
                }
            },
            {
                "alphaMode": "MASK",
                "alphaCutoff": 0.5,
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "baseColorFactor": [0.96, 0.84, 0.28, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.5,
                }
            },
            {
                "alphaMode": "BLEND",
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.95, 0.30, 0.45, 0.50],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.2,
                }
            }
        ]
    }))
}

/// Articulated two-wing assembly with a `"swing"` keyframe clip targeting
/// child rotations and vertical offset.
fn build_animated_pose_glb() -> Vec<u8> {
    let mut b = GlbBuilder::new();
    let mut hub = b.push_mesh_data(&MeshSpec::box_mesh([0.0, 0.0, 0.0], [0.35, 0.35, 0.35]));
    hub["material"] = json!(0);
    let mut wing = b.push_mesh_data(&MeshSpec::box_mesh([0.55, 0.0, 0.0], [0.5, 0.12, 0.22]));
    wing["material"] = json!(1);

    let times = b.push_scalar_times(&[0.0, 1.0]);
    let rot_a = Quat::IDENTITY;
    let rot_b = Quat::from_rotation_z(0.65) * Quat::from_rotation_y(0.45);
    let rot_values = [
        rot_a.x, rot_a.y, rot_a.z, rot_a.w, rot_b.x, rot_b.y, rot_b.z, rot_b.w,
    ];
    let rot_out = b.push_f32_accessor(&rot_values, "VEC4", 4, None, None);
    let tr_out = b.push_f32_accessor(&[0.0, 0.0, 0.0, 0.0, 0.45, 0.0], "VEC3", 3, None, None);

    b.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"mesh": 0, "children": [1, 2]},
            {"mesh": 1, "translation": [0.35, 0.0, 0.0]},
            {"mesh": 1, "translation": [-0.35, 0.0, 0.0], "rotation": [0.0, 1.0, 0.0, 0.0]},
        ],
        "meshes": [
            {"primitives": [hub]},
            {"primitives": [wing]},
        ],
        "materials": [
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.24, 0.78, 0.62, 1.0],
                    "metallicFactor": 0.4,
                    "roughnessFactor": 0.35,
                }
            },
            {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.95, 0.56, 0.20, 1.0],
                    "metallicFactor": 0.7,
                    "roughnessFactor": 0.28,
                }
            }
        ],
        "animations": [{
            "name": "swing",
            "samplers": [
                {"input": times, "output": rot_out, "interpolation": "LINEAR"},
                {"input": times, "output": tr_out, "interpolation": "LINEAR"},
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 1, "path": "rotation"}},
                {"sampler": 1, "target": {"node": 0, "path": "translation"}},
            ]
        }]
    }))
}

/// Preview: opaque metallic-roughness PBR octahedron and matte plinth.
#[preview]
pub fn opaque_pbr_mesh() -> impl View {
    let model = load_glb(build_opaque_pbr_glb());
    let camera = fitted_camera(&model, 0.65, 0.35);
    Model3D::new(model)
        .camera(binding(camera))
        .background(working::from_linear_srgb([0.07, 0.09, 0.14], 1.0))
        .interaction(Interaction::NONE)
}

/// Preview: opaque core behind alpha-masked checkerboard and alpha-blended glass.
#[preview]
pub fn alpha_mask_and_blend() -> impl View {
    let model = load_glb(build_alpha_modes_glb());
    let camera = fitted_camera(&model, 0.42, 0.24);
    Model3D::new(model)
        .camera(binding(camera))
        .background(working::from_linear_srgb([0.08, 0.09, 0.12], 1.0))
        .interaction(Interaction::NONE)
}

/// Preview: warm/cool dual-light PBR shading over a custom midnight background.
#[preview]
pub fn custom_lighting_and_background() -> impl View {
    let model = load_glb(build_opaque_pbr_glb());
    let camera = fitted_camera(&model, -0.75, 0.42);
    let lighting = Lighting {
        light_direction: Vec3::new(-0.7, -0.8, -0.5).normalize(),
        light_color: Srgb::new(1.0, 0.78, 0.45),
        light_intensity: 4.5,
        fill_direction: Vec3::new(0.8, 0.25, 0.6).normalize(),
        fill_color: Srgb::new(0.22, 0.72, 1.0),
        fill_intensity: 2.2,
        ambient_color: Srgb::new(0.16, 0.20, 0.42),
        ambient_intensity: 0.35,
        exposure: 1.15,
    };
    Model3D::new(model)
        .camera(binding(camera))
        .lighting(lighting)
        .background(working::from_linear_srgb([0.03, 0.04, 0.09], 1.0))
        .interaction(Interaction::NONE)
}

/// Preview: deterministic mid-clip pose evaluated from an in-memory glTF animation.
///
/// # Panics
///
/// Panics if the procedural GLB fails to load or select its built-in `"swing"` clip.
#[preview]
pub fn animated_pose() -> impl View {
    let model = load_glb(build_animated_pose_glb());
    let camera = fitted_camera(&model, 0.52, 0.32);
    let mut playback = Playback::new();
    let clip = model.clip_named("swing").expect("swing clip exists");
    playback.select_clip(&model, clip).expect("select clip");
    playback
        .seek(&model, Duration::from_millis(500))
        .expect("seek mid-clip");
    Model3D::new(model)
        .camera(binding(camera))
        .playback(binding(playback))
        .background(working::from_linear_srgb([0.06, 0.08, 0.12], 1.0))
        .interaction(Interaction::NONE)
}

/// Application entry point displaying the four `Model3D` gallery showcases.
#[must_use]
pub fn app(env: Environment) -> App<impl Windows> {
    App::new(env).window(Window::new("Model3D Gallery", || {
        vstack((
            hstack((opaque_pbr_mesh(), alpha_mask_and_blend())).spacing(8.0),
            hstack((custom_lighting_and_background(), animated_pose())).spacing(8.0),
        ))
        .spacing(8.0)
        .padding_with(12.0)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_preview_glbs_load_with_valid_bounds() {
        for glb in [
            build_opaque_pbr_glb(),
            build_alpha_modes_glb(),
            build_animated_pose_glb(),
        ] {
            let model = load_glb(glb);
            assert!(model.bounds().is_valid());
        }
        let _ = opaque_pbr_mesh();
        let _ = alpha_mask_and_blend();
        let _ = custom_lighting_and_background();
        let _ = animated_pose();
    }
}
