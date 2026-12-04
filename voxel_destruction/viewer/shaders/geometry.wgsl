struct Uniforms {
  view_proj  : mat4x4<f32>,
  eye        : vec4<f32>,
  light_dir  : vec4<f32>,
  mono_color : vec4<f32>,
  edge_color : vec4<f32>,
  params     : vec4<f32>,
};
@group(0) @binding(0) var<uniform> u : Uniforms;
@group(1) @binding(0) var<storage, read> corners : array<f32>;
@group(1) @binding(1) var<storage, read> colors : array<f32>;
@group(1) @binding(2) var<storage, read> faces : array<u32>;

// Face corners follow solver.voxels.FACE_NODES ordering.
const FACE_NODES = array<vec4<u32>, 6>(
  vec4<u32>(0, 3, 7, 4), vec4<u32>(1, 5, 6, 2),
  vec4<u32>(0, 1, 2, 3), vec4<u32>(4, 7, 6, 5),
  vec4<u32>(0, 4, 5, 1), vec4<u32>(3, 2, 6, 7),
);

fn face_position(face : u32, corner : u32) -> vec3<f32> {
  let index = (face / 6u * 8u + FACE_NODES[face % 6u][corner]) * 3u;
  return vec3<f32>(corners[index], corners[index + 1u], corners[index + 2u]);
}

fn face_color(face : u32) -> vec3<f32> {
  let index = face / 6u * 3u;
  return vec3<f32>(colors[index], colors[index + 1u], colors[index + 2u]);
}
