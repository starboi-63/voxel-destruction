struct VsOut {
  @builtin(position) clip  : vec4<f32>,
  @location(0)       world : vec3<f32>,
  @location(1)       color : vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex : u32, @builtin(instance_index) instance : u32) -> VsOut {
  let triangle = array<u32, 6>(0, 1, 2, 0, 2, 3);
  let face = faces[instance];
  let pos = face_position(face, triangle[vertex]);
  var o : VsOut;
  o.clip  = u.view_proj * vec4<f32>(pos, 1.0);
  o.world = pos;
  o.color = face_color(face);
  return o;
}

@fragment
fn fs_main(in : VsOut) -> @location(0) vec4<f32> {
  // Face normals
  var n = normalize(cross(dpdx(in.world), dpdy(in.world)));
  let view_dir = normalize(u.eye.xyz - in.world);
  if (dot(n, view_dir) < 0.0) { n = -n; }

  let L = normalize(u.light_dir.xyz);
  let diff = max(dot(n, L), 0.0);
  let hemi = 0.5 + 0.5 * n.y;
  let ambient = u.params.y;
  let shade = ambient * hemi + (1.0 - ambient) * diff;

  let base = select(u.mono_color.xyz, in.color, u.params.x > 0.5);
  return vec4<f32>(base * shade, 1.0);
}
