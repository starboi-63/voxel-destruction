@vertex
fn vs_main(@builtin(vertex_index) vertex : u32, @builtin(instance_index) instance : u32)
    -> @builtin(position) vec4<f32> {
  let pos = face_position(faces[instance], ((vertex + 1u) / 2u) % 4u);
  return u.view_proj * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
  return vec4<f32>(u.edge_color.xyz, 1.0);
}
