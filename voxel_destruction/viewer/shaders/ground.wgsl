struct Ground {
  view_proj     : mat4x4<f32>,
  center_radius : vec4<f32>,   // xyz center, w radius
  grid          : vec4<f32>,   // x cell size, y fade start
};
@group(0) @binding(0) var<uniform> g : Ground;

struct VsOut {
  @builtin(position) clip  : vec4<f32>,
  @location(0)       world : vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
  );
  let c = corners[vi];
  let world = vec3<f32>(g.center_radius.x + c.x * g.center_radius.w,
                        g.center_radius.y,
                        g.center_radius.z + c.y * g.center_radius.w);
  var o : VsOut;
  o.clip  = g.view_proj * vec4<f32>(world, 1.0);
  o.world = world;
  return o;
}

@fragment
fn fs_main(in : VsOut) -> @location(0) vec4<f32> {
  // Distance to nearest grid line, per axis, in screen-space units.
  let coord = in.world.xz / g.grid.x;
  let aa = fwidth(coord) + 1e-6;
  let d = abs(fract(coord - 0.5) - 0.5) / aa;
  let line = 1.0 - min(min(d.x, d.y), 1.0);

  // Radial falloff dissolves plane edge into background.
  let r = length(in.world.xz - g.center_radius.xz) / g.center_radius.w;
  let fade = 1.0 - smoothstep(g.grid.y, 1.0, r);

  let base = vec3<f32>(0.09, 0.11, 0.15);
  let glow = vec3<f32>(0.24, 0.30, 0.40);
  let color = mix(base, glow, line);
  let alpha = fade * mix(0.30, 0.85, line);
  return vec4<f32>(color, alpha);
}
