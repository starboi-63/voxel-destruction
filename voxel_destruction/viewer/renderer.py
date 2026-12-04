"""WebGPU renderer."""

import numpy as np
import wgpu

from .shaders import load

# Uniform layout (mat4 view_proj, then 5 vec4 eye, light_dir, mono_color, edge_color, params).
UNIFORM_FLOATS = 16 + 5 * 4
# Ground uniform layout (mat4 view_proj, vec4 center_radius, vec4 grid).
GROUND_FLOATS = 16 + 4 + 4
SAMPLE_COUNT = 4
DEPTH_FORMAT = wgpu.TextureFormat.depth32float


def pack_uniforms(view_proj, eye, *, palette=True, ambient=0.35, light_dir=(0.4, 1.0, 0.6),
                  mono_color=(0.62, 0.70, 0.82), edge_color=(0.04, 0.05, 0.08)):
    """Packs camera and shading options into the renderer's uniform float layout."""
    ld = np.asarray(light_dir, np.float32)
    ld = ld / np.linalg.norm(ld)

    u = np.zeros(UNIFORM_FLOATS, np.float32)
    u[0:16] = np.ascontiguousarray(view_proj.T).reshape(-1)  # column-major for WGSL
    u[16:19] = eye
    u[20:23] = ld
    u[24:27] = mono_color
    u[28:31] = edge_color
    u[32:34] = (1.0 if palette else 0.0, ambient)
    return u


def pack_ground_uniforms(view_proj, center, radius, cell, fade_start=0.55):
    """Packs the ground plane's transform and grid spacing into its uniform layout."""
    u = np.zeros(GROUND_FLOATS, np.float32)
    u[0:16] = np.ascontiguousarray(view_proj.T).reshape(-1)  # column-major for WGSL
    u[16:19] = center
    u[19] = radius
    u[20], u[21] = cell, fade_start
    return u


class Renderer:
    """Renders voxel faces and edges into a target view."""

    def __init__(self, device, size, color_format=wgpu.TextureFormat.rgba8unorm):
        self.device = device
        self.color_format = color_format
        self._msaa = None
        self._depth = None
        self._targets_size = None
        self._buffers = {}
        self._face_count = 0
        self._geometry_bind_group = None

        self.uniform_buf = device.create_buffer(
            size=UNIFORM_FLOATS * 4,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        bgl = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.bind_group = device.create_bind_group(layout=bgl, entries=[{
            "binding": 0,
            "resource": {"buffer": self.uniform_buf, "offset": 0, "size": UNIFORM_FLOATS * 4},
        }])
        self.geometry_layout = device.create_bind_group_layout(entries=[{
            "binding": binding,
            "visibility": wgpu.ShaderStage.VERTEX,
            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
        } for binding in range(3)])
        layout = device.create_pipeline_layout(bind_group_layouts=[bgl, self.geometry_layout])

        self.ground_uniform_buf = device.create_buffer(
            size=GROUND_FLOATS * 4,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        ground_bgl = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.ground_bind_group = device.create_bind_group(layout=ground_bgl, entries=[{
            "binding": 0,
            "resource": {"buffer": self.ground_uniform_buf, "offset": 0, "size": GROUND_FLOATS * 4},
        }])

        self.surface_pipeline = self._surface_pipeline(layout)
        self.edge_pipeline = self._edge_pipeline(layout)
        self.ground_pipeline = self._ground_pipeline(
            device.create_pipeline_layout(bind_group_layouts=[ground_bgl]))
        self._ensure_targets(size)

    def _surface_pipeline(self, layout):
        shader = self.device.create_shader_module(code=load("geometry.wgsl") + load("voxels.wgsl"))
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": shader, "entry_point": "vs_main"},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list,
                       "cull_mode": wgpu.CullMode.none},
            depth_stencil={"format": DEPTH_FORMAT, "depth_write_enabled": True,
                           "depth_compare": wgpu.CompareFunction.less},
            multisample={"count": SAMPLE_COUNT, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
            fragment={"module": shader, "entry_point": "fs_main",
                      "targets": [{"format": self.color_format}]},
        )

    def _edge_pipeline(self, layout):
        shader = self.device.create_shader_module(code=load("geometry.wgsl") + load("wireframe.wgsl"))
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": shader, "entry_point": "vs_main"},
            primitive={"topology": wgpu.PrimitiveTopology.line_list},
            depth_stencil={"format": DEPTH_FORMAT, "depth_write_enabled": False,
                           "depth_compare": wgpu.CompareFunction.less_equal},
            multisample={"count": SAMPLE_COUNT, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
            fragment={"module": shader, "entry_point": "fs_main",
                      "targets": [{"format": self.color_format}]},
        )

    def _ground_pipeline(self, layout):
        shader = self.device.create_shader_module(code=load("ground.wgsl"))
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": shader, "entry_point": "vs_main"},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list,
                       "cull_mode": wgpu.CullMode.none},
            depth_stencil={"format": DEPTH_FORMAT, "depth_write_enabled": True,
                           "depth_compare": wgpu.CompareFunction.less},
            multisample={"count": SAMPLE_COUNT, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
            fragment={"module": shader, "entry_point": "fs_main", "targets": [{
                "format": self.color_format,
                "blend": {
                    "color": {"src_factor": wgpu.BlendFactor.src_alpha,
                              "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                              "operation": wgpu.BlendOperation.add},
                    "alpha": {"src_factor": wgpu.BlendFactor.one,
                              "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                              "operation": wgpu.BlendOperation.add},
                },
            }]},
        )

    def _ensure_targets(self, size):
        if self._targets_size == tuple(size):
            return
        self._msaa = self.device.create_texture(
            size=(size[0], size[1], 1), sample_count=SAMPLE_COUNT,
            format=self.color_format, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        self._depth = self.device.create_texture(
            size=(size[0], size[1], 1), sample_count=SAMPLE_COUNT,
            format=DEPTH_FORMAT, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        self._targets_size = tuple(size)

    def set_frame(self, corners, exposed, colors):
        """Uploads voxel data and exposed face indices for subsequent draws."""
        faces = np.flatnonzero(exposed).astype(np.uint32)
        arrays = (np.ascontiguousarray(corners, np.float32),
                  np.ascontiguousarray(colors, np.float32), faces)
        entries = []
        for binding, data in enumerate(arrays):
            buffer = self._buffers.get(binding)
            if buffer is None or buffer.size < data.nbytes:
                capacity = max(4, 1 << max(0, data.nbytes - 1).bit_length())
                buffer = self.device.create_buffer(
                    size=capacity, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
                self._buffers[binding] = buffer
            if data.nbytes:
                self.device.queue.write_buffer(buffer, 0, data)
            entries.append({"binding": binding,
                            "resource": {"buffer": buffer, "size": max(4, data.nbytes)}})
        self._geometry_bind_group = self.device.create_bind_group(
            layout=self.geometry_layout, entries=entries)
        self._face_count = faces.size

    def draw(self, target_view, size, uniforms, edges=True, ground=None,
             clear=(0.05, 0.06, 0.09, 1.0)):
        """Renders the ground, faces, and edges into target_view."""
        self._ensure_targets(size)
        self.device.queue.write_buffer(self.uniform_buf, 0, uniforms)
        if ground is not None:
            self.device.queue.write_buffer(self.ground_uniform_buf, 0, ground)

        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[{
                "view": self._msaa.create_view(),
                "resolve_target": target_view,
                "clear_value": clear,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
            }],
            depth_stencil_attachment={
                "view": self._depth.create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        if ground is not None:
            rp.set_pipeline(self.ground_pipeline)
            rp.set_bind_group(0, self.ground_bind_group)
            rp.draw(6, 1, 0, 0)
        if self._face_count:
            rp.set_pipeline(self.surface_pipeline)
            rp.set_bind_group(0, self.bind_group)
            rp.set_bind_group(1, self._geometry_bind_group)
            rp.draw(6, self._face_count, 0, 0)
            if edges:
                rp.set_pipeline(self.edge_pipeline)
                rp.draw(8, self._face_count, 0, 0)
        rp.end()
        self.device.queue.submit([enc.finish()])
