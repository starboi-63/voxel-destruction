"""Headless rendering of voxel geometry to an RGBA array or PNG."""

import numpy as np
import wgpu
from wgpu.utils import get_default_device

from .renderer import Renderer, pack_uniforms


def render_array(corners, exposed, colors, camera, size=(768, 768), device=None, renderer=None,
                 palette=True, edges=True, ground=None, **opts):
    """Renders scene into an array of raw image pixel values."""
    device = device or get_default_device()
    renderer = renderer or Renderer(device, size)

    vp, eye = camera.view_proj(size[0] / size[1])
    uniforms = pack_uniforms(vp, eye, palette=palette, **opts)

    tex = device.create_texture(
        size=(size[0], size[1], 1),
        format=renderer.color_format,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    renderer.set_frame(corners, exposed, colors)
    renderer.draw(tex.create_view(), size, uniforms, edges=edges, ground=ground)

    # read_texture needs bytes_per_row aligned to 256. Pad then crop to width.
    bpr = (size[0] * 4 + 255) // 256 * 256
    data = device.queue.read_texture(
        {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
        {"offset": 0, "bytes_per_row": bpr, "rows_per_image": size[1]},
        (size[0], size[1], 1),
    )
    return np.frombuffer(data, np.uint8).reshape(size[1], bpr // 4, 4)[:, :size[0], :]


def render_png(corners, exposed, colors, camera, path, size=(768, 768), **opts):
    """Renders scene to a PNG at path."""
    from PIL import Image

    arr = render_array(corners, exposed, colors, camera, size=size, **opts)
    Image.fromarray(arr, "RGBA").save(path)
