"""Panel of controls and simulation state drawn over the scene."""

import numpy as np
import wgpu
from PIL import Image, ImageDraw, ImageFont

from .shaders import load

_BG = (10, 13, 18, 210)
_LABEL = (118, 130, 148, 255)
_VALUE = (203, 213, 227, 255)
_TRACK = (38, 44, 54, 255)
_FILL = (96, 140, 190, 255)
_CAP_FILL = (28, 34, 44, 255)
_CAP_EDGE = (58, 66, 80, 255)

# Backtick segments render as keycaps and remaining text renders plain.
_CONTROLS = [
    ("`space`", "play / pause"),
    ("`←` `→`", "step frame"),
    ("`[` `]`", "jump to oldest / latest"),
    ("`f`", "go to frame"),
    ("drag", "orbit"),
    ("`shift` + drag", "pan"),
    ("middle drag", "pan"),
    ("wheel", "zoom"),
    ("`t` `e` `g`", "textures / edges / ground"),
    ("`r`", "reset view"),
    ("`h`", "toggle panel"),
    ("`esc`", "quit"),
]

_fonts = {}

WGSL = load("hud.wgsl")


def _font(px):
    px = max(8, int(round(px)))
    if px not in _fonts:
        _fonts[px] = ImageFont.load_default(size=px)
    return _fonts[px]


def _draw_arrow(img, box, left, scale):
    """Draws an antialiased arrow stroke pointing left or right within box."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ss = 4

    # Stroke into a supersampled mask, then downscale for smooth edges.
    mask = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(mask)
    cy = h * ss // 2
    inset = round(0.26 * h * ss)
    tail, tip = (w * ss - inset, inset) if left else (inset, w * ss - inset)
    head = round(0.40 * abs(tip - tail))
    sign = -1 if left else 1
    lw = max(ss, round(1.2 * scale * ss))
    d.line([(tail, cy), (tip, cy)], fill=255, width=lw)
    d.line([(tip - sign * head, cy - head), (tip, cy), (tip - sign * head, cy + head)],
           fill=255, width=lw, joint="curve")
    img.paste(_VALUE, (x0, y0), mask.resize((w, h), Image.LANCZOS))


def _draw_binding(img, draw, label, x, y, font, scale):
    """Draws a binding label whose backtick segments render as keycaps."""
    pad_x, radius = round(5 * scale), round(3 * scale)
    ascent, descent = font.getmetrics()
    h = ascent + descent
    for i, seg in enumerate(label.split("`")):
        if not seg:
            continue
        if i % 2 == 0:
            draw.text((x, y), seg, font=font, fill=_LABEL)
            x += round(draw.textlength(seg, font=font))
            continue
        w = h if seg in ("←", "→") else round(draw.textlength(seg, font=font)) + pad_x * 2
        draw.rounded_rectangle([x, y, x + w, y + h],
                               radius=radius, fill=_CAP_FILL, outline=_CAP_EDGE)
        if seg in ("←", "→"):
            _draw_arrow(img, (x, y, x + w, y + h), seg == "←", scale)
        else:
            draw.text((x + pad_x, y), seg, font=font, fill=_VALUE)
        x += w


def _render_panel(frame, first, last, playing, goto, seek, palette, edges, ground, scale):
    """Rasterizes panel to a contiguous RGBA array at the given scale."""
    state = lambda on: "on" if on else "off"
    if goto is not None:
        status = f"go to {goto}_"
    elif seek is not None:
        status = f"seeking {seek}"
    elif playing:
        status = "playing"
    else:
        status = "paused"
    rows = [
        ("frame", f"{frame} / {last}   {status}"),
        *([("history", f"{first} to {last}")] if first else []),
        ("view", f"textures {state(palette)}, edges {state(edges)}, ground {state(ground)}"),
        None,
        *_CONTROLS,
    ]
    font = _font(14 * scale)
    pad, line, value_x, width = (round(v * scale) for v in (14, 24, 110, 340))

    bar_top = pad + line * len(rows) + round(6 * scale)
    bar_h = round(5 * scale)
    img = Image.new("RGBA", (width, bar_top + bar_h + pad), _BG)
    draw = ImageDraw.Draw(img)
    y = pad
    for row in rows:
        if row is not None:
            _draw_binding(img, draw, row[0], pad, y, font, scale)
            draw.text((value_x, y), row[1], font=font, fill=_VALUE)
        y += line

    # Timeline filled to current frame.
    x0, x1 = pad, width - pad
    fx = x0 + (round((x1 - x0) * (frame - first) / (last - first)) if last > first else 0)
    draw.rectangle([x0, bar_top, x1, bar_top + bar_h], fill=_TRACK)
    draw.rectangle([x0, bar_top, fx, bar_top + bar_h], fill=_FILL)
    return np.ascontiguousarray(np.asarray(img))


class Hud:
    """Renders the controls panel over the scene."""

    def __init__(self, device, color_format):
        self.device = device
        self._sig = None
        self._tex = None
        self._view = None
        self._size = (0, 0)

        self.uniform = device.create_buffer(
            size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.sampler = device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear)

        self.bgl = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float,
                         "view_dimension": wgpu.TextureViewDimension.d2}},
        ])
        shader = device.create_shader_module(code=WGSL)
        self.pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[self.bgl]),
            vertex={"module": shader, "entry_point": "vs"},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            multisample={"count": 1, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
            fragment={"module": shader, "entry_point": "fs", "targets": [{
                "format": color_format,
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

    def _ensure_texture(self, sig):
        if sig == self._sig:
            return
        panel = _render_panel(*sig)
        h, w = panel.shape[:2]
        if (w, h) != self._size:
            self._tex = self.device.create_texture(
                size=(w, h, 1), format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
            self._view = self._tex.create_view()
            self._size = (w, h)
        self.device.queue.write_texture(
            {"texture": self._tex, "mip_level": 0, "origin": (0, 0, 0)},
            panel, {"offset": 0, "bytes_per_row": w * 4, "rows_per_image": h}, (w, h, 1))
        self._sig = sig

    def draw(self, target_view, viewport, view, first, last, scale=1.0, margin=16):
        """Renders the panel into target_view."""
        sig = (view["frame"], first, last, view["playing"], view["goto"],
               view["seek"], view["palette"], view["edges"], view["ground"], round(scale, 3))
        self._ensure_texture(sig)
        w, h = self._size
        m = margin * scale
        u = np.array([m, m, w, h, viewport[0], viewport[1], 0, 0], np.float32)
        self.device.queue.write_buffer(self.uniform, 0, u)

        bind = self.device.create_bind_group(layout=self.bgl, entries=[
            {"binding": 0, "resource": {"buffer": self.uniform, "offset": 0, "size": 32}},
            {"binding": 1, "resource": self.sampler},
            {"binding": 2, "resource": self._view},
        ])
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": target_view, "resolve_target": None,
            "load_op": wgpu.LoadOp.load, "store_op": wgpu.StoreOp.store,
        }])
        rp.set_pipeline(self.pipeline)
        rp.set_bind_group(0, bind)
        rp.draw(6, 1, 0, 0)
        rp.end()
        self.device.queue.submit([enc.finish()])
