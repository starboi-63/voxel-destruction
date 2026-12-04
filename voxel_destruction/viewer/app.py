"""Live desktop viewer with a scrubbable timeline."""

import numpy as np
from wgpu.utils import get_default_device
from rendercanvas.auto import RenderCanvas, loop

from .renderer import Renderer, pack_uniforms, pack_ground_uniforms
from .camera import OrbitCamera
from .hud import Hud


def _drag_mode(e):
    """Returns "pan" for middle or shift drags, "orbit" for plain left drags, otherwise None."""
    if e["button"] == 3 or "Shift" in e["modifiers"]:
        return "pan"
    if e["button"] == 1:
        return "orbit"
    return None


def run(source, title="voxel destruction", size=(960, 720)):
    """Opens a window and plays a frame source on a scrubbable timeline."""
    rec = source.recording
    canvas = RenderCanvas(size=size, title=title, update_mode="continuous", max_fps=60)
    device = get_default_device()
    context = canvas.get_context("wgpu")

    # Render in display space so window matches offscreen renders.
    fmt = context.get_preferred_format(device.adapter)
    if fmt.endswith("-srgb"):
        fmt = fmt[:-5]
    context.configure(device=device, format=fmt)
    renderer = Renderer(device, canvas.get_physical_size(), color_format=fmt)
    hud = Hud(device, fmt)

    # Frame initial view and size grid to match.
    pts = source.frame(source.first_frame)[0].reshape(-1, 3)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    home = dict(target=pts.mean(0).tolist(), distance=diag * 1.4, yaw=35.0, pitch=30.0)
    camera = OrbitCamera(**home)
    ground_cell = diag / 16.0
    ground_bias = diag * 1e-3
    del pts

    view = {"playing": False, "palette": True, "edges": True, "ground": True, "hud": True,
            "frame": source.first_frame, "goto": None, "seek": None}
    uploaded_frame = -1
    drag = {"mode": None, "x": 0.0, "y": 0.0}
    held = {"key": None, "ticks": 0}

    # Mouse (left drag orbits, shift or middle drag pans, wheel zooms).
    def on_pointer_down(e):
        drag["mode"], drag["x"], drag["y"] = _drag_mode(e), e["x"], e["y"]

    def on_pointer_up(e):
        drag["mode"] = None

    def on_pointer_move(e):
        if drag["mode"] is None:
            return
        dx, dy = e["x"] - drag["x"], e["y"] - drag["y"]
        drag["x"], drag["y"] = e["x"], e["y"]
        if drag["mode"] == "orbit":
            camera.orbit(dx, dy)
        else:
            camera.pan(dx, dy)

    def on_wheel(e):
        camera.zoom(-e["dy"])

    def scrub(frame):
        view["playing"] = False
        view["frame"] = int(np.clip(frame, source.first_frame, source.last_frame))

    def step_frame(delta):
        if delta > 0 and view["frame"] >= source.last_frame and source.can_extend():
            source.extend()
        scrub(view["frame"] + delta)

    def seek(target):
        if target <= source.last_frame:
            scrub(target)
        else:
            view["playing"] = False
            view["seek"] = target

    # Keys (play/pause, scrub, frame input, view toggles, panel, reset, quit).
    def on_key(e):
        nonlocal camera
        key = e["key"]

        # Frame input mode captures keys until enter commits or escape cancels.
        if view["goto"] is not None:
            if key.isdigit() and len(view["goto"]) < 6:
                view["goto"] += key
            elif key == "Backspace":
                view["goto"] = view["goto"][:-1]
            elif key == "Enter":
                if view["goto"]:
                    seek(int(view["goto"]))
                view["goto"] = None
            elif key == "Escape":
                view["goto"] = None
            return

        # Any timeline input cancels an active seek. Escape stops without quitting.
        if view["seek"] is not None:
            view["seek"] = None
            if key == "Escape":
                return

        if key == " ":
            view["playing"] = not view["playing"]
        elif key in ("ArrowRight", "ArrowLeft"):
            step_frame(1 if key == "ArrowRight" else -1)
            held["key"], held["ticks"] = key, 0
        elif key == "[":
            scrub(source.first_frame)
        elif key == "]":
            scrub(source.last_frame)
        elif key in ("f", "F"):
            view["goto"] = ""
        elif key in ("t", "T"):
            view["palette"] = not view["palette"]
        elif key in ("e", "E"):
            view["edges"] = not view["edges"]
        elif key in ("g", "G"):
            view["ground"] = not view["ground"]
        elif key in ("h", "H"):
            view["hud"] = not view["hud"]
        elif key in ("r", "R"):
            camera = OrbitCamera(**home)
        elif key == "Escape":
            canvas.close()

    def on_key_up(e):
        if e["key"] == held["key"]:
            held["key"] = None

    canvas.add_event_handler(on_pointer_down, "pointer_down")
    canvas.add_event_handler(on_pointer_up, "pointer_up")
    canvas.add_event_handler(on_pointer_move, "pointer_move")
    canvas.add_event_handler(on_wheel, "wheel")
    canvas.add_event_handler(on_key, "key_down")
    canvas.add_event_handler(on_key_up, "key_up")

    def advance():
        if view["frame"] < source.last_frame:
            view["frame"] += 1
        elif source.can_extend():
            source.extend()
            view["frame"] = source.last_frame
        else:
            view["playing"] = False

    def draw():
        nonlocal uploaded_frame
        if view["playing"]:
            advance()

        # Held arrows repeat after a short delay. Seeks chase their target quickly.
        if held["key"] is not None and view["goto"] is None:
            held["ticks"] += 1
            if held["ticks"] > 18:
                step_frame(1 if held["key"] == "ArrowRight" else -1)
        if view["seek"] is not None:
            for _ in range(10):
                if source.last_frame >= view["seek"] or not source.can_extend():
                    break
                source.extend()
            view["frame"] = min(view["seek"], source.last_frame)
            if source.last_frame >= view["seek"] or not source.can_extend():
                view["seek"] = None

        # Upload voxel data only when displayed frame changes.
        if uploaded_frame != view["frame"]:
            corners, exposed = source.frame(view["frame"])
            renderer.set_frame(corners, exposed, rec.colors)
            uploaded_frame = view["frame"]

        size_px = canvas.get_physical_size()
        view_proj, eye = camera.view_proj(size_px[0] / max(size_px[1], 1))
        uniforms = pack_uniforms(view_proj, eye, palette=view["palette"])

        ground = None
        if view["ground"]:
            center = (camera.target[0], rec.ground_y - ground_bias, camera.target[2])
            ground = pack_ground_uniforms(view_proj, center, camera.distance * 2.0, ground_cell)

        target = context.get_current_texture().create_view()
        renderer.draw(target, size_px, uniforms,
                      edges=view["edges"], ground=ground)
        if view["hud"]:
            hud.draw(target, size_px, view, source.first_frame, source.last_frame,
                     scale=canvas.get_pixel_ratio())

    canvas.request_draw(draw)
    loop.run()
