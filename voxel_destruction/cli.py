"""Command line entry point (run scenes, capture stills, bake and play geometry)."""

import argparse


def _run(args):
    from .io.scene import load_scene
    from .recording import LiveSource
    from .viewer.app import run

    sim, title = load_scene(args.scene)
    run(LiveSource(sim), title=title)


def _bake(args):
    from pathlib import Path
    from .io.scene import load_scene
    from .io import vxd
    from .recording import Recording

    sim, _ = load_scene(args.scene)
    rec = Recording.from_sim(sim)
    rec.append(sim.voxels)  # record rest state as frame 0

    # Report projected buffer size before committing to a long simulation.
    corners, exposed = rec.frame(0)
    frames = args.steps // args.every + 1
    print(f"baking {frames} frames (~{frames * (corners.nbytes + exposed.nbytes) / 1e6:.0f} MB in memory)")

    for step in range(1, args.steps + 1):
        sim.step()
        if step % args.every == 0:
            rec.append(sim.voxels)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vxd.write(out, rec, dt=sim.dt * args.every)
    print(f"wrote {len(rec)} frames to {out.resolve()} ({out.stat().st_size / 1e6:.1f} MB)")


def _play(args):
    from pathlib import Path
    from .io import vxd
    from .recording import BakedSource
    from .viewer.app import run

    rec = vxd.read(args.file)
    run(BakedSource(rec), title=Path(args.file).stem)


def _capture(args):
    from datetime import datetime
    from pathlib import Path
    from PIL import Image
    from wgpu.utils import get_default_device
    from .io.scene import load_scene
    from .viewer.camera import OrbitCamera
    from .recording import Recording, record_frame
    from .viewer.renderer import Renderer, pack_ground_uniforms
    from .viewer.offscreen import render_array

    sim, _ = load_scene(args.scene)
    scene = Path(args.scene).stem
    size = (args.size, args.size)
    opts = dict(palette=args.textures, edges=args.edges)
    targets = list(range(0, args.steps + 1, args.every)) if args.every else [args.steps]

    if args.every:
        out_dir = Path(args.out) if args.out else Path("captures") / f"{scene}_{datetime.now():%Y%m%d-%H%M%S}"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_file = Path(args.out) if args.out else Path("captures") / f"{scene}_step{args.steps:04d}.png"
        out_file.parent.mkdir(parents=True, exist_ok=True)

    device = get_default_device()
    renderer = Renderer(device, size)
    colors = Recording.from_sim(sim).colors
    camera = None
    ground = None
    step = 0

    for i, target in enumerate(targets):
        while step < target:
            sim.step()
            step += 1

        if camera is None:
            pos = sim.voxels.node_pos
            diag = (pos.max(0).values - pos.min(0).values).norm().item()
            camera = OrbitCamera(target=pos.mean(0).tolist(), distance=diag * args.zoom,
                                 yaw=args.yaw, pitch=args.pitch)
            if args.floor:
                view_proj, _ = camera.view_proj(1.0)
                center = (camera.target[0], sim.ground_y - diag * 1e-3, camera.target[2])
                ground = pack_ground_uniforms(view_proj, center, camera.distance * 2.0, diag / 16.0)

        corners, exposed = record_frame(sim.voxels)
        arr = render_array(corners, exposed, colors, camera, size=size,
                           device=device, renderer=renderer, ground=ground, **opts)
        path = out_dir / f"frame_{i:04d}.png" if args.every else out_file
        Image.fromarray(arr, "RGBA").save(path)

    if args.every:
        print(f"wrote {len(targets)} frames to {out_dir.resolve()}")
    else:
        print(f"wrote {out_file.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="voxel", description="Voxel destruction simulator.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="open a scene in the live viewer")
    run_p.add_argument("scene", help="path to a scene .json")
    run_p.set_defaults(func=_run)

    bake_p = sub.add_parser("bake", help="simulate a scene and write baked .vxd geometry")
    bake_p.add_argument("scene", help="path to a scene .json")
    bake_p.add_argument("out", help="output .vxd path")
    bake_p.add_argument("--steps", type=int, default=300, help="number of steps to simulate")
    bake_p.add_argument("--every", type=int, default=1, help="record one frame every K steps")
    bake_p.set_defaults(func=_bake)

    play_p = sub.add_parser("play", help="open a baked .vxd file in the scrubbable viewer")
    play_p.add_argument("file", help="path to a .vxd file")
    play_p.set_defaults(func=_play)

    cap_p = sub.add_parser("capture", help="render a frame or sequence to PNG (headless)")
    cap_p.add_argument("scene", help="path to a scene .json")
    cap_p.add_argument("--steps", type=int, default=0, help="simulate up to this step")
    cap_p.add_argument("--every", type=int, default=None, help="render a sequence, one frame every K steps")
    cap_p.add_argument("--out", help="output path, default under captures/ (file for single, dir for sequence)")
    cap_p.add_argument("--textures", action=argparse.BooleanOptionalAction, default=True, help="render palette colors (default on)")
    cap_p.add_argument("--edges", action=argparse.BooleanOptionalAction, default=True, help="render wireframe edges (default on)")
    cap_p.add_argument("--floor", action=argparse.BooleanOptionalAction, default=True, help="render the ground plane (default on)")
    cap_p.add_argument("--size", type=int, default=900, help="square image size in pixels")
    cap_p.add_argument("--zoom", type=float, default=1.4, help="camera distance factor (smaller is closer)")
    cap_p.add_argument("--yaw", type=float, default=35.0, help="camera yaw in degrees")
    cap_p.add_argument("--pitch", type=float, default=30.0, help="camera pitch in degrees (positive looks down)")
    cap_p.set_defaults(func=_capture)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
