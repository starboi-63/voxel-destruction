"""Measures consecutive frames for comparisons between Git branches."""

import argparse
import json
import time

import numpy as np
import torch

from voxel_destruction.io.scene import load_scene
from voxel_destruction.recording import LiveSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="scenes/monuments.json")
    parser.add_argument("--start", type=int, default=300)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sim, _ = load_scene(args.scene)
    sync = torch.cuda.synchronize if sim.voxels.node_pos.is_cuda else lambda: None
    for _ in range(args.start):
        sim.step()
    source = LiveSource(sim)
    render = None
    adapter = None

    if args.render:
        import wgpu
        from wgpu.utils import get_default_device
        from voxel_destruction.viewer.camera import OrbitCamera
        from voxel_destruction.viewer.geometry import frame_edge_segments, frame_surface_verts
        from voxel_destruction.viewer.renderer import Renderer, pack_ground_uniforms, pack_uniforms

        device = get_default_device()
        adapter = device.adapter.info["device"]
        size = (1920, 1080)
        renderer = Renderer(device, size)
        texture = device.create_texture(size=(*size, 1), format=renderer.color_format,
                                        usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        fence = device.create_buffer(size=4, usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
        camera = OrbitCamera(target=sim.voxels.node_pos.mean(0).tolist(), distance=350,
                             yaw=35, pitch=30)
        matrix, eye = camera.view_proj(size[0] / size[1])
        uniforms = pack_uniforms(matrix, eye)
        ground = pack_ground_uniforms(matrix, (camera.target[0], sim.ground_y - 0.2, camera.target[2]), 700, 12)

        def render():
            corners, exposed = source.frame(source.last_frame)
            colors = source.recording.colors
            if hasattr(renderer, "set_frame"):
                renderer.set_frame(corners, exposed, colors)
                renderer.draw(texture.create_view(), size, uniforms, ground=ground)
            else:
                vertices = frame_surface_verts(corners, exposed, colors)
                edges = frame_edge_segments(corners, exposed)
                renderer.draw(texture.create_view(), size, vertices, edges, uniforms, ground=ground)
            device.queue.read_buffer(fence)

    samples = []
    for _ in range(args.warmup + args.frames):
        sync()
        start = time.perf_counter()
        source.extend()
        sync()
        simulated = time.perf_counter()
        if render is not None:
            render()
        finished = time.perf_counter()
        samples.append([(simulated - start) * 1000, (finished - simulated) * 1000,
                        (finished - start) * 1000])
    samples = np.asarray(samples[args.warmup:])
    median = np.median(samples, axis=0)
    print(json.dumps({"scene": args.scene, "device": str(sim.voxels.node_pos.device),
                      "adapter": adapter,
                      "voxels": sim.voxels.V, "nodes": sim.voxels.N,
                      "start": args.start, "frames": args.frames,
                      "median_ms": dict(zip(["simulation_recording", "render", "total"], median.tolist())),
                      "p95_total_ms": float(np.percentile(samples[:, 2], 95))}))


if __name__ == "__main__":
    main()
