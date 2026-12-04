"""Scene assembly (loads a scene .json into a Simulation)."""

import json
from pathlib import Path

import torch

from .mesh import Mesh
from ..device import device_info, get_device
from ..solver.voxels import Voxels
from ..solver.simulation import Simulation


def _load_tensor(x, device=None):
    return torch.tensor(x, dtype=torch.float32, device=device)


def _resolve(mesh_path, scene_dir):
    """Resolves a mesh path relative to cwd first, then the scene file's directory."""
    p = Path(mesh_path)
    if p.is_absolute() or p.exists():
        return p
    return scene_dir / p


def _load_mesh(path):
    ext = Path(path).suffix
    if ext == ".vox":
        return Mesh.from_vox(str(path))
    raise ValueError(f"unsupported mesh format: {ext}")


def _build_mesh(obj, scene_dir):
    mesh = _load_mesh(_resolve(obj["mesh"], scene_dir))
    if "translate" in obj:
        mesh = mesh.translate(_load_tensor(obj["translate"]))
    return mesh


def load_scene(path):
    """Builds a Simulation and its title from a scene .json."""
    path = Path(path)
    with open(path) as f:
        scene = json.load(f)

    device_info()
    device = get_device()
    scene_dir = path.parent

    # Assemble meshes and initial conditions per object.
    meshes = []
    velocities = []
    densities = []
    density = scene["voxels"].get("density", 1.0)
    for obj in scene["objects"]:
        mesh = _build_mesh(obj, scene_dir)
        meshes.append(mesh)
        velocities.append(_load_tensor(obj.get("velocity", [0.0, 0.0, 0.0]), device=device))
        densities.append(torch.full((len(mesh.voxelmap),), obj.get("density", density), device=device))

    voxels, node_groups = Voxels.from_meshes(meshes, h=scene["voxels"]["h"])
    voxels.init_state(density=torch.cat(densities))
    for nodes, vel in zip(node_groups, velocities):
        voxels.node_vel[nodes] = vel

    sim = Simulation(
        voxels=voxels,
        k=scene["simulation"]["k"],
        dt=1 / scene["simulation"]["dt-1"],
        ground_y=scene["simulation"].get("ground_y", 0.0),
        self_collide=scene["simulation"].get("self_collide", True),
        compliance=scene["simulation"].get("compliance", 1e-6),
        do_fracture=scene["simulation"].get("do_fracture", False),
        tensile_yield=scene["simulation"].get("tensile_yield", 0.1),
    )
    return sim, scene.get("title", "simulation")
