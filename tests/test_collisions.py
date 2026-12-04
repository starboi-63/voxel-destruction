import json
import tempfile
import unittest
from pathlib import Path

import torch

from voxel_destruction.device import get_device
from voxel_destruction.io.scene import load_scene
from voxel_destruction.solver.simulation import Simulation
from voxel_destruction.solver.voxels import Voxels


class CollisionTests(unittest.TestCase):
    def test_scene_hard_contact_stops_fast_voxels_crossing(self):
        mesh = str(Path(__file__).resolve().parent / "fixtures" / "voxel.vox")
        for density in (2.0, 20.0):
            with self.subTest(density=density):
                scene = {
                    "voxels": {"h": 1.0, "density": 2.0},
                    "simulation": {"k": 1e7, "dt-1": 3600, "compliance": 0.0,
                                   "ground_y": -100.0},
                    "objects": [
                        {"mesh": mesh, "translate": [0, 1, 0]},
                        {"mesh": mesh, "density": density, "translate": [3, 1, 0],
                         "velocity": [-1800, 0, 0]},
                    ],
                }
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "impact.json"
                    path.write_text(json.dumps(scene))
                    sim, _ = load_scene(path)

                voxels = sim.voxels
                masses = voxels.node_mass[voxels.voxel_nodes].sum(dim=1)
                torch.testing.assert_close(masses, masses.new_tensor([2.0, density]))
                for _ in range(12):
                    sim.step()
                    centers = voxels.node_pos[voxels.voxel_nodes].mean(dim=1)
                    self.assertGreaterEqual(float(centers[1, 0] - centers[0, 0]), 1 - 1e-5)


    def test_knights_neither_pass_through_nor_gain_energy(self):
        scenes = Path(__file__).resolve().parents[1] / "scenes"
        for name, steps, speed_limit in (("knights-squishy", 330, None), ("knights-rigid", 240, 175.0)):
            with self.subTest(scene=name):
                sim, _ = load_scene(scenes / f"{name}.json")
                voxels = sim.voxels
                half = voxels.V // 2
                deepest, fastest = 0, 0.0
                centers = voxels.node_pos[voxels.voxel_nodes].mean(dim=1)

                # Centers closer than half a voxel mean knights interpenetrate. Debris faster than limit means contacts add energy.
                for _ in range(steps):
                    sim.step()
                    previous, centers = centers, voxels.node_pos[voxels.voxel_nodes].mean(dim=1)
                    gaps = torch.cdist(centers[:half], centers[half:]).amin(dim=1)
                    deepest = max(deepest, int((gaps < 0.5 * voxels.h).sum()))
                    fastest = max(fastest, float((centers - previous).norm(dim=1).max()) / sim.dt)
                self.assertLessEqual(deepest, 10)
                if speed_limit:
                    self.assertLess(fastest, speed_limit)

    def test_candidate_pairs_match_cell_neighborhoods(self):
        generator = torch.Generator().manual_seed(7)
        cells = torch.randint(-5, 6, (128, 3), generator=generator)
        cells[:27] = torch.cartesian_prod(*[torch.arange(-1, 2)] * 3)
        cells[27:35] = cells[0]
        cells[-2:] = torch.tensor([[0, 50, 0], [0, 0, 50]])
        centers = cells.float() + 0.5
        positions = centers[:, None].expand(-1, 8, -1).reshape(-1, 3) * 0.5
        permutation = torch.randperm(len(positions), generator=generator)
        nodes = permutation.argsort().reshape(-1, 8)
        positions = positions[permutation]
        neighbors = (cells[:, None] - cells[None]).abs().amax(dim=-1) <= 1
        expected = torch.triu(neighbors, diagonal=1).nonzero()
        expected_keys = expected[:, 0] * len(cells) + expected[:, 1]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        for device in devices:
            with self.subTest(device=device):
                voxels = Voxels(
                    voxel_coords=cells.to(device),
                    voxel_links=torch.full((len(cells), 6), -1, device=device),
                    voxel_nodes=nodes.to(device),
                    h=0.5,
                    node_rest=positions.to(device),
                    node_pos=positions.to(device),
                )
                sim = Simulation(voxels, k=1.0, dt=0.01)
                a, b = sim.collision_candidates(voxels.node_pos)
                self.assertTrue(bool((a < b).all()))
                self.assertEqual(a.device, voxels.node_pos.device)
                actual_keys = (a * len(cells) + b).sort().values.cpu()
                torch.testing.assert_close(actual_keys, expected_keys)


if __name__ == "__main__":
    unittest.main()
