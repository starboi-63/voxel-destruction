import itertools
import unittest

import torch

from voxel_destruction.device import get_device
from voxel_destruction.solver.simulation import Simulation
from voxel_destruction.solver.voxels import Voxels, NODE_OFFSETS
from voxel_destruction.solver.hexahedra import SHAPE_GRADIENTS, _inversion_samples, inversion_constraints


def _simulation(coords, ground_y=-100.0, h=1.0):
    voxels = Voxels.from_grid_coords(torch.tensor(coords, device=get_device()), h=h)
    voxels.init_state()
    return Simulation(voxels, k=1e5, dt=1 / 3600, ground_y=ground_y)


def _determinants(simulation, positions):
    corners = positions[simulation.voxels.voxel_nodes]
    corners = corners - corners.mean(dim=1, keepdim=True)
    jacobians = torch.einsum('vni,snj->vsij', corners, SHAPE_GRADIENTS.to(dtype=positions.dtype))
    return torch.linalg.det(jacobians)


class InversionTests(unittest.TestCase):
    def test_compression_and_rotation_remain_unchanged(self):
        simulation = _simulation([[0, 0, 0]])
        rotation = torch.tensor([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], device=get_device())
        positions = simulation.voxels.node_pos * torch.tensor([0.2, 0.7, 1.3], device=get_device())
        positions = positions @ rotation.T + 3.0
        projected = simulation.project_inversions(positions)
        self.assertTrue(torch.equal(projected, positions))

    def test_local_fold_preserves_mass_center_and_rotation(self):
        simulation = _simulation([[0, 0, 0], [1, 0, 0]])
        voxels = simulation.voxels
        positions = voxels.node_pos.clone()
        positions[voxels.voxel_nodes[0, 1], 0] = -0.2
        determinants = _determinants(simulation, positions)
        self.assertLess(determinants.min().item(), 0)
        self.assertTrue((determinants.sum(dim=-1) > 0).all())

        projected = simulation.project_inversions(positions)
        self.assertGreater(_determinants(simulation, projected).min().item(), 0)
        momentum = (voxels.node_mass.unsqueeze(-1) * (projected - positions)).sum(dim=0)
        torch.testing.assert_close(momentum, torch.zeros_like(momentum), atol=2e-7, rtol=0)

        first_projection = simulation.project_inversions(positions, iters=1)
        impulse = voxels.node_mass.unsqueeze(-1) * (first_projection - positions)
        torque = torch.linalg.cross(positions, impulse).sum(dim=0)
        torch.testing.assert_close(torque, torch.zeros_like(torque), atol=2e-7, rtol=0)

        rotation = torch.tensor([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], device=get_device())
        transformed = simulation.project_inversions(positions @ rotation.T + 3.0)
        torch.testing.assert_close(transformed, projected @ rotation.T + 3.0, atol=2e-5, rtol=0)

    def test_ground_and_fracture_keep_positive_determinants(self):
        simulation = _simulation([[0, 0, 0], [1, 0, 0]], ground_y=0.0)
        voxels = simulation.voxels
        mass = voxels.node_mass.sum().clone()
        voxels.break_links(torch.tensor([[0, 1]], device=get_device()))
        voxels.rebuild_after_fracture()
        positions = voxels.node_pos.clone()
        positions[voxels.voxel_nodes[:, 4:].reshape(-1), 1] = -0.2
        positions = simulation.project_ground(positions)
        projected = simulation.project_inversions(positions)
        self.assertGreater(_determinants(simulation, projected).min().item(), 0)
        self.assertGreaterEqual(projected[:, 1].min().item(), 0)
        torch.testing.assert_close(voxels.node_mass.sum(), mass)

    def test_collinear_collapse_remains_finite(self):
        simulation = _simulation([[0, 0, 0]], h=20.0)
        positions = simulation.voxels.node_pos.clone()
        positions[:, :2] = 0
        projected = simulation.project_inversions(positions)
        self.assertTrue(torch.equal(projected, positions))

    def test_cube_relabeling_preserves_corrections(self):
        simulation = _simulation([[0, 0, 0]])
        offsets = NODE_OFFSETS.to(dtype=torch.float32)
        positions = simulation.voxels.node_pos.clone()
        positions[1, 0] = -0.2
        projected = simulation.project_inversions(positions)

        for axes in itertools.permutations(range(3)):
            for signs in itertools.product([-1, 1], repeat=3):
                rotation = torch.eye(3, device=get_device())[list(axes)]
                rotation = rotation * torch.tensor(signs, device=get_device()).unsqueeze(-1)
                if torch.linalg.det(rotation) < 0:
                    continue
                rotated = (offsets - 0.5) @ rotation.T + 0.5
                permutation = (rotated[:, None] == offsets[None]).all(dim=-1).long().argmax(dim=-1)
                transformed = simulation.project_inversions(positions[permutation])
                torch.testing.assert_close(transformed, projected[permutation], atol=2e-5, rtol=0)

    def test_valid_twisted_hexahedron_remains_unchanged(self):
        simulation = _simulation([[0, 0, 0]])
        positions = simulation.voxels.node_pos.clone()
        u, v, w = positions.unbind(dim=-1)
        positions = torch.stack([u * (1 - 2 * w) - 2 * v * w,
                                 2 * u * w + v * (1 - 2 * w), w], dim=-1)
        projected = simulation.project_inversions(positions)
        self.assertTrue(torch.equal(projected, positions))

        with self.assertRaisesRegex(RuntimeError, 'subdivision limit'):
            _inversion_samples(_determinants(simulation, positions), 1e-4, max_depth=0)

    def test_fold_between_samples_is_detected(self):
        simulation = _simulation([[0, 0, 0]])
        positions = simulation.voxels.node_pos.clone()
        u, v, w = positions.unbind(dim=-1)
        positions = torch.stack([u * (1 - 4 * w), v * (1 - 2.5 * w), w], dim=-1)
        self.assertGreater(_determinants(simulation, positions).min().item(), 0)

        margin = torch.finfo(positions.dtype).eps ** 0.5
        voxel_ids, determinants, gradients = inversion_constraints(positions.unsqueeze(0), margin)
        self.assertGreater(len(voxel_ids), 0)
        self.assertTrue((determinants < margin).all())
        self.assertTrue(torch.isfinite(gradients).all())


if __name__ == '__main__':
    unittest.main()
