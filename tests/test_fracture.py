import unittest

import torch

from voxel_destruction.device import get_device
from voxel_destruction.solver.voxels import Voxels


def _spring_energy(voxels):
    vectors = voxels.node_pos[voxels.edges[:, 1]] - voxels.node_pos[voxels.edges[:, 0]]
    stretch = vectors.norm(dim=-1) - voxels.edge_lens_rest
    return (voxels.edge_mult * stretch.square()).sum()


class FractureTests(unittest.TestCase):
    def test_rebuild_preserves_corner_state_mass_and_spring_energy(self):
        device = get_device()
        generator = torch.Generator(device=device).manual_seed(3)
        coords = torch.cartesian_prod(*[torch.arange(3, device=device)] * 3)
        voxels = Voxels.from_grid_coords(coords, h=0.7)
        density = torch.linspace(1.0, 4.0, len(coords), device=device)
        voxels.init_state(density=density)
        voxels.node_pos += torch.randn(voxels.node_pos.shape, generator=generator, device=device) * 0.1
        voxels.node_vel = torch.randn(voxels.node_vel.shape, generator=generator, device=device)
        corners = voxels.node_pos[voxels.voxel_nodes].clone()
        velocities = voxels.node_vel[voxels.voxel_nodes].clone()
        rest = voxels.node_rest[voxels.voxel_nodes].clone()
        mass = voxels.node_mass.sum()
        momentum = (voxels.node_mass[:, None] * voxels.node_vel).sum(dim=0)
        energy = _spring_energy(voxels)
        va, direction = (voxels.voxel_links >= 0).nonzero(as_tuple=True)
        vb = voxels.voxel_links[va, direction]
        pairs = torch.stack([va[va < vb], vb[va < vb]], dim=-1)

        for broken in (pairs[::2], pairs[1::2]):
            voxels.break_links(broken)
            voxels.rebuild_after_fracture()
            torch.testing.assert_close(voxels.node_pos[voxels.voxel_nodes], corners, rtol=0, atol=0)
            torch.testing.assert_close(voxels.node_vel[voxels.voxel_nodes], velocities, rtol=0, atol=0)
            torch.testing.assert_close(voxels.node_rest[voxels.voxel_nodes], rest, rtol=0, atol=0)
            torch.testing.assert_close(voxels.node_mass.sum(), mass)
            torch.testing.assert_close((voxels.node_mass[:, None] * voxels.node_vel).sum(dim=0), momentum)
            torch.testing.assert_close(_spring_energy(voxels), energy)

        self.assertEqual(voxels.N, voxels.V * 8)
        self.assertEqual(voxels.E, voxels.V * 28)
        torch.testing.assert_close(voxels.node_mass[voxels.voxel_nodes].sum(dim=1), density * voxels.h**3)


if __name__ == "__main__":
    unittest.main()
