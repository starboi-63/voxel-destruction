import unittest

import torch

from voxel_destruction.device import get_device
from voxel_destruction.solver.simulation import Simulation
from voxel_destruction.solver.voxels import Voxels


class IntegrationTests(unittest.TestCase):
    def test_gravity_accumulates_below_position_precision(self):
        voxels = Voxels.from_grid_coords(torch.tensor([[80, 100, 30]], device=get_device()))
        voxels.init_state()
        sim = Simulation(voxels, k=1e7, dt=1 / 9000, self_collide=False, do_fracture=False)
        initial = voxels.node_pos.clone()
        steps = 100

        for _ in range(steps):
            sim.step()

        velocity = (sim.gravity * sim.dt * steps).expand_as(voxels.node_vel)
        displacement = sim.gravity * sim.dt**2 * steps * (steps + 1) / 2
        torch.testing.assert_close(voxels.node_vel, velocity, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(voxels.node_pos, initial + displacement, atol=5e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
