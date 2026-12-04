import unittest
import weakref
from types import SimpleNamespace

import numpy as np
import torch

from voxel_destruction.device import get_device
from voxel_destruction.recording import BakedSource, LiveSource, Recording
from voxel_destruction.solver.voxels import Voxels


class RecordingTests(unittest.TestCase):
    def test_live_history_rolls_without_stopping(self):
        device = get_device()
        voxels = Voxels.from_grid_coords(torch.tensor([[0, 0, 0]], device=device))
        voxels.init_state()
        motion = torch.tensor([1.0, 0.0, 0.0], device=device)
        sim = SimpleNamespace(voxels=voxels, dt=1 / 360, ground_y=0.0,
                              step=lambda: voxels.node_pos.add_(motion))
        source = LiveSource(sim, max_bytes=3 * (8 * 3 * 4 + 6))
        recording = source.recording
        initial = source.frame(0)[0].copy()
        discarded = [weakref.ref(array) for array in source.frame(0)]

        for frame in range(1, 11):
            self.assertTrue(source.can_extend())
            source.extend()
            self.assertEqual(source.last_frame, frame)
            self.assertEqual(source.first_frame, max(0, frame - 2))
            self.assertEqual(len(recording), min(frame + 1, 3))

        self.assertIs(source.recording, recording)
        self.assertTrue(all(reference() is None for reference in discarded))
        voxels.node_pos.zero_()
        voxels.voxel_links.zero_()
        for frame in range(8, 11):
            corners, exposed = source.frame(frame)
            np.testing.assert_array_equal(corners, initial + [frame, 0.0, 0.0])
            self.assertTrue(exposed.all())
        for frame in (-1, 0, 7, 11):
            with self.assertRaises(IndexError):
                source.frame(frame)

        frames = [recording.frame(i) for i in range(len(recording))]
        corners, exposed = zip(*frames)
        decoded = Recording.from_frames(recording.colors, recording.h, recording.ground_y,
                                        recording.dt, corners, exposed, recording.bounds)
        baked = BakedSource(decoded)
        self.assertEqual((baked.first_frame, baked.last_frame), (0, 2))
        self.assertFalse(baked.can_extend())
        np.testing.assert_array_equal(baked.frame(0)[0], source.frame(8)[0])
        with self.assertRaises(IndexError):
            baked.frame(-1)

    def test_snapshots_and_bounds_survive_fracture(self):
        device = get_device()
        voxels = Voxels.from_grid_coords(torch.tensor([[0, 0, 0], [1, 0, 0]], device=device))
        voxels.init_state()
        colors = np.full((voxels.V, 3), 0.6, np.float32)
        recording = Recording(colors, voxels.h, 0.0, 1 / 360)
        recording.append(voxels)
        original_corners, original_exposed = (data.copy() for data in recording.frame(0))

        voxels.break_links(torch.tensor([[0, 1]], device=device))
        voxels.rebuild_after_fracture()
        voxels.node_pos[voxels.voxel_nodes[1]] += torch.tensor([3.0, -2.0, 4.0], device=device)
        recording.append(voxels)
        fractured_corners, fractured_exposed = (data.copy() for data in recording.frame(1))
        voxels.node_pos.zero_()
        voxels.voxel_links.zero_()

        for frame, expected in enumerate(((original_corners, original_exposed),
                                           (fractured_corners, fractured_exposed))):
            for actual, saved in zip(recording.frame(frame), expected):
                np.testing.assert_array_equal(actual, saved)
        points = np.concatenate([original_corners, fractured_corners]).reshape(-1, 3)
        np.testing.assert_array_equal(recording.bounds[0], points.min(0))
        np.testing.assert_array_equal(recording.bounds[1], points.max(0))


if __name__ == "__main__":
    unittest.main()
