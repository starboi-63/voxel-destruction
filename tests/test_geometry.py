import unittest

import numpy as np

from voxel_destruction.solver.voxels import FACE_NODES, NODE_OFFSETS
from voxel_destruction.viewer.geometry import frame_edge_segments


def _edge_set(vertices):
    return {tuple(sorted(map(tuple, edge))) for edge in vertices.reshape(-1, 2, 3)}


def _face_edges(corners, exposed):
    edges = []
    for voxel, visible in zip(corners, exposed):
        for face in FACE_NODES.detach().cpu().numpy()[visible]:
            for start, end in zip(face, np.roll(face, -1)):
                edges.append([voxel[start], voxel[end]])
    return np.asarray(edges, dtype=np.float32).reshape(-1, 3)


class GeometryTests(unittest.TestCase):
    def test_all_face_visibility_masks(self):
        corners = NODE_OFFSETS.detach().cpu().numpy().astype(np.float32)[None]
        corners = corners @ np.array([[1.0, 0.3, 0.0], [0.0, 0.9, 0.2], [0.1, 0.0, 1.1]], np.float32)
        for mask in range(64):
            with self.subTest(mask=mask):
                exposed = ((mask >> np.arange(6)) & 1).astype(bool)[None]
                edges = frame_edge_segments(corners, exposed)
                expected = _edge_set(_face_edges(corners, exposed))
                self.assertEqual(_edge_set(edges), expected)
                self.assertEqual(len(edges) // 2, len(expected))
                self.assertEqual(edges.dtype, np.float32)

    def test_fracture_and_reverse_playback(self):
        cube = NODE_OFFSETS.detach().cpu().numpy().astype(np.float32)
        joined = np.stack([cube, cube + [1.0, 0.0, 0.0]]).astype(np.float32)
        separated = joined.copy()
        separated[1] += [2.0, 0.3, 0.2]
        intact = np.ones((2, 6), dtype=bool)
        intact[0, 1] = intact[1, 0] = False
        fractured = np.ones((2, 6), dtype=bool)
        frames = [(joined, intact), (joined, fractured), (separated, fractured)]

        for corners, exposed in frames + frames[::-1]:
            edges = frame_edge_segments(corners, exposed)
            self.assertEqual(_edge_set(edges), _edge_set(_face_edges(corners, exposed)))
            self.assertEqual(len(edges), 48)


if __name__ == "__main__":
    unittest.main()
