"""Build renderable vertex data from a recorded frame or a live Voxels object."""

import numpy as np

from ..solver.voxels import FACE_NODES
from ..recording import record_frame

_TRI = [0, 1, 2, 0, 2, 3]
_FACE_NODES = FACE_NODES.detach().cpu().numpy()  # (6,4) local corner ids per face

# Local edge corners and adjacent faces follow solver.voxels ordering.
_EDGE_NODES = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
])
_EDGE_FACES = np.array([
    [2, 4], [1, 2], [2, 5], [0, 2],
    [3, 4], [1, 3], [3, 5], [0, 3],
    [0, 4], [1, 4], [1, 5], [0, 5],
])


def frame_surface_verts(corners, exposed, colors):
    """Returns an (M,6) float32 array (position, color) for a frame's exposed faces."""
    vi, fi = np.nonzero(exposed)
    if vi.size == 0:
        return np.zeros((0, 6), np.float32)

    quad = corners[vi[:, None], _FACE_NODES[fi]]  # (F,4,3) face corners
    pos = quad[:, _TRI, :]                         # (F,6,3)
    col = np.broadcast_to(colors[vi][:, None, :], pos.shape)
    return np.concatenate([pos, col], axis=-1).reshape(-1, 6).astype(np.float32)


def frame_edge_segments(corners, exposed):
    """Returns exposed edges of each voxel as a (2E,3) line list."""
    visible = exposed[:, _EDGE_FACES[:, 0]] | exposed[:, _EDGE_FACES[:, 1]]
    vi, ei = np.nonzero(visible)

    # Coincident edges from different voxels remain independent through fracture.
    return corners[vi[:, None], _EDGE_NODES[ei]].reshape(-1, 3).astype(np.float32, copy=False)


def surface_verts(voxels):
    """Returns an (M,6) float32 array (position, color) for boundary faces."""
    corners, exposed = record_frame(voxels)
    return frame_surface_verts(corners, exposed, _colors(voxels))


def edge_segments(voxels):
    """Returns exposed edges of each voxel."""
    corners, exposed = record_frame(voxels)
    return frame_edge_segments(corners, exposed)


def _colors(voxels):
    if voxels.colormap is None:
        return np.full((voxels.V, 3), 0.6, np.float32)
    return voxels.colormap.detach().cpu().numpy().astype(np.float32)
