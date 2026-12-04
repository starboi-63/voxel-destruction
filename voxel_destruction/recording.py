"""Geometry records for timeline scrubbing and .vxd baking."""

from collections import deque

import numpy as np


def record_frame(voxels):
    """Snapshots each voxel's corner positions and exposed faces."""
    corners = voxels.node_pos[voxels.voxel_nodes]  # (V,8,3)
    exposed = voxels.voxel_links == -1             # (V,6)
    return (corners.detach().cpu().numpy().astype(np.float32, copy=False),
            exposed.detach().cpu().numpy())


class Recording:
    """Sequence of recorded frames plus the static data needed to draw them."""

    def __init__(self, colors, h, ground_y, dt):
        self.colors = colors          # (V,3) float32 in [0,1]
        self.h = float(h)
        self.ground_y = float(ground_y)
        self.dt = float(dt)           # seconds per recorded frame
        self._frames = deque()        # (corners, exposed) snapshots
        self._lo = None
        self._hi = None

    @staticmethod
    def from_sim(sim):
        """Creates an empty recording carrying a simulation's static data."""
        vox = sim.voxels
        colors = (vox.colormap.detach().cpu().numpy().astype(np.float32)
                  if vox.colormap is not None else np.full((vox.V, 3), 0.6, np.float32))
        return Recording(colors, vox.h, sim.ground_y, sim.dt)

    @classmethod
    def from_frames(cls, colors, h, ground_y, dt, corners, exposed, bounds):
        """Builds a recording from decoded frames and a known bounding box."""
        rec = cls(colors, h, ground_y, dt)
        rec._frames = deque(zip(corners, exposed))
        rec._lo, rec._hi = bounds
        return rec

    def append(self, voxels):
        """Snapshots one frame from a voxel state and grows the run's bounding box."""
        corners, exposed = record_frame(voxels)
        self._frames.append((corners, exposed))

        # Reduce shared node positions on their device before copying bounds to CPU.
        bounds = voxels.node_pos.detach().aminmax(dim=0)
        lo, hi = (bound.cpu().numpy().astype(np.float32, copy=False) for bound in bounds)
        self._lo = lo if self._lo is None else np.minimum(self._lo, lo)
        self._hi = hi if self._hi is None else np.maximum(self._hi, hi)

    def frame(self, i):
        """Returns (corners, exposed) at retained index i."""
        return self._frames[i]

    def discard_oldest(self):
        """Discards earliest retained frame."""
        self._frames.popleft()

    def __len__(self):
        return len(self._frames)

    @property
    def V(self):
        return self.colors.shape[0]

    @property
    def bounds(self):
        """Returns (min_xyz, max_xyz) over every recorded corner."""
        return self._lo, self._hi


class LiveSource:
    """Feeds the viewer frames and extends the recording by stepping the sim."""

    def __init__(self, sim, max_bytes=4 * 2**30):
        self.sim = sim
        self.rec = Recording.from_sim(sim)
        self.rec.append(sim.voxels)  # record rest state as frame 0
        self.first_frame = 0

        # Bound retained history without stopping simulation.
        corners, exposed = self.rec.frame(0)
        self.max_frames = max(2, int(max_bytes // (corners.nbytes + exposed.nbytes)))

    @property
    def recording(self):
        return self.rec

    @property
    def last_frame(self):
        return self.first_frame + len(self.rec) - 1

    def frame(self, i):
        """Returns retained snapshot for absolute frame i."""
        if not self.first_frame <= i <= self.last_frame:
            raise IndexError(f"Frame {i} is outside retained history")
        return self.rec.frame(i - self.first_frame)

    def can_extend(self):
        return True

    def extend(self):
        self.sim.step()
        if len(self.rec) >= self.max_frames:
            self.rec.discard_oldest()
            self.first_frame += 1
        self.rec.append(self.sim.voxels)


class BakedSource:
    """Feeds the viewer frames from a finished recording."""

    def __init__(self, rec):
        self.rec = rec
        self.first_frame = 0

    @property
    def recording(self):
        return self.rec

    @property
    def last_frame(self):
        return len(self.rec) - 1

    def frame(self, i):
        """Returns recorded snapshot for absolute frame i."""
        if not self.first_frame <= i <= self.last_frame:
            raise IndexError(f"Frame {i} is outside recorded history")
        return self.rec.frame(i)

    def can_extend(self):
        return False

    def extend(self):
        pass
