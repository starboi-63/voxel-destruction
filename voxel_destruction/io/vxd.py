"""Read and write baked .vxd geometry files.

Every file begins with magic bytes so a reader can reject anything that is not
a real .vxd file before attempting to decode. The layout (little-endian) is

    magic      4 bytes       b"VXD1"
    V, F       2 uint32      voxel and frame counts
    h          float32       voxel edge length
    dt         float32       seconds per frame
    ground_y   float32       ground plane height
    lo         3 float32     minimum corner position over the whole run
    hi         3 float32     maximum corner position over the whole run
    colors     V x 3 uint8   one RGB triple per voxel
    frames     F frames in step order

with each frame comprised of

    corners    V x 8 x 3 uint16   corner positions quantized across [lo, hi]
    exposed    V uint8            one bit per face, set for faces on the boundary

A reader recovers positions as lo + corners / 65535 * (hi - lo). Each byte in `exposed`
corresponds to one voxel. Bits 0-5 follow the link direction order in solver.voxels
(-x, +x, -y, +y, -z, +z). The top two bits are unused (a voxel has six faces).
"""

import struct

import numpy as np

from ..recording import Recording

MAGIC = b"VXD1"


def write(path, rec, dt=None):
    """Writes a Recording to path with corner positions quantized to 16 bits."""
    V, F = rec.V, len(rec)
    lo, hi = rec.bounds
    span = np.where(hi > lo, hi - lo, 1.0).astype(np.float32)

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", V, F))
        f.write(struct.pack("<fff", rec.h, dt or rec.dt, rec.ground_y))
        f.write(lo.astype("<f4").tobytes())
        f.write(hi.astype("<f4").tobytes())
        f.write((rec.colors * 255.0 + 0.5).clip(0, 255).astype(np.uint8).tobytes())

        for i in range(F):
            corners, exposed = rec.frame(i)
            q = ((corners - lo) / span * 65535.0 + 0.5).clip(0, 65535).astype("<u2")
            f.write(q.tobytes())
            mask = np.zeros(V, np.uint8)
            for d in range(6):
                mask |= exposed[:, d].astype(np.uint8) << d
            f.write(mask.tobytes())


def read(path):
    """Reads a .vxd file into a Recording and dequantizes corners to float32."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != MAGIC:
        raise ValueError(f"Not a .vxd file: {path}")

    V, F = struct.unpack_from("<II", data, 4)
    h, dt, ground_y = struct.unpack_from("<fff", data, 12)
    lo = np.frombuffer(data, "<f4", 3, 24)
    hi = np.frombuffer(data, "<f4", 3, 36)
    span = np.where(hi > lo, hi - lo, 1.0).astype(np.float32)

    off = 48
    colors = np.frombuffer(data, np.uint8, V * 3, off).reshape(V, 3).astype(np.float32) / 255.0
    off += V * 3

    corners_all, exposed_all = [], []
    stride = V * 8 * 3
    for _ in range(F):
        q = np.frombuffer(data, "<u2", stride, off).reshape(V, 8, 3)
        off += stride * 2
        mask = np.frombuffer(data, np.uint8, V, off)
        off += V

        corners_all.append((lo + q.astype(np.float32) / 65535.0 * span).astype(np.float32))
        exposed_all.append(((mask[:, None] >> np.arange(6)) & 1).astype(bool))

    return Recording.from_frames(colors, h, ground_y, dt, corners_all, exposed_all,
                                 (lo.copy(), hi.copy()))
