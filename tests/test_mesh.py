import struct
import tempfile
import unittest
from pathlib import Path

import torch

from voxel_destruction.io.mesh import Mesh


def _chunk(chunk_id, content):
    return chunk_id + struct.pack("<II", len(content), 0) + content


class MeshTests(unittest.TestCase):
    def test_rgba_palette_indices(self):
        palette = bytearray(256 * 4)
        palette[:8] = bytes([255, 0, 0, 255, 0, 255, 0, 255])
        palette[254 * 4:255 * 4] = bytes([0, 0, 255, 255])
        palette[255 * 4:] = bytes([255, 0, 255, 255])
        voxels = bytes([0, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 255])
        children = (
            _chunk(b"SIZE", struct.pack("<III", 3, 1, 1))
            + _chunk(b"XYZI", struct.pack("<I", 3) + voxels)
            + _chunk(b"RGBA", palette)
        )
        data = b"VOX " + struct.pack("<I", 150)
        data += b"MAIN" + struct.pack("<II", 0, len(children)) + children

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "palette.vox"
            path.write_bytes(data)
            mesh = Mesh.from_vox(str(path))

        expected_colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(mesh.colormap, expected_colors)


if __name__ == "__main__":
    unittest.main()
