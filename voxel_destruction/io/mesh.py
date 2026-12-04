"""Mesh loading from MagicaVoxel .vox files."""

import torch
import struct
from dataclasses import dataclass

@dataclass
class Mesh:
    path:         str
    colormap:     torch.Tensor
    voxelmap:     torch.Tensor

    def translate(self, offset):
        self.voxelmap[:, :3] += torch.Tensor(offset).to(self.voxelmap.dtype)
        return self

    @staticmethod
    def from_vox(path: str) -> "Mesh":
        """Loads a MagicaVoxel .vox file. Z-up source coords are remapped to Y-up."""
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"VOX ":
            raise ValueError(f"Not a MagicaVoxel file: {path}")

        # After the 8-byte header, MAIN's children carry XYZI voxels and an optional RGBA palette.
        pos = 8
        main_content_size = struct.unpack("<I", data[pos+4:pos+8])[0]
        main_children_size = struct.unpack("<I", data[pos+8:pos+12])[0]
        pos += 12 + main_content_size
        end = pos + main_children_size

        xyzi_chunks = []
        palette = None
        while pos < end:
            chunk_id = data[pos:pos+4]
            cs = struct.unpack("<I", data[pos+4:pos+8])[0]
            chs = struct.unpack("<I", data[pos+8:pos+12])[0]
            content = data[pos+12:pos+12+cs]
            if chunk_id == b"XYZI":
                n = struct.unpack("<I", content[:4])[0]
                arr = torch.frombuffer(bytearray(content[4:4+4*n]), dtype=torch.uint8).reshape(n, 4)
                xyzi_chunks.append(arr)
            elif chunk_id == b"RGBA":
                palette = torch.frombuffer(bytearray(content), dtype=torch.uint8).reshape(256, 4)
            pos += 12 + cs + chs

        if not xyzi_chunks:
            raise ValueError(f"No XYZI chunks in {path}")

        raw = torch.cat(xyzi_chunks, dim=0).long()  # (N,4) [x, y_vox, z_vox, color]
        # MagicaVoxel is Z-up and this codebase is Y-up (see voxels.NODE_OFFSETS).
        voxelmap = torch.stack([raw[:, 0], raw[:, 2], raw[:, 1], raw[:, 3]], dim=1).to(torch.int32)

        if palette is None:
            palette = torch.full((256, 3), 0.6, dtype=torch.float32)
        else:
            palette = palette[:, :3].float() / 255.0

        # VOX color indices 1-255 address RGBA entries 0-254.
        color_idx = voxelmap[:, 3].long() - 1
        colormap = palette[color_idx]

        return Mesh(path=path, colormap=colormap, voxelmap=voxelmap)
