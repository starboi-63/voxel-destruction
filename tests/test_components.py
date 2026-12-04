import unittest

import torch

from voxel_destruction.solver.voxels import _undirected_components, device


class ComponentTests(unittest.TestCase):
    def test_components_match_graph_traversal(self):
        generator = torch.Generator().manual_seed(9)
        count = 96
        permutation = torch.randperm(count, generator=generator)
        chains = [permutation[:64], permutation[64:88]]
        edges = torch.cat([torch.stack([chain[:-1], chain[1:]], dim=-1) for chain in chains])
        edges = torch.cat([edges, edges.flip(-1), edges[:5]])
        edges = edges[torch.randperm(len(edges), generator=generator)]
        adjacency = [[] for _ in range(count)]
        for a, b in edges.tolist():
            adjacency[a].append(b)
            adjacency[b].append(a)
        expected = torch.full((count,), -1)
        for node in range(count):
            if expected[node] >= 0:
                continue
            pending = [node]
            expected[node] = node
            while pending:
                for neighbor in adjacency[pending.pop()]:
                    if expected[neighbor] < 0:
                        expected[neighbor] = node
                        pending.append(neighbor)

        edges = edges.to(device)
        labels, representatives = _undirected_components(count, edges[:, 0], edges[:, 1])
        labels, representatives = labels.cpu(), representatives.cpu()
        torch.testing.assert_close(labels[:, None] == labels[None], expected[:, None] == expected[None])
        torch.testing.assert_close(representatives[labels], expected)


if __name__ == "__main__":
    unittest.main()
