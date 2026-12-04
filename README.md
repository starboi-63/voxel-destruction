# Voxel Destruction

A tensorized simulation of elastic deformation, collisions, and fracture in voxel solids, written in PyTorch.

By Tanish Makadia and Alexander Thaep.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/starboi-63/voxel-destruction
cd voxel-destruction
pip install -e ".[viewer]"  # omit [viewer] for headless solver only
```

## Usage

Run an example scene from the repository root.

```bash
voxel run scenes/knights-rigid.json                           # live viewer
voxel bake scenes/knights-rigid.json knights.vxd --steps 300  # headless simulation
voxel play knights.vxd                                        # recorded playback
```

## References

- [XPBD: Position-Based Simulation of Compliant Constrained Dynamics](https://dl.acm.org/doi/10.1145/2994258.2994272) — compliant contact for stable collision projection.
- [A GPU-Based Multilevel Additive Schwarz Preconditioner for Cloth and Deformable Body Simulation](https://dl.acm.org/doi/10.1145/3528223.3530085) — inspiration for linear system.
- [Animating Exploding Objects](https://dl.acm.org/doi/10.5555/351631.351688) — original inspiration for voxel destruction.
- [Unified Particle Physics for Real-Time Applications](https://dl.acm.org/doi/10.1145/2601097.2601152) — covariance matrix decomposition for voxel orientations (used in collisions).
- [Fast Simulation of Mass-Spring Systems](https://dl.acm.org/doi/10.1145/2508363.2508406) — Hooke's law spring energy formulation.
- [Stable but Responsive Cloth](https://dl.acm.org/doi/10.1145/566654.566624) — per-edge Hessian energy approximation.
- [An O(log n) Parallel Connectivity Algorithm](https://www.sciencedirect.com/science/article/pii/0196677482900086) — Shiloach-Vishkin algorithm for connected components (fast rebuilds after fractures).

## License

[MIT](LICENSE)

Knight and monument models by [ephtracy](https://github.com/ephtracy/voxel-model)
([MIT](assets/LICENSE.ephtracy)).
