"""Visualisation: trajectories -> GIF, with communication edges drawn."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: works in CI and over ssh
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from mrdc.sim import Trajectory


def save_gif(
    traj: Trajectory,
    path: str | Path,
    position_slice: slice = slice(0, 2),
    region: tuple[float, float, float, float] | None = None,
    stride: int = 2,
    fps: int = 20,
    trail: int = 15,
    title: str = "",
) -> Path:
    """Render ``traj`` as an animated GIF.

    Args:
        position_slice: which columns of the state are (x, y); default first two.
        region: (xmin, xmax, ymin, ymax); default = bounding box of the run + margin.
        stride: draw every ``stride``-th step (GIF size is dominated by frame count).
        trail:  how many past (drawn) frames of each robot's path to show.

    Edges are taken from ``traj.adjacency`` so what you see is the graph the
    controllers actually used (it changes over time for disk graphs).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = traj.states[:, :, position_slice]  # (T+1, N, 2)
    n = pos.shape[1]
    if region is None:
        lo, hi = pos.reshape(-1, 2).min(0), pos.reshape(-1, 2).max(0)
        pad = 0.1 * max(float(np.max(hi - lo)), 1e-6)
        region = (lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad)

    frames = list(range(0, len(pos), stride))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(region[0], region[1])
    ax.set_ylim(region[2], region[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    edges = LineCollection([], colors="tab:gray", linewidths=0.8, alpha=0.6)
    ax.add_collection(edges)
    trails = [ax.plot([], [], color="tab:blue", alpha=0.25, lw=1)[0] for _ in range(n)]
    dots = ax.scatter(pos[0, :, 0], pos[0, :, 1], c="tab:red", s=30, zorder=3)
    label = ax.set_title(title)

    def draw(f: int):
        k = frames[f]
        p = pos[k]
        dots.set_offsets(p)
        # adjacency[k] is the graph used to compute the action leaving state k;
        # the last state has none, so reuse the final graph.
        adj = traj.adj_log[traj.adj_index[min(k, len(traj.adj_index) - 1)]] if len(traj.adj_index) else None
        if adj is not None:
            ii, jj = np.nonzero(np.triu(adj, 1))
            edges.set_segments([[p[i], p[j]] for i, j in zip(ii, jj)])
        for r, line in enumerate(trails):
            lo = max(0, k - trail * stride)
            line.set_data(pos[lo : k + 1, r, 0], pos[lo : k + 1, r, 1])
        label.set_text(f"{title}  t = {k * traj.dt:.1f} s".strip())
        return dots, edges, *trails

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
