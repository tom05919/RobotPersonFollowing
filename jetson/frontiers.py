"""Frontiers: where mapped space meets unmapped space (W5, for RPF-Search).

A frontier cell is a free cell with an unknown 4-neighbour. They come straight
from the grid, instead of RPF-Search's edge detection on a map image. Touching
frontier cells (8-connected) are grouped, and each group gets a viewpoint: the
free cell in it that the robot can stand on, nearest the group's centre.

Scoring the frontiers (person probability, reachability, information gain,
travel cost, nearness to the last choice) is the goal selector's job (W7);
this file gives it the candidates, their size (information gain) and, with
astar.travel_distance, the grid distances.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

try:
    from grid import distance_field
except ImportError:          # imported as jetson.frontiers
    from .grid import distance_field


@dataclass
class Frontier:
    cells: np.ndarray        # (N, 2) int (row, col)
    centroid: tuple          # odom (x, y) of the mean cell
    viewpoint: tuple         # odom (x, y): a cell in the group the robot can stand on
    size: int                # number of cells: a stand-in for information gain


def frontier_mask(grid):
    """Boolean grid.shape: free cells with an unknown cell directly beside them."""
    free, unknown = grid.free(), grid.unknown()
    beside = np.zeros_like(unknown)
    beside[1:, :] |= unknown[:-1, :]
    beside[:-1, :] |= unknown[1:, :]
    beside[:, 1:] |= unknown[:, :-1]
    beside[:, :-1] |= unknown[:, 1:]
    return free & beside


def find_frontiers(grid, min_size=4, clearance=0.17):
    """Groups of touching frontier cells, largest first.

    min_size: drop groups smaller than this many cells (scan speckle).
    clearance: m from walls the viewpoint must keep (the A* grown-wall width).
        A group with no cell that far from walls is a gap too narrow to drive
        to; it is kept, with its viewpoint at its least-cramped cell.
    """
    mask = frontier_mask(grid)
    rows, cols = mask.shape
    if not mask.any():
        return []
    dist = distance_field(grid, max_dist=clearance + 0.5)
    seen = np.zeros_like(mask)
    out = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        group = []
        queue = deque([(r0, c0)])
        while queue:
            r, c = queue.popleft()
            group.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        queue.append((nr, nc))
        if len(group) < min_size:
            continue
        cells = np.array(group, dtype=int)
        mean_rc = cells.mean(axis=0)
        d = dist[cells[:, 0], cells[:, 1]]
        roomy = d > clearance
        pick = cells[roomy] if roomy.any() else cells[d == d.max()]
        best = pick[np.argmin(((pick - mean_rc) ** 2).sum(axis=1))]
        cx, cy = grid.to_xy(mean_rc)
        vx, vy = grid.to_xy(best)
        out.append(Frontier(cells, (float(cx), float(cy)), (float(vx), float(vy)), len(group)))
    out.sort(key=lambda f: -f.size)
    return out
