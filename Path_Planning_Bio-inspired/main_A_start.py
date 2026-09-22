# astar_plot.py
# Ejecuta: python astar_plot.py

from typing import Callable, Iterable, Dict, Hashable, List, Tuple, Optional
import heapq, math
import numpy as np
import matplotlib.pyplot as plt

T = Hashable

# ---------------------------
# A* genérico
# ---------------------------
def astar(
    start: T,
    goal: T,
    neighbors_fn: Callable[[T], Iterable[T]],
    h_fn: Callable[[T, T], float],
    cost_fn: Callable[[T, T], float] = lambda a, b: 1.0,
) -> Optional[List[T]]:
    open_heap: List[Tuple[float, int, T]] = []
    tie = 0
    heapq.heappush(open_heap, (0.0, tie, start))
    came_from: Dict[T, T] = {}
    g_score: Dict[T, float] = {start: 0.0}
    open_set = {start}

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        open_set.discard(current)

        if current == goal:
            # reconstruye camino
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path))

        for nb in neighbors_fn(current):
            tentative = g_score[current] + cost_fn(current, nb)
            if tentative < g_score.get(nb, math.inf):
                came_from[nb] = current
                g_score[nb] = tentative
                f = tentative + h_fn(nb, goal)
                if nb not in open_set:
                    tie += 1
                    heapq.heappush(open_heap, (f, tie, nb))
                    open_set.add(nb)
    return None  # no path

# ---------------------------
# Utilidades de grilla
# ---------------------------
DIR4 = ((1,0),(-1,0),(0,1),(0,-1))
DIR8 = DIR4 + ((1,1),(1,-1),(-1,1),(-1,-1))

def neighbors_grid(grid, diag=False, forbid_diagonal_cut=True):
    moves = DIR8 if diag else DIR4
    rows, cols = len(grid), len(grid[0])

    def _nbrs(p):
        r, c = p
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == 1:  # 1 = obstáculo
                continue
            if diag and (dr != 0 and dc != 0) and forbid_diagonal_cut:
                # evita “cortar esquinas” entre dos muros
                if not (grid[r+dr][c] == 0 and grid[r][c+dc] == 0):
                    continue
            yield (nr, nc)
    return _nbrs

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def octile(a, b):
    dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
    d = min(dx, dy)
    s = max(dx, dy) - d
    return d*math.sqrt(2) + s*1.0

def grid_cost(a, b):
    return math.sqrt(2) if (a[0] != b[0] and a[1] != b[1]) else 1.0

# ---------------------------
# MAIN: calcula y dibuja
# ---------------------------
if __name__ == "__main__":
    # 0 = libre, 1 = obstáculo
    grid = [
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 1],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0],
    ]

    start = (0, 0)
    goal  = (4, 0)

    # 8 direcciones (recomendado): usa heurística octile y costo con diagonales
    nbrs = neighbors_grid(grid, diag=True, forbid_diagonal_cut=True)
    path = astar(start, goal, neighbors_fn=nbrs, h_fn=octile, cost_fn=grid_cost)

    print("Path:", path)

    # --- Figura ---
    arr = np.array(grid)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(arr, interpolation="none")  # 1=obstáculo, 0=libre
    ax.set_title("A* Path on Grid")
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")
    ax.set_xticks(range(arr.shape[1]))
    ax.set_yticks(range(arr.shape[0]))

    if path:
        xs = [c for r, c in path]
        ys = [r for r, c in path]
        ax.plot(xs, ys, marker="o", linewidth=2, label="Path")
        ax.scatter([start[1]], [start[0]], marker="s", s=120, label="Start")
        ax.scatter([goal[1]],  [goal[0]],  marker="*", s=160, label="Goal")
        ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig("astar_path.png", dpi=200)  # guarda en el mismo directorio
    plt.show()
