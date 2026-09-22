"""
Histogram_Neighbor_optimized.py

Rewrite and speed-up of the path post-processing
obtenidos por algoritmos bioinspirados (PSO/MFO/CPO/MESSI).

It keeps the original public API
- class Histogram_Neighbor
  - best_value_bioinspired_histogram(x_position, y_position)
  - best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y,
                  flag, AU, xMax_leader, xMin_leader, select_function, select_scene)

Mejoras:
- Robust histogram with NumPy, with no assumption on the order of the points.
- Neighbor search over indices, without .index on floats.
- Adaptive window with safe bounds.
- Density threshold normalized by the length of the route.
- Parameters exposed through a dataclass.
- Logging en vez de prints; docstrings y type hints.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Import the bioinspired algorithms as the project uses them
# (ajusta el import si tu estructura cambia)
from Libraries.Bioinspired_Algorithm import PSO, MFO, CPO, MESSI

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


# ----------------------------
# Settings of the refiner
# ----------------------------
@dataclass
class NeighborRefineConfig:
    # bin size of the histogram, in map units
    delta: float = 1.0

    # initial, largest and smallest window to jump backwards
    window_init: int = 3
    window_max: int = 6
    window_min: int = 2

    # largest number of adaptive refinement rounds
    max_refinements: int = 5

    # normalized density threshold, max(count_x, count_y) / len(path)
    # above this value the window grows and the path is refined again
    density_threshold: float = 0.6

    # numerical guard
    eps: float = 1e-12


class Histogram_Neighbor:
    """
    Takes a base route, from PSO, MFO, CPO or MESSI, and refines it
    with a backward neighborhood window and a density criterion
    (histograma) para reducir zig-zags o points redundantes.
    """

    def __init__(self, cfg: NeighborRefineConfig | None = None):
        self.cfg = cfg or NeighborRefineConfig()

    # -------------------------------
    # Histograma robusto con NumPy
    # -------------------------------
    def best_value_bioinspired_histogram(
        self, x_position: List[float], y_position: List[float]
    ) -> Tuple[int, int]:
        """
        Largest count per bin, delta, along X and Y.
        No asume order; usa numpy.histogram.

        Returns:
            (max_count_x, max_count_y)
        """
        if len(x_position) == 0:
            return 0, 0

        delta = max(self.cfg.delta, self.cfg.eps)

        # Rango seguro de bins
        x_arr = np.asarray(x_position, dtype=float)
        y_arr = np.asarray(y_position, dtype=float)

        x_min, x_max = np.min(x_arr), np.max(x_arr)
        y_min, y_max = np.min(y_arr), np.max(y_arr)

        # At least one bin
        x_bins = np.arange(x_min, x_max + delta + self.cfg.eps, delta)
        y_bins = np.arange(y_min, y_max + delta + self.cfg.eps, delta)

        hist_x, _ = np.histogram(x_arr, bins=x_bins)
        hist_y, _ = np.histogram(y_arr, bins=y_bins)

        return int(hist_x.max(initial=0)), int(hist_y.max(initial=0))

    # -----------------------------------------------
    # Best neighbor search and refinement
    # -----------------------------------------------
    def best_neighbor(
        self,
        x_init_aux: List[float],
        y_init_aux: List[float],
        x_end: float,
        y_end: float,
        square_value_x,  # PP, x intervals of the obstacles; COMPARE, polygons in x
        square_value_y,  # PP, y intervals of the obstacles; COMPARE, unused
        _flag: int,
        AU: str,                 # 'PSO' | 'MFO' | 'CPO' | 'MESSI'
        xMax_leader: float,
        xMin_leader: float,
        select_function: str,    # 'PP' | 'COMPARE'
        select_scene: str,       # unused here, kept for compatibility
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        """
        Runs the bioinspired algorithm to get a base route, and refines it.

        Returns:
            x_best_neighbor, y_best_neighbor, x_bio, y_bio
            - (x_best_neighbor, y_best_neighbor): route refinado (adelgazado)
            - (x_bio, y_bio), the raw route of the optimizer, before refinement
        """

        # -------------------------
        # 1) Ejecutar optimizer
        # -------------------------
        x0 = float(x_init_aux[-1])
        y0 = float(y_init_aux[-1])

        if AU.upper() == "PSO":
            alg = PSO()
            x_bio, y_bio = alg.PSO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "MFO":
            alg = MFO()
            # En MFO, la firma usa ub/lb (upper/lower bounds)
            x_bio, y_bio = alg.MFO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "CPO":
            alg = CPO()
            x_bio, y_bio = alg.CPO_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        elif AU.upper() == "MESSI":
            alg = MESSI()
            x_bio, y_bio = alg.GOAT_PP(
                x0, y0, x_end, y_end,
                square_value_x, square_value_y,
                xMax_leader, xMin_leader,
                select_function,
            )
        else:
            raise ValueError(f"Algoritmo desconocido: {AU!r}")

        # Arrays, to work with indices
        x_bio_arr = np.asarray(x_bio, dtype=float)
        y_bio_arr = np.asarray(y_bio, dtype=float)

        if len(x_bio_arr) != len(y_bio_arr) or len(x_bio_arr) < 2:
            # Trivial or invalid route, returned as it is
            logger.warning("The bioinspired route is too short, it is returned unrefined.")
            return x_bio, y_bio, x_bio, y_bio

        # -----------------------------------------------
        # 2) Refinement by window and nearest neighbor
        # -----------------------------------------------
        cfg = self.cfg

        def refine_once(window: int) -> Tuple[np.ndarray, np.ndarray]:
            """
            Takes the base route and thins it, walking from the end
            back to the start over the window, and taking the
            neighbor whose distance to the current point is smallest.
            """
            n = len(x_bio_arr)
            # seguridad de ventana
            window_eff = max(cfg.window_min, min(window, cfg.window_max))

            indices_ref = [n - 1]  # start at the last point, the goal
            cur_idx = n - 1

            while cur_idx > 0:
                # candidates: [cur_idx - window_eff, cur_idx - 1]
                lo = max(0, cur_idx - window_eff)
                hi = cur_idx - 1
                if lo > hi:
                    # No candidates, step back one for safety
                    next_idx = cur_idx - 1
                else:
                    # take the index with the smallest Euclidean distance to the current point
                    dx = x_bio_arr[lo:cur_idx] - x_bio_arr[cur_idx]
                    dy = y_bio_arr[lo:cur_idx] - y_bio_arr[cur_idx]
                    d = np.hypot(dx, dy)
                    rel = int(np.argmin(d))
                    next_idx = lo + rel

                # Evitar bucles
                if next_idx >= cur_idx:
                    next_idx = cur_idx - 1

                indices_ref.append(next_idx)
                cur_idx = next_idx

            # reconstruir route en order origin→goal
            indices_ref = indices_ref[::-1]
            return x_bio_arr[indices_ref], y_bio_arr[indices_ref]

        # -----------------------------------------------
        # 3) Criterio por densidad (histograma normalizado)
        #    – si densidad > threshold, aumenta ventana y reintenta
        # -----------------------------------------------
        window = cfg.window_init
        best_x_ref, best_y_ref = refine_once(window)

        for _ in range(cfg.max_refinements):
            # densidad normalized
            max_hx, max_hy = self.best_value_bioinspired_histogram(best_x_ref.tolist(), best_y_ref.tolist())
            density = max(max_hx, max_hy) / max(len(best_x_ref), 1)

            if density <= cfg.density_threshold:
                # route suficientemente “limpio”
                break

            # grow the window, up to its largest value, and refine again
            window = min(window + 1, cfg.window_max)
            best_x_ref, best_y_ref = refine_once(window)

            # no progress left, a length of 2 cannot be thinned further
            if len(best_x_ref) <= 2:
                break

        # -----------------------------------------------
        # 4) Devolver route refinado + route base
        # -----------------------------------------------
        return best_x_ref.tolist(), best_y_ref.tolist(), x_bio_arr.tolist(), y_bio_arr.tolist()
