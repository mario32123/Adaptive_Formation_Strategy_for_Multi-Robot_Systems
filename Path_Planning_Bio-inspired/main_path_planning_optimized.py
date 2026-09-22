
"""
main_PP_optimized.py

Optimized / refactored main runner for Path Planning (PP) experiments
preserving the original imports and external calls.

Author: Mario Andrés Pastrana Triana (original)
Project: EVA/MARIA - University of Brasília (FGA)
Version: 0.1.0

Notes:
- Keeps the same external dependencies and object creation:
    PA.PSO, SW.Swarm_Controller, sc.Scenary, sc.select_scene_class, hn.Histograma_Neighbor
- Writes the same CSV columns as the original script.
- Adds typing, clearer structure, error handling, and faster path-length computation.
"""

from __future__ import annotations
import csv
import math
import os
import statistics
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

# ---- Preserve original imports (external project modules) ----
import Libraries.Bioinspired_Algorithm as PA        # ctf = PA.PSO()
import Libraries.Scenery as sc                      # sc_object, sc_object_select_scene
import Libraries.Histograma_Neighbor_optimization as hn           # object_hn.best_neighbor(...)

Point = Tuple[float, float]


# -------------------------
# Utilities
# -------------------------
def compute_path_length(xs: Sequence[float], ys: Sequence[float]) -> float:
    """
    Fast and numerically-stable path length using hypot on consecutive points.
    Raises:
        ValueError: if xs and ys lengths mismatch or size < 2.
    """
    if len(xs) != len(ys):
        raise ValueError("Vectors x and y must have the same length")
    if len(xs) < 2:
        return 0.0

    # Use math.hypot for stability and readability
    total = 0.0
    x_prev, y_prev = xs[0], ys[0]
    for x, y in zip(xs[1:], ys[1:]):
        total += math.hypot(x - x_prev, y - y_prev)
        x_prev, y_prev = x, y
    return total


@dataclass
class ExperimentConfig:
    # Scenario / algorithm
    select_scene: str = "scenario_compared_8"
    algorithm_pp: str = "CPO"  # e.g., "CPO", "PSO", ...

    # Search-space for leader
    xMax_leader: float = 0.4
    xMin_leader: float = -0.4

    # Initial positions
    x_init: Tuple[float, float, float] = (1.0, 1.5, 3.0)
    y_init: Tuple[float, float, float] = (1.5, 1.5, 35.0)

    # Runner options
    number_experiments: int = 32
    select_function: str = "COMPARE"  # "COMPARE" or "PP"
    print_pp: int = 0                 # render scene (if supported externally)
    max_valid_length: float = 150.0   # reject outliers > this length

    # Output
    csv_prefix: str = "Path_Planning"


def run_experiments(cfg: ExperimentConfig) -> None:
    """
    Executes multiple PP experiments and writes results to CSV.
    Preserves original behavior as much as possible while improving robustness.
    """

    # --- Instantiate external objects (same as original) ---
    ctf = PA.PSO()  # kept to preserve original side-effects if any
    sc_object = sc.Scenary()
    sc_object_select_scene = sc.select_scene_class()
    object_hn = hn.Histograma_Neighbor()

    # --- Starting points (leader)
    x_init_aux = [cfg.x_init[-1]]
    y_init_aux = [cfg.y_init[-1]]

    # --- Scene setup: end points and obstacles/machines ---
    x_end, y_end, square_value_x, square_value_y = sc_object_select_scene.select_ends_square(cfg.select_scene)

    # --- CSV setup ---
    folder = "results_bio_inspired_path_planning"
    os.makedirs(folder, exist_ok=True)
    csv_name = os.path.join(
        folder,
        f"{cfg.csv_prefix}_{cfg.algorithm_pp}_{cfg.select_scene}.csv"
    )

    header = [
        f"X_path{cfg.algorithm_pp}",
        f"Y_path{cfg.algorithm_pp}",
        f"Time_{cfg.algorithm_pp}",
        f"len_{cfg.algorithm_pp}",
        f"len_min__exp{cfg.algorithm_pp}",
        f"Experiment{cfg.algorithm_pp}",
    ]

    # --- Accumulators / stats ---
    sum_time = 0.0
    sum_length = 0.0
    lengths: List[float] = []
    best_length = float("inf")
    best_exp_idx = -1

    exp_idx = 0   # successful experiments counter (rows written)
    trials = 0    # total attempts (may include rejected runs)

    with open(csv_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        # We loop until we have written the requested number of valid experiments
        while exp_idx < cfg.number_experiments:
            trials += 1
            t0 = time.perf_counter()
            try:
                x_best, y_best, _, _ = object_hn.best_neighbor(
                    x_init_aux,
                    y_init_aux,
                    x_end, y_end,
                    square_value_x, square_value_y,
                    0,
                    cfg.algorithm_pp,
                    cfg.xMax_leader, cfg.xMin_leader,
                    cfg.select_function,
                    cfg.select_scene,
                )
            except Exception as e:
                # If the external function fails, skip this trial gracefully.
                # You may want to log e with logging for diagnosis.
                continue

            dt = time.perf_counter() - t0

            try:
                length = compute_path_length(x_best, y_best)
            except ValueError:
                # Invalid path; skip
                continue

            # Optional rendering of the scene (same as original behavior)
            if cfg.print_pp == 1:
                try:
                    square_value_x, square_value_y = sc_object_select_scene.select_scene(
                        cfg.select_scene, x_best, y_best
                    )
                except Exception:
                    pass  # ignore rendering failures

            # Filter out implausible/failed results
            if length > cfg.max_valid_length:
                continue

            # Update stats
            exp_idx += 1
            print(f'Experiments = {exp_idx}')
            sum_time += dt
            sum_length += length
            lengths.append(length)
            if length < best_length:
                best_length = length
                best_exp_idx = exp_idx - 1  # zero-based index

            # Write row
            writer.writerow([x_best, y_best, dt, length, best_exp_idx, exp_idx - 1])

    # --- Final statistics ---
    time_avg = sum_time / cfg.number_experiments if cfg.number_experiments else float("nan")
    length_avg = sum_length / cfg.number_experiments if cfg.number_experiments else float("nan")
    std_dev = statistics.stdev(lengths) if len(lengths) >= 2 else 0.0

    print(f"Average time   = {time_avg:.6f} s")
    print(f"Average length = {length_avg:.6f}")
    print(f"Minimum path   = {best_length:.6f} (experiment {best_exp_idx})")
    print(f"STD (lengths)  = {std_dev:.6f}")
    print(f"CSV saved to   = {csv_name}")
    print(f"Trials attempted (including rejects) = {trials}")


if __name__ == "__main__":
    # Configurable parameters (same as original, but structured)
    # scenaro_used                          ==> Scenario selection (same as original)
    # bio_inspired_algorithm_path_planning  ==> Algorithm selection (PSO, MFO, CPO and MESSI)
    # space_search                          ==> Search space for leader (same as original in meters)
    # number_experiments                    ==> Number of valid experiments to run (same as original)

    scenario_used = "scenario_compared_8"  
    bio_inspired_algorithm_path_planning = "PSO"  
    space_search = 0.4                    
    number_experiments = 32

    if scenario_used == "scenario_compared_1":
        x_init_a=(1.0, 1.5, 3.0)        # scenario-specific note kept
        y_init_a=(1.5, 1.5, 35.0)       # scenario-specific note kept
    
    elif scenario_used == "scenario_compared_5":
        x_init_a=(1.0, 1.5, 0.5)        # scenario-specific note kept
        y_init_a=(1.5, 1.5, 19.5)       # scenario-specific note kept

    elif scenario_used == "scenario_compared_6":
        x_init_a=(1.0, 1.5, 0.5)        # scenario-specific note kept
        y_init_a=(1.5, 1.5, 29.5)       # scenario-specific note kept

    elif scenario_used == "scenario_compared_7":
        x_init_a=(1.0, 1.5, 0.5)        # scenario-specific note kept
        y_init_a=(1.5, 1.5, 19.5)       # scenario-specific note kept

    elif scenario_used == "scenario_compared_8":
        x_init_a=(1.0, 1.5, 0.5)        # scenario-specific note kept
        y_init_a=(1.5, 1.5, 19.5)       # scenario-specific note kept


    cfg = ExperimentConfig(
        select_scene=scenario_used,
        algorithm_pp=bio_inspired_algorithm_path_planning,
        xMax_leader=space_search,
        xMin_leader=-space_search,
        x_init=x_init_a,        # scenario-specific note kept
        y_init=y_init_a,       # scenario-specific note kept
        number_experiments=number_experiments,
        select_function="COMPARE",
        print_pp=0,
        max_valid_length=150.0,
        csv_prefix="Path_Planning",
    )
    run_experiments(cfg)
