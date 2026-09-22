"""
@file Formation_Metrics.py
@brief Formation-quality metrics measured from the ACTUAL robot positions.

Why this module exists
----------------------
The error reported so far was the difference between the "ideal" position written
by the controller and the measured one. Because the ideal position is rebuilt on
every step as `measured + step`, and the step is bounded by the optimizer search
space (STEP_MAX_FOLLOWER_M = 0.4 m), that difference can never exceed 0.4 m for a
follower: it measures the size of the command, not the quality of the formation.

The metrics here are computed only from measured positions and from the formation
that was active at that instant, so they have no artificial ceiling.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import math
import os


### Nominal neighbour spacing used to build the formation offsets ###

DISTANCE_FORMATION_M = 0.3

### A link counts as "in formation" when its error stays below this fraction of  ###
### the desired distance. 0.20 = 20 %, i.e. 6 cm for a 30 cm nominal spacing.    ###

TOLERANCE_RELATIVE = 0.20


def signs_formation(signal_formation):
    """"
    Sign applied to the X and to the Y offsets of a formation.

    signal_formation used to be a single +1 / -1 for both axes. It is now normally a
    pair (sign along X, sign along Y), chosen from the sense in which the leader route
    advances along each axis; a plain integer still means the same sign on both.

    Arguments:

        signal_formation (Integer or Tuple) = +1 / -1, or (sx, sy)

    Return:

        (Integer, Integer) = sign of the X offsets, sign of the Y offsets
    """""
    if isinstance(signal_formation, (tuple, list)):
        return int(signal_formation[0]), int(signal_formation[1])

    return int(signal_formation), int(signal_formation)


def offsets_formation(type_formation, n_robots, signal_formation, value=DISTANCE_FORMATION_M):
    """"
    Desired displacement of every robot with respect to its neighbour.

    Mirrors the offset construction inside Swarm_Controller_Bioinspired so that the
    metrics use exactly the same geometry the controller is aiming at.

    Arguments:

        type_formation   (String)  = 'n-gone', 'Line_x' or 'Line_y'
        n_robots         (Integer) = number of robots in the swarm
        signal_formation (Integer or Tuple) = +1 / -1, or (sx, sy) per axis
        value            (Float)   = nominal neighbour spacing (m)

    Return:

        (List Float, List Float) = per-robot offsets along X and Y. The last entry
                                   is always (0, 0): it belongs to the leader.
    """""
    optimum_x_aux = []
    optimum_y_aux = []
    invert = 1
    sign_x, sign_y = signs_formation(signal_formation)

    if type_formation == "n-gone":

        ### Alternating zigzag for every swarm size, as the controller builds it.
        ### With three robots it is the isosceles triangle; with more robots the
        ### depth stays at one spacing and only the extent along the route grows.

        for _ in range(n_robots - 1):
            if invert == 1:
                optimum_x_aux.append(value * sign_x)
                optimum_y_aux.append(-value * sign_y)
            else:
                optimum_x_aux.append(value * sign_x)
                optimum_y_aux.append(value * sign_y)
            invert = invert * (-1)

    elif type_formation == "Line_x":

        for _ in range(n_robots - 1):
            optimum_x_aux.append(value * sign_x)
            optimum_y_aux.append(0)

    elif type_formation == "Line_y":

        for _ in range(n_robots - 1):
            optimum_x_aux.append(0)
            optimum_y_aux.append(value * sign_y)

    else:

        for _ in range(n_robots - 1):
            optimum_x_aux.append(0)
            optimum_y_aux.append(0)

    ### The leader has no offset: it follows the planned path ###

    optimum_x_aux.append(0)
    optimum_y_aux.append(0)

    return optimum_x_aux, optimum_y_aux


def distance_desired(type_formation, k, n_robots, signal_formation):
    """"
    Euclidean distance robot k should keep from its neighbour k+1.

    Note that it is NOT always the nominal spacing: in 'n-gone' the offset has two
    non-zero components, so the desired distance is sqrt(0.3^2 + 0.3^2) = 0.424 m.

    Return:

        (Float) = desired neighbour distance in metres
    """""
    ox, oy = offsets_formation(type_formation, n_robots, signal_formation)

    return math.hypot(ox[k], oy[k])


class RecordFormation:
    """"
    Accumulates formation-quality samples along a run and writes them to CSV.

    One sample per control step and per follower-neighbour link.
    """""

    def __init__(self, n_robots, tolerance=TOLERANCE_RELATIVE):

        self.n_robots = n_robots
        self.tolerance = tolerance
        self.samples = []

        ### Clearance to the nearest obstacle, kept apart from the formation
        ### samples: the obstacle term trades formation quality for room, and
        ### that trade cannot be judged while only one of the two is measured.

        self.clearances = []

    def record(self, stage, step, x_real, y_real, type_formation, signal_formation, phase="formacion",
                  names=None):
        """"
        Stores one sample.

        Arguments:

            etapa            (Integer)    = stage index, 1-based
            paso             (Integer)    = control step inside the stage
            x_real, y_real   (List Float) = MEASURED positions of every robot
            type_formation   (String)     = formation active at this instant
            signal_formation (Integer)    = +1 / -1
            fase             (String)     = 'formacion' or 'inspection'
            names          (List String)= robot names for the link labels; None keeps R0-R1
        """""
        for k in range(len(x_real) - 1):

            d_real = math.hypot(x_real[k + 1] - x_real[k], y_real[k + 1] - y_real[k])
            ### The chain measured now, which is smaller than the swarm while a
            ### free agent has not joined it ###

            d_ideal = distance_desired(type_formation, k, len(x_real), signal_formation)

            error = abs(d_real - d_ideal)
            error_rel = error / d_ideal if d_ideal > 0 else float('nan')

            self.samples.append({
                "etapa": stage,
                "paso": step,
                "fase": phase,
                "enlace": f"{names[k]}-{names[k + 1]}" if names else f"R{k}-R{k + 1}",
                "formacion": type_formation,
                "signal": signal_formation,
                "d_real": round(d_real, 5),
                "d_ideal": round(d_ideal, 5),
                "error": round(error, 5),
                "error_relativo": round(error_rel, 5),
                "en_tolerancia": int(error_rel <= self.tolerance),
            })

    def summary(self):
        """"
        Aggregate figures over everything recorded so far.

        Return:

            (Dict) = summary statistics, or an empty dict when nothing was recorded
        """""
        if not self.samples:
            return {}

        errors = [m["error"] for m in self.samples]
        relative = [m["error_relativo"] for m in self.samples]
        inside = sum(m["en_tolerancia"] for m in self.samples)

        return {
            "muestras": len(self.samples),
            "error_medio_m": sum(errors) / len(errors),
            "error_max_m": max(errors),
            "error_rms_m": math.sqrt(sum(e * e for e in errors) / len(errors)),
            "error_relativo_medio": sum(relative) / len(relative),
            "cohesion_pct": 100.0 * inside / len(self.samples),
            "tolerancia": self.tolerance,
        }

    def record_clearance(self, stage, step, robot, readings_ir):
        """"
        Stores the free distance in front of one robot at this step.

        Arguments:

            etapa       (Integer)    = stage being processed
            paso        (Integer)    = control step inside the stage
            robot       (Integer)    = index of the robot
            readings_ir (List Float) = per-sensor distance, None where nothing is
                                       within range

        Return:

            none
        """""
        detected = [d for d in readings_ir if d is not None]

        ### Nothing in range is recorded as such rather than as a number, so the
        ### summary can separate "clear" from "close" instead of averaging them.

        self.clearances.append({
            "etapa": stage,
            "paso": step,
            "robot": robot,
            "holgura_min": min(detected) if detected else None,
            "sensores_activos": len(detected),
        })

    def summary_clearance(self):
        """"
        Aggregate clearance figures.

        Return:

            (Dict) = summary, or an empty dict when nothing was recorded
        """""
        if not self.clearances:
            return {}

        nearest = [h["holgura_min"] for h in self.clearances
                    if h["holgura_min"] is not None]

        return {
            "muestras": len(self.clearances),
            "con_obstaculo_pct": 100.0 * len(nearest) / len(self.clearances),
            "holgura_min_m": min(nearest) if nearest else None,
            "holgura_media_m": (sum(nearest) / len(nearest)) if nearest else None,
        }

    def export(self, path):
        """"
        Writes every sample to a CSV file, creating the folder if needed.

        Return:

            (String) = path written, or None when there was nothing to write
        """""
        if not self.samples:
            return None

        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        with open(path, mode='w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.samples[0].keys()))
            writer.writeheader()
            writer.writerows(self.samples)

        ### Clearance goes to a companion file, one row per robot and step ###

        if self.clearances:

            root, extension = os.path.splitext(path)
            path_clearance = f"{root}_holgura{extension}"

            with open(path_clearance, mode='w', newline='') as fh:
                writer = csv.DictWriter(
                    fh, fieldnames=list(self.clearances[0].keys()))
                writer.writeheader()
                writer.writerows(self.clearances)

        return path

    def print_out_summary(self):
        """Prints the aggregate figures in a readable block."""

        r = self.summary()

        if not r:
            print("No formation samples recorded.", flush=True)
            return

        print("", flush=True)
        print("=" * 62, flush=True)
        print("FORMATION ERROR (measured between robots, no artificial ceiling)", flush=True)
        print("=" * 62, flush=True)
        print(f"  samples             : {r['muestras']}", flush=True)
        print(f"  mean error          : {r['error_medio_m']:.4f} m", flush=True)
        print(f"  max error           : {r['error_max_m']:.4f} m", flush=True)
        print(f"  RMS error           : {r['error_rms_m']:.4f} m", flush=True)
        print(f"  mean relative error : {100 * r['error_relativo_medio']:.1f} %", flush=True)
        print(f"  cohesion            : {r['cohesion_pct']:.1f} % of samples "
              f"within +-{100 * r['tolerancia']:.0f} %", flush=True)
        print("=" * 62, flush=True)

        ### Clearance, so the safety side of the trade is visible next to the
        ### formation side instead of being argued for without a number.

        h = self.summary_clearance()

        if h:
            print("", flush=True)
            print("=" * 62, flush=True)
            print("OBSTACLE CLEARANCE (infrared, teammates excluded)", flush=True)
            print("=" * 62, flush=True)
            print(f"  samples             : {h['muestras']}", flush=True)
            print(f"  steps with obstacle : {h['con_obstaculo_pct']:.1f} %", flush=True)

            if h['holgura_min_m'] is not None:
                print(f"  min clearance       : {h['holgura_min_m']:.4f} m", flush=True)
                print(f"  mean clearance      : {h['holgura_media_m']:.4f} m", flush=True)
            else:
                print("  no obstacle within range during the whole run",
                      flush=True)

            print("=" * 62, flush=True)
