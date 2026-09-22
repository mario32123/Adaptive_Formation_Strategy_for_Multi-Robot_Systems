# -*- coding: utf-8 -*-
"""
Sensor, localisation and actuation noise for the simulation campaign.

The campaign reported so far assumes noiseless sensing and instantaneous
communication. This module degrades the three quantities the swarm actually
reads, so that the same runs can be repeated under realistic perception and
the two campaigns compared.

    SWARM_RUIDO=1              turns the noise on (default off)
    SWARM_RUIDO_SEMILLA=<int>  seeds the noise stream (default 0)

The noise NEVER reaches the recorded metrics. What is degraded is what the
controller believes; the trajectories, the formation error, the clearances and
the contacts keep being measured on the true poses read from CoppeliaSim.
Anything else would measure the noise we just invented rather than the
degradation of the control.

The stream is a Random of its own, never the global one, so that switching the
noise on does not shift the sequence PSO consumes. A run with noise and its
noiseless twin therefore differ only in the noise.

Default magnitudes, all one-sigma of a zero-mean Gaussian:

    infrared      0.01 m plus 2 % of the reading  (typical of a real ring)
    position      0.01 m per axis                 (indoor positioning system)
    heading       1 deg                           (idem)
    wheel speed   0.17 rad/s                      (see the note below)

MIND THE UNITS. Positions and infrared readings arrive from CoppeliaSim in
metres and the heading in radians, but the EVA model is described in
centimetres and the wheel command is an angular speed: with a wheel radius of
2.2 cm and a nominal forward speed of 5 cm/s, the wheels turn at 2.27 rad/s.
Lee (2025) perturbs the commanded speed of a TurtleBot3 with 0.015 m/s, which
is 7.5 % of its nominal 0.2 m/s. The same proportion on this platform is
0.17 rad/s, which is the default here. Taking the 0.015 as an absolute value
would be 0.66 % of the nominal speed, so almost no noise at all, and converting
it to cm/s would be 30 %, far more than the work it comes from applies.

Each one can be overridden from the environment, in the unit of its own
quantity, which is what a sensitivity sweep would need.
"""

import math
import os
import random


def _bandera(nombre, defecto="0"):
    return os.environ.get(nombre, defecto).strip().lower() not in ("", "0", "no", "false")


def _valor(nombre, defecto):
    try:
        return float(os.environ.get(nombre, defecto))
    except (TypeError, ValueError):
        return float(defecto)


ACTIVO = _bandera("SWARM_RUIDO")

SEMILLA = int(_valor("SWARM_RUIDO_SEMILLA", 0))

SIGMA_IR_M = _valor("SWARM_RUIDO_IR_M", 0.01)
FRACCION_IR = _valor("SWARM_RUIDO_IR_FRAC", 0.02)
SIGMA_POSICION_M = _valor("SWARM_RUIDO_POS_M", 0.01)
SIGMA_RUMBO_RAD = _valor("SWARM_RUIDO_RUMBO_RAD", math.radians(1.0))
### Angular speed of the wheel, NOT m/s. See the note on units above.

SIGMA_RUEDA_RADS = _valor("SWARM_RUIDO_RUEDA_RADS", 0.17)

### A stream of its own. Touching random.random() here would change every draw
### PSO makes afterwards, and the run would no longer be the twin of its
### noiseless version.

_azar = random.Random(SEMILLA)


def descripcion():
    """One line for the run log."""

    if not ACTIVO:
        return "noise off"

    return ("noise on (seed %d): infrared %.3f m + %.1f %%, position %.3f m, "
            "heading %.2f deg, wheel %.3f rad/s"
            % (SEMILLA, SIGMA_IR_M, 100.0 * FRACCION_IR, SIGMA_POSICION_M,
               math.degrees(SIGMA_RUMBO_RAD), SIGMA_RUEDA_RADS))


def posicion(x, y):
    """The position the system believes it measured."""

    if not ACTIVO:
        return x, y

    return (x + _azar.gauss(0.0, SIGMA_POSICION_M),
            y + _azar.gauss(0.0, SIGMA_POSICION_M))


def rumbo(theta):
    """The heading the system believes it measured."""

    if not ACTIVO:
        return theta

    return theta + _azar.gauss(0.0, SIGMA_RUMBO_RAD)


def distancia(d):
    """One infrared reading. None means nothing in range, and stays None."""

    if not ACTIVO or d is None:
        return d

    ruidosa = d + _azar.gauss(0.0, SIGMA_IR_M + FRACCION_IR * abs(d))

    ### A range finder never reports a negative distance.

    return max(0.0, ruidosa)


def distancias(lecturas):
    """The whole infrared ring, preserving the None of the sensors out of range."""

    if not ACTIVO or lecturas is None:
        return lecturas

    return [distancia(d) for d in lecturas]


def rueda(v):
    """The angular speed the wheel actually receives, in rad/s."""

    if not ACTIVO:
        return v

    return v + _azar.gauss(0.0, SIGMA_RUEDA_RADS)
