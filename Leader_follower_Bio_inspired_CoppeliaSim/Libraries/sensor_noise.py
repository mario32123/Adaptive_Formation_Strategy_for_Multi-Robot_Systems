# -*- coding: utf-8 -*-
"""
Sensor, localization and actuation noise for the simulation campaign.

The campaign reported so far assumes noiseless sensing and instantaneous
communication. This module degrades the three quantities the swarm actually
reads, so that the same runs can be repeated under realistic perception and
the two campaigns compared.

    SWARM_NOISE=1              turns the noise on (default off)
    SWARM_NOISE_SEED=<int>  seeds the noise stream (default 0)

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


def _flag(name, default="0"):
    return os.environ.get(name, default).strip().lower() not in ("", "0", "no", "false")


def _value(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


ACTIVE = _flag("SWARM_NOISE")

SEED = int(_value("SWARM_NOISE_SEED", 0))

SIGMA_IR_M = _value("SWARM_NOISE_IR_M", 0.01)
FRACTION_IR = _value("SWARM_NOISE_IR_FRAC", 0.02)
SIGMA_POSITION_M = _value("SWARM_NOISE_POS_M", 0.01)
SIGMA_HEADING_RAD = _value("SWARM_NOISE_HEADING_RAD", math.radians(1.0))
### Angular speed of the wheel, NOT m/s. See the note on units above.

SIGMA_WHEEL_RADS = _value("SWARM_NOISE_WHEEL_RADS", 0.17)

### A stream of its own. Touching random.random() here would change every draw
### PSO makes afterwards, and the run would no longer be the twin of its
### noiseless version.

_chance = random.Random(SEED)


def description():
    """One line for the run log."""

    if not ACTIVE:
        return "noise off"

    return ("noise on (seed %d): infrared %.3f m + %.1f %%, position %.3f m, "
            "heading %.2f deg, wheel %.3f rad/s"
            % (SEED, SIGMA_IR_M, 100.0 * FRACTION_IR, SIGMA_POSITION_M,
               math.degrees(SIGMA_HEADING_RAD), SIGMA_WHEEL_RADS))


def position(x, y):
    """The position the system believes it measured."""

    if not ACTIVE:
        return x, y

    return (x + _chance.gauss(0.0, SIGMA_POSITION_M),
            y + _chance.gauss(0.0, SIGMA_POSITION_M))


def heading(theta):
    """The heading the system believes it measured."""

    if not ACTIVE:
        return theta

    return theta + _chance.gauss(0.0, SIGMA_HEADING_RAD)


def distance(d):
    """One infrared reading. None means nothing in range, and stays None."""

    if not ACTIVE or d is None:
        return d

    noisy = d + _chance.gauss(0.0, SIGMA_IR_M + FRACTION_IR * abs(d))

    ### A range finder never reports a negative distance.

    return max(0.0, noisy)


def distances(readings):
    """The whole infrared ring, preserving the None of the sensors out of range."""

    if not ACTIVE or readings is None:
        return readings

    return [distance(d) for d in readings]


def wheel(v):
    """The angular speed the wheel actually receives, in rad/s."""

    if not ACTIVE:
        return v

    return v + _chance.gauss(0.0, SIGMA_WHEEL_RADS)
