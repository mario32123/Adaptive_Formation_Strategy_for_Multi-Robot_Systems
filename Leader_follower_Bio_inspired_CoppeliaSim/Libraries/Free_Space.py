"""
@file Free_Space.py
@brief Free-space descriptors computed from the scenario geometry.

Why this module exists
----------------------
The Formation Selector was fed by two hand-written tables: one inside
Selector_Controller_Bio-inspired/Bioinspired_Algorithm.py for training, another
inside Swarm_controller_coppeliasim.py for execution. They were written
independently and do not agree, so the network was trained on one set of
descriptors and deployed on a different one. A scenario without a table could not
be run at all, which meant that testing on an "unseen" scenario still required a
person to look at it and write three numbers per region.

Computing the descriptors removes both problems at once: training and execution
use the same definition by construction, and a new scenario needs no human input.

What a descriptor is
--------------------
Three numbers describing the space around a point:

    x_max   the free span along x through that point
    y_max   the free span along y through that point
    area    the free area of the rectangle those two spans delimit

The first two are what a robot could traverse without meeting an obstacle. The
third is NOT their product: in the hand-written tables area was always exactly
x_max times y_max, which made it a redundant input, and a network with three
inputs of which only two carry information. Here the area is measured by sampling
the rectangle, so a region cluttered in its middle scores lower than an empty one
with the same spans, and the third descriptor carries information of its own.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import Libraries.Scenery as Scenery


### Nothing in these scenes extends beyond this, so a span that reaches it is  ###
### bounded by the arena rather than by an obstacle.                            ###

LIMIT_ARENA_M = 12.0

### Sampling step used to measure the free area inside the spans. Half the      ###
### smallest obstacle side in the scenes, which is 0.50 m.                      ###

STEP_SAMPLING_M = 0.25


def rectangles_of_scene(name_scene):
    """
    Obstacle rectangles of a scenario, as the path planner sees them.

    Read from Scenery.py rather than from the simulator: only four of the eight
    scenarios have a .ttt file, and the training ones have none, so the static
    definition is the only source that covers them all. The two were verified to
    agree object by object before this module was written.

    Arguments:

        name_scene (String) = scenario key, e.g. "scenario_test_factory_3"

    Return:

        (List Tuple) = rectangles as (x0, x1, y0, y1)
    """
    scenario = Scenery.select_scene_class()

    _, _, values_x, values_y = scenario.select_ends_square(name_scene)

    return [(min(px), max(px), min(py), max(py))
            for px, py in zip(values_x, values_y)]


def point_occupied(x, y, rectangles, margin=0.0):
    """
    Whether a point lies inside any obstacle, optionally inflated by a margin.

    Arguments:

        x, y        (Float)      = point to test
        rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)
        margin      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Bool) = True when the point is not free
    """
    for x0, x1, y0, y1 in rectangles:
        if (x0 - margin <= x <= x1 + margin
                and y0 - margin <= y <= y1 + margin):
            return True

    return False


def limits_opening(x, y, rectangles, axis, margin=0.0):
    """
    Where the free span through a point starts and ends along one axis.

    The span is bounded by the nearest obstacle on each side, counting only the
    obstacles that actually intersect the line through the point: a rectangle
    that sits above the ray does not block it.

    The bounds are returned, not just their difference. area_free needs to know
    where the span sits, not only how long it is: a point can be anywhere inside
    its own span, and assuming it lies at the middle puts the sampling box partly
    inside the obstacles that bound it.

    Arguments:

        x, y        (Float)      = point the span passes through
        rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)
        eje         (String)     = "x" or "y"
        margin      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float, Float) = lower and upper bound of the free span
    """
    low = -LIMIT_ARENA_M
    height = LIMIT_ARENA_M

    for x0, x1, y0, y1 in rectangles:

        x0, x1 = x0 - margin, x1 + margin
        y0, y1 = y0 - margin, y1 + margin

        if axis == "x":

            ### Only obstacles crossing this horizontal line can bound it ###

            if not (y0 <= y <= y1):
                continue

            if x1 < x:
                low = max(low, x1)
            elif x0 > x:
                height = min(height, x0)

        else:

            if not (x0 <= x <= x1):
                continue

            if y1 < y:
                low = max(low, y1)
            elif y0 > y:
                height = min(height, y0)

    return low, height


def opening_free(x, y, rectangles, axis, margin=0.0):
    """
    Length of the free span through a point along one axis.

    Arguments:

        x, y        (Float)      = point the span passes through
        rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)
        eje         (String)     = "x" or "y"
        margin      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float) = length of the free span, zero when the point itself is occupied
    """
    if point_occupied(x, y, rectangles, margin):
        return 0.0

    low, height = limits_opening(x, y, rectangles, axis, margin)

    return height - low


def area_free(x, y, rectangles, margin=0.0, step=STEP_SAMPLING_M):
    """
    Free area inside the rectangle delimited by the two spans.

    Measured by sampling rather than taken as opening_x * opening_y. The product would
    describe a rectangle that may be partly occupied: two regions with identical
    spans can differ completely in how much of that box a robot can actually use,
    and the product cannot tell them apart. It was exactly this that made the
    third input of the old dataset redundant.

    The box is placed at the real bounds of each span. An earlier version centred
    it on the point instead, which is only correct when the point happens to sit
    at the middle of its span. It rarely does: at (0.25, 0.75) of factory_1 the
    free span along x runs from 0 to 3 while the point sits at 0.25, so the
    centred box reached 1.25 m into the left wall and the area came out 13 % low.
    Only 7 of 1870 samples were unaffected.

    Arguments:

        x, y        (Float)      = point the spans pass through
        rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)
        margin      (Float)      = inflation applied to every obstacle (m)
        paso        (Float)      = sampling step (m)

    Return:

        (Float) = free area in square metres
    """
    if point_occupied(x, y, rectangles, margin):
        return 0.0

    low_x, height_x = limits_opening(x, y, rectangles, "x", margin)
    low_y, height_y = limits_opening(x, y, rectangles, "y", margin)

    width = height_x - low_x
    height = height_y - low_y

    if width <= 0.0 or height <= 0.0:
        return 0.0

    free = 0
    total = 0

    steps_x = max(1, int(width / step))
    steps_y = max(1, int(height / step))

    for i in range(steps_x):

        px = low_x + (i + 0.5) * (width / steps_x)

        for j in range(steps_y):

            py = low_y + (j + 0.5) * (height / steps_y)

            total += 1

            if not point_occupied(px, py, rectangles, margin):
                free += 1

    if total == 0:
        return 0.0

    return (width * height) * (free / float(total))


def descriptors(x, y, rectangles, margin=0.0):
    """
    The three free-space descriptors at a point.

    Arguments:

        x, y        (Float)      = position of the swarm
        rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)
        margin      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float, Float, Float) = area, x_max, y_max
    """
    opening_x = opening_free(x, y, rectangles, "x", margin)
    opening_y = opening_free(x, y, rectangles, "y", margin)

    area = area_free(x, y, rectangles, margin)

    return area, opening_x, opening_y
