"""
@file Espacio_Libre.py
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

LIMITE_ARENA_M = 12.0

### Sampling step used to measure the free area inside the spans. Half the      ###
### smallest obstacle side in the scenes, which is 0.50 m.                      ###

PASO_MUESTREO_M = 0.25


def rectangulos_de_escena(nombre_escena):
    """
    Obstacle rectangles of a scenario, as the path planner sees them.

    Read from Scenery.py rather than from the simulator: only four of the eight
    scenarios have a .ttt file, and the training ones have none, so the static
    definition is the only source that covers them all. The two were verified to
    agree object by object before this module was written.

    Arguments:

        nombre_escena (String) = scenario key, e.g. "scenario_test_factory_3"

    Return:

        (List Tuple) = rectangles as (x0, x1, y0, y1)
    """
    escenario = Scenery.select_scene_class()

    _, _, valores_x, valores_y = escenario.select_ends_square(nombre_escena)

    return [(min(px), max(px), min(py), max(py))
            for px, py in zip(valores_x, valores_y)]


def punto_ocupado(x, y, rectangulos, margen=0.0):
    """
    Whether a point lies inside any obstacle, optionally inflated by a margin.

    Arguments:

        x, y        (Float)      = point to test
        rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)
        margen      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Bool) = True when the point is not free
    """
    for x0, x1, y0, y1 in rectangulos:
        if (x0 - margen <= x <= x1 + margen
                and y0 - margen <= y <= y1 + margen):
            return True

    return False


def limites_vano(x, y, rectangulos, eje, margen=0.0):
    """
    Where the free span through a point starts and ends along one axis.

    The span is bounded by the nearest obstacle on each side, counting only the
    obstacles that actually intersect the line through the point: a rectangle
    that sits above the ray does not block it.

    The bounds are returned, not just their difference. area_libre needs to know
    where the span sits, not only how long it is: a point can be anywhere inside
    its own span, and assuming it lies at the middle puts the sampling box partly
    inside the obstacles that bound it.

    Arguments:

        x, y        (Float)      = point the span passes through
        rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)
        eje         (String)     = "x" or "y"
        margen      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float, Float) = lower and upper bound of the free span
    """
    bajo = -LIMITE_ARENA_M
    alto = LIMITE_ARENA_M

    for x0, x1, y0, y1 in rectangulos:

        x0, x1 = x0 - margen, x1 + margen
        y0, y1 = y0 - margen, y1 + margen

        if eje == "x":

            ### Only obstacles crossing this horizontal line can bound it ###

            if not (y0 <= y <= y1):
                continue

            if x1 < x:
                bajo = max(bajo, x1)
            elif x0 > x:
                alto = min(alto, x0)

        else:

            if not (x0 <= x <= x1):
                continue

            if y1 < y:
                bajo = max(bajo, y1)
            elif y0 > y:
                alto = min(alto, y0)

    return bajo, alto


def vano_libre(x, y, rectangulos, eje, margen=0.0):
    """
    Length of the free span through a point along one axis.

    Arguments:

        x, y        (Float)      = point the span passes through
        rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)
        eje         (String)     = "x" or "y"
        margen      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float) = length of the free span, zero when the point itself is occupied
    """
    if punto_ocupado(x, y, rectangulos, margen):
        return 0.0

    bajo, alto = limites_vano(x, y, rectangulos, eje, margen)

    return alto - bajo


def area_libre(x, y, rectangulos, margen=0.0, paso=PASO_MUESTREO_M):
    """
    Free area inside the rectangle delimited by the two spans.

    Measured by sampling rather than taken as vano_x * vano_y. The product would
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
        rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)
        margen      (Float)      = inflation applied to every obstacle (m)
        paso        (Float)      = sampling step (m)

    Return:

        (Float) = free area in square metres
    """
    if punto_ocupado(x, y, rectangulos, margen):
        return 0.0

    bajo_x, alto_x = limites_vano(x, y, rectangulos, "x", margen)
    bajo_y, alto_y = limites_vano(x, y, rectangulos, "y", margen)

    ancho = alto_x - bajo_x
    alto = alto_y - bajo_y

    if ancho <= 0.0 or alto <= 0.0:
        return 0.0

    libres = 0
    total = 0

    pasos_x = max(1, int(ancho / paso))
    pasos_y = max(1, int(alto / paso))

    for i in range(pasos_x):

        px = bajo_x + (i + 0.5) * (ancho / pasos_x)

        for j in range(pasos_y):

            py = bajo_y + (j + 0.5) * (alto / pasos_y)

            total += 1

            if not punto_ocupado(px, py, rectangulos, margen):
                libres += 1

    if total == 0:
        return 0.0

    return (ancho * alto) * (libres / float(total))


def descriptores(x, y, rectangulos, margen=0.0):
    """
    The three free-space descriptors at a point.

    Arguments:

        x, y        (Float)      = position of the swarm
        rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)
        margen      (Float)      = inflation applied to every obstacle (m)

    Return:

        (Float, Float, Float) = area, x_max, y_max
    """
    vano_x = vano_libre(x, y, rectangulos, "x", margen)
    vano_y = vano_libre(x, y, rectangulos, "y", margen)

    area = area_libre(x, y, rectangulos, margen)

    return area, vano_x, vano_y
