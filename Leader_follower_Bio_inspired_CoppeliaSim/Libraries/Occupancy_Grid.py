"""
@file Occupancy_Grid.py
@brief Free-space descriptors computed from a ROS occupancy grid.

Why this module exists
----------------------
Free_Space.py computes the three descriptors from the analytic rectangles of
Scenery.py. That works in CoppeliaSim, where every obstacle is a known box, but
a real room has no such description: what exists is the map the robot built with
SLAM, a .pgm image plus a .yaml with its resolution and origin.

This module answers the same three questions against that map, with the same
definitions, so the Formation Selector can be trained and executed on the real
environment exactly as it was on the simulated one.

    x_max   the free span along x through the point
    y_max   the free span along y through the point
    area    the free area of the rectangle those two spans delimit

The area is measured, not taken as x_max times y_max, for the reason Free_Space
gives: a region cluttered in its middle must score lower than an empty one with
the same spans, or the third input carries no information of its own.

Differences from the rectangle version, and why
-----------------------------------------------
    Unknown counts as occupied. A cell the lidar never saw is not free space a
    robot may cross. This matches what Nav2 does with track_unknown_space.

    The span is bounded by the edge of the map, which replaces the LIMIT_ARENA_M
    constant of the rectangle version. A real map has a real border.

    The area is summed over the grid instead of sampled on a 0.25 m lattice. The
    grid already is a lattice, a finer one, so sampling it coarsely would only
    add error. Training and execution both call this function, which is the
    invariant that mattered in Free_Space.py.

Map encoding, as map_saver writes it
------------------------------------
    254, 255   free
    205        unknown
    0          occupied

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import math
import numpy as np


### Grey levels written by nav2_map_server's map_saver_cli.                    ###

VALUE_FREE_MIN = 250
VALUE_UNKNOWN = 205

### A cell the robot never saw is not free space. Nav2 takes the same view     ###
### through track_unknown_space.                                              ###

UNKNOWN_IS_OCCUPIED = True

### Circumscribed diameter of the Pioneer 3-AT, from its 0.64 x 0.56 m         ###
### footprint. Kept here because the rest of the pipeline needs it, NOT as the  ###
### default inflation: build_selector_dataset.py already accounts for clearance ###
### by adding two robot diameters to the footprint before comparing it with the ###
### span. Inflating the obstacles as well would count that clearance twice, and ###
### the descriptors would no longer mean what they mean in Free_Space.py, whose ###
### margin defaults to zero. Inflation stays available for collision checking,  ###
### which is a different question.                                             ###

DIAMETER_ROBOT_M = 0.850


def _read_pgm(path):
    """
    Pixels of a binary PGM, as written by map_saver_cli or re-exported by GIMP.

    GIMP inserts a comment line that the plain three-token parsers trip over, so
    comments are skipped explicitly here.

    Arguments:

        path (String) = path to the .pgm

    Return:

        (ndarray) = (height, width) array of uint8, row 0 at the top
    """
    data = open(path, "rb").read()

    tokens = []
    index = 0

    while len(tokens) < 4:

        if data[index:index + 1] == b"#":
            index = data.index(b"\n", index) + 1
            continue

        end = index
        while data[end:end + 1] not in (b" ", b"\n", b"\t", b"\r"):
            end += 1

        tokens.append(data[index:end])
        index = end + 1

    if tokens[0] != b"P5":
        raise ValueError("%s is not a binary PGM (P5); re-export it as Raw" % path)

    width, height = int(tokens[1]), int(tokens[2])

    return np.frombuffer(data[index:index + width * height],
                         dtype=np.uint8).reshape(height, width)


def _read_yaml(path):
    """
    The four fields of a map yaml this module needs, without a yaml dependency.

    Arguments:

        path (String) = path to the .yaml

    Return:

        (Dict) = image, resolution, origin
    """
    out = {}

    for line in open(path, encoding="utf-8"):

        line = line.split("#")[0].strip()
        if ":" not in line:
            continue

        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()

        if key == "image":
            out["image"] = value
        elif key == "resolution":
            out["resolution"] = float(value)
        elif key == "origin":
            out["origin"] = [float(v) for v in
                             value.strip("[]").split(",")[:3]]

    for key in ("image", "resolution", "origin"):
        if key not in out:
            raise ValueError("%s has no '%s' field" % (path, key))

    return out


class OccupancyGrid(object):
    """
    A SLAM map, answering the same questions Free_Space.py answers of a scene.

    The map is read once and the free mask is inflated once, because every
    descriptor of every sample reads the same mask.
    """

    def __init__(self, path_yaml, margin=0.0):
        """
        Arguments:

            path_yaml (String) = path to the map .yaml
            margin    (Float)  = obstacle inflation, in metres. Zero by default,
                                 which is the convention Free_Space.py uses: the
                                 descriptors describe the space itself, and the
                                 clearance a formation needs is applied later,
                                 against the threshold. Pass the robot radius only
                                 when asking whether its centre may stand there.
        """
        meta = _read_yaml(path_yaml)

        self.resolution = meta["resolution"]
        self.origin_x, self.origin_y = meta["origin"][0], meta["origin"][1]

        image = _read_pgm(os.path.join(os.path.dirname(path_yaml), meta["image"]))

        ### Row 0 of a PGM is the top of the image, while the map frame grows   ###
        ### upwards from the origin, which is the bottom left corner.           ###

        self.values = np.flipud(image)
        self.height, self.width = self.values.shape

        free = self.values >= VALUE_FREE_MIN

        if not UNKNOWN_IS_OCCUPIED:
            free |= (self.values == VALUE_UNKNOWN)

        self.free_raw = free
        self.margin = margin
        self.free = self._inflate(free, margin)

        ### Distance transform, built on the first call to clearance() and kept.
        ### Most runs never ask for it, and the ones that do ask thousands of
        ### times, so paying once is the right trade.

        self._distance_m = None

    def _inflate(self, free, margin):
        """
        Shrinks the free mask by the margin, which is the same as growing the
        obstacles by it.

        A square structuring element is used rather than a disc: it is separable,
        so the cost is linear in the radius instead of quadratic, and it errs on
        the conservative side at the corners, which is the right direction for a
        clearance.

        Arguments:

            free   (ndarray) = boolean mask, True where the cell is free
            margin (Float)   = inflation in metres

        Return:

            (ndarray) = boolean mask of the cells the robot centre may occupy
        """
        cells = int(round(margin / self.resolution))

        if cells <= 0:
            return free

        ### Cumulative sums give a box filter in two passes, independently of   ###
        ### the radius. A cell survives only if the whole window around it is   ###
        ### free, so the border of the map blocks as an obstacle would.         ###

        padded = np.zeros((self.height + 2 * cells, self.width + 2 * cells), dtype=np.int32)
        padded[cells:cells + self.height, cells:cells + self.width] = free

        summed = padded.cumsum(axis=0).cumsum(axis=1)
        summed = np.pad(summed, ((1, 0), (1, 0)), mode="constant")

        size = 2 * cells + 1
        total = (summed[size:, size:] - summed[:-size, size:]
                 - summed[size:, :-size] + summed[:-size, :-size])

        return total == size * size

    # ---------------------------------------------------------------- frames

    def cell_of(self, x, y):
        """
        Grid indices of a point of the map frame.

        Arguments:

            x, y (Float) = point in metres, in the map frame

        Return:

            (Integer, Integer) = column and row, or (-1, -1) when outside
        """
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)

        if col < 0 or col >= self.width or row < 0 or row >= self.height:
            return -1, -1

        return col, row

    def point_of(self, col, row):
        """
        Centre of a cell, in the map frame.

        Arguments:

            col, row (Integer) = grid indices

        Return:

            (Float, Float) = point in metres
        """
        return (self.origin_x + (col + 0.5) * self.resolution,
                self.origin_y + (row + 0.5) * self.resolution)

    # ----------------------------------------------------------- descriptors

    def point_occupied(self, x, y):
        """
        Whether the robot's centre may not stand at a point.

        Arguments:

            x, y (Float) = point in metres, in the map frame

        Return:

            (Bool) = True when the point is not free
        """
        col, row = self.cell_of(x, y)

        if col < 0:
            return True

        return not bool(self.free[row, col])

    def clearance(self, x, y):
        """
        Distance from a point to the nearest obstacle, zero standing on one.

        This is the grid answer to what clearance_a_obstacles computed from the
        analytic rectangles of Scenery.py. Two differences are worth stating.

        The distance is measured against the obstacles as they are, not against
        the inflated copy point_occupied uses, because every caller already
        carries its own clearance to compare against and inflating here would
        count it twice.

        It is a distance between cell centres, so it is quantised at the map
        resolution. At 0.05 m that is well inside the margins the formation
        thresholds work with, but it is a floor on what this can resolve.

        Outside the map it returns zero, which matches point_occupied treating
        the outside as not free.

        Arguments:

            x, y (Float) = point in metres, in the map frame

        Return:

            (Float) = clearance in metres
        """
        col, row = self.cell_of(x, y)

        if col < 0:
            return 0.0

        return float(self._distance_field()[row, col])

    def nearest_clear(self, x, y, clearance, limit=2.0):
        """
        The closest point to (x, y) that keeps a given clearance.

        The grid answer to pushing a goal out along the outward normal of the
        object it fell inside. A ring search is used instead of a normal because
        a point deep inside an obstacle has no meaningful normal, and because
        the nearest free point is what the caller wants in either case.

        Arguments:

            x, y      (Float) = point in metres, in the map frame
            clearance (Float) = clearance the result must keep, in metres
            limit     (Float) = how far to look before giving up, in metres

        Return:

            (Float, Float) or None = the point, unchanged when it already keeps
                                     the clearance, or None when nothing within
                                     `limit` does
        """
        if self.clearance(x, y) >= clearance:
            return x, y

        step = self.resolution

        for ring in range(1, int(limit / step) + 1):

            candidates = [(x + i * step, y + j * step)
                          for i in range(-ring, ring + 1)
                          for j in range(-ring, ring + 1)
                          if max(abs(i), abs(j)) == ring]

            candidates.sort(key=lambda c: math.hypot(c[0] - x, c[1] - y))

            for px, py in candidates:
                if self.clearance(px, py) >= clearance:
                    return px, py

        return None

    def _distance_field(self):
        """
        Metres to the nearest obstacle for every cell, computed once.

        The grid is padded with one ring of obstacle before the transform, so a
        cell at the edge of the map is one cell away from the outside rather
        than infinitely far from anything.

        Return:

            (ndarray) = distance in metres, same shape as the map
        """
        if self._distance_m is None:

            from scipy import ndimage

            padded = np.zeros((self.height + 2, self.width + 2), dtype=bool)
            padded[1:-1, 1:-1] = self.free_raw

            self._distance_m = (ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
                                * self.resolution)

        return self._distance_m

    def limits_opening(self, x, y, axis):
        """
        Where the free span through a point starts and ends along one axis.

        The bounds are returned, not only their difference, because area_free
        places its box at the real bounds of each span rather than centred on the
        point, for the reason Free_Space.py documents.

        Arguments:

            x, y (Float)  = point the span passes through
            axis (String) = "x" or "y"

        Return:

            (Float, Float) = lower and upper bound of the free span, in metres
        """
        col, row = self.cell_of(x, y)

        if col < 0 or not self.free[row, col]:
            return 0.0, 0.0

        if axis == "x":
            line = self.free[row, :]
            index, origin = col, self.origin_x
        else:
            line = self.free[:, col]
            index, origin = row, self.origin_y

        low = index
        while low > 0 and line[low - 1]:
            low -= 1

        high = index
        while high < line.size - 1 and line[high + 1]:
            high += 1

        return (origin + low * self.resolution,
                origin + (high + 1) * self.resolution)

    def opening_free(self, x, y, axis):
        """
        Length of the free span through a point along one axis.

        Arguments:

            x, y (Float)  = point the span passes through
            axis (String) = "x" or "y"

        Return:

            (Float) = length in metres, zero when the point itself is occupied
        """
        low, high = self.limits_opening(x, y, axis)

        return high - low

    def area_free(self, x, y):
        """
        Free area inside the rectangle the two spans delimit.

        Summed over the grid rather than sampled on a coarser lattice: the grid
        is already a lattice, and a point cluttered in its middle has to score
        lower than an empty one with the same spans.

        Arguments:

            x, y (Float) = point the spans pass through

        Return:

            (Float) = free area in square metres
        """
        x0, x1 = self.limits_opening(x, y, "x")
        y0, y1 = self.limits_opening(x, y, "y")

        if x1 <= x0 or y1 <= y0:
            return 0.0

        col0, row0 = self.cell_of(x0 + self.resolution / 2.0, y0 + self.resolution / 2.0)
        col1, row1 = self.cell_of(x1 - self.resolution / 2.0, y1 - self.resolution / 2.0)

        if col0 < 0 or col1 < 0:
            return 0.0

        box = self.free[row0:row1 + 1, col0:col1 + 1]

        return float(box.sum()) * self.resolution * self.resolution

    def descriptors(self, x, y):
        """
        The three inputs of the Formation Selector at a point.

        Arguments:

            x, y (Float) = point in metres, in the map frame

        Return:

            (Float, Float, Float) = x_max, y_max, area
        """
        if self.point_occupied(x, y):
            return 0.0, 0.0, 0.0

        return (self.opening_free(x, y, "x"),
                self.opening_free(x, y, "y"),
                self.area_free(x, y))

    # ---------------------------------------------------------------- extent

    def extent(self):
        """
        Bounds of the map in the map frame, for the normalisation constants.

        Return:

            (Float, Float, Float, Float) = x min, x max, y min, y max
        """
        return (self.origin_x, self.origin_x + self.width * self.resolution,
                self.origin_y, self.origin_y + self.height * self.resolution)

    def free_cells(self):
        """
        Points whose centre the robot may occupy, for sweeping a whole map.

        Return:

            (ndarray, ndarray) = x and y of every free cell, in metres
        """
        rows, cols = np.nonzero(self.free)

        return (self.origin_x + (cols + 0.5) * self.resolution,
                self.origin_y + (rows + 0.5) * self.resolution)
