#!/usr/bin/env python3
"""
scan_map_match.py

How well does each robot's laser sit on the map it is localising against?

What it is for
--------------
A high covariance says AMCL is unsure, not that AMCL is wrong. The two need
telling apart, because the answers are opposite: a pessimistic filter in a
corridor needs no action, while a robot whose scan does not fit the map is
genuinely mislocalised and will drag a formation with it.

The measure is the mean distance from every beam endpoint to the nearest
occupied cell of the map, read out of the same distance transform the
controller uses for clearance. A robot sitting where it thinks it is scores a
few centimetres, the resolution of the map and the thickness of its walls. One
that is lost scores tens of centimetres, and the number does not depend on what
the filter believes about itself.

The sweep
---------
The same scan is scored again with the laser rotated by a range of offsets. If
the best score is not at zero, the mounting angle in the launch is wrong by that
much, which looks exactly like bad localisation and is not. That is the reason
the launch carries one `<robot>_laser_yaw` per robot instead of one shared
value.

Usage
-----
    ros2 run pioneer_aria_slam scan_map_match.py --ros-args \
        -p robots:='[leia,labrovis,cic]' \
        -p map_yaml:=<the map the AMCLs use>

    -p sweep_deg:=10.0    half-width of the mounting-angle sweep
    -p step_deg:=1.0      its resolution
    -p stride:=4          beams to skip, for speed

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import os
import sys

import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import LaserScan


def yaw_of(orientation):
    """
    Heading of a quaternion, in radians.

    Arguments:

        orientation (Quaternion) = the rotation

    Return:

        (Float) = yaw
    """
    return math.atan2(
        2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
        1.0 - 2.0 * (orientation.y * orientation.y
                     + orientation.z * orientation.z))


class Match(Node):

    def __init__(self):
        super().__init__("scan_map_match")

        text = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter("robots", ["leia", "labrovis", "cic"], text)
        self.declare_parameter("map_yaml", "", text)
        self.declare_parameter("swarm_libraries", "", text)
        self.declare_parameter("sweep_deg", 10.0, text)
        self.declare_parameter("step_deg", 1.0, text)
        self.declare_parameter("stride", 4, text)
        self.declare_parameter("settle_s", 4.0, text)

        get = lambda name: self.get_parameter(name).value

        self.names = [str(n) for n in get("robots")]
        self.sweep = float(get("sweep_deg"))
        self.step = float(get("step_deg"))
        self.stride = max(1, int(get("stride")))
        self.settle = float(get("settle_s"))

        ### The grid, the same one the controller reads, for the distance to the
        ### nearest obstacle at a point.

        libraries = str(get("swarm_libraries")) or os.environ.get("ADAPTIVE_FORMATION_LIBRARIES") or os.path.normpath(os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "..", "..",
            "Leader_follower_Bio_inspired_CoppeliaSim", "Libraries"))

        if libraries not in sys.path:
            sys.path.insert(0, libraries)

        try:
            from Occupancy_Grid import OccupancyGrid
        except ImportError as problem:
            raise SystemExit(
                "Cannot import Occupancy_Grid from %s (%s)." % (libraries, problem))

        map_yaml = str(get("map_yaml"))
        if not map_yaml or not os.path.isfile(map_yaml):
            raise SystemExit("Pass -p map_yaml:= the same map the AMCLs use.")

        self.grid = OccupancyGrid(map_yaml)

        self.buffer = tf2_ros.Buffer(cache_time=Duration(seconds=20))
        self.listener = tf2_ros.TransformListener(self.buffer, self)

        self.scans = {}
        for name in self.names:
            self.create_subscription(
                LaserScan, "/%s/scan" % name,
                lambda msg, robot=name: self.scans.__setitem__(robot, msg), 10)

    def score(self, scan, x, y, heading):
        """
        Mean distance from the beam endpoints to the nearest occupied cell.

        Arguments:

            scan    (LaserScan) = the scan, in the laser's own frame
            x, y    (Float)     = where the laser is, on the map
            heading (Float)     = where it points, in radians

        Return:

            (Float, Integer) = the mean distance and how many beams were used
        """
        total, used = 0.0, 0

        for i in range(0, len(scan.ranges), self.stride):
            distance = scan.ranges[i]
            if not math.isfinite(distance) or distance <= scan.range_min:
                continue
            if distance >= scan.range_max:
                continue

            angle = heading + scan.angle_min + i * scan.angle_increment
            total += self.grid.clearance(x + distance * math.cos(angle),
                                         y + distance * math.sin(angle))
            used += 1

        return (total / used if used else float("nan")), used

    def report(self):
        """
        One block per robot: its match now, and the mounting angle that would
        fit best.

        Return:

            none
        """
        offsets = []
        steps = int(round(self.sweep / self.step))
        for k in range(-steps, steps + 1):
            offsets.append(k * self.step)

        print("")
        print("%-9s %7s %7s %8s %9s %8s" % (
            "robot", "beams", "match", "best", "at", "gain"))

        for name in self.names:
            scan = self.scans.get(name)
            if scan is None:
                print("%-9s no scan" % name.upper())
                continue

            try:
                frame = self.buffer.lookup_transform(
                    "map", scan.header.frame_id, Time(), Duration(seconds=1.0))
            except Exception as problem:
                print("%-9s no transform (%s)" % (name.upper(), problem))
                continue

            x = frame.transform.translation.x
            y = frame.transform.translation.y
            heading = yaw_of(frame.transform.rotation)

            here, used = self.score(scan, x, y, heading)

            best, best_offset = None, 0.0
            for offset in offsets:
                value, _ = self.score(scan, x, y,
                                      heading + math.radians(offset))
                if best is None or value < best:
                    best, best_offset = value, offset

            print("%-9s %7d %7.3f %8.3f %8.1f deg %7.0f %%" % (
                name.upper(), used, here, best, best_offset,
                100.0 * (here - best) / here if here else 0.0))

        print("")
        print("match is the mean distance from a beam endpoint to the nearest")
        print("wall of the map, in metres. A few centimetres is a robot that")
        print("knows where it is. 'at' is the mounting-angle correction that")
        print("would fit best, and 'gain' how much it would improve.")


def main():
    rclpy.init()
    node = Match()

    ### Let the transforms and one scan per robot arrive before scoring.

    end = node.get_clock().now().nanoseconds + node.settle * 1e9
    while rclpy.ok() and node.get_clock().now().nanoseconds < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    node.report()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
