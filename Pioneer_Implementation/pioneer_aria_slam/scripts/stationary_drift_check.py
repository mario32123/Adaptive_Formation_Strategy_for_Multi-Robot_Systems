#!/usr/bin/env python3
"""
stationary_drift_check.py

Measures what the odometry claims while the robot is standing still.

A heading that advances with the robot stopped is not noise. On the SH series
the controller fuses an internal gyro into the reported angle, and an
uncalibrated gyro bias integrates into a steady false rotation: the angle climbs
at a constant rate while the reported angular velocity stays at zero and the
position does not move at all. Those three readings together are the signature.

ARCOS calibrates that bias when the robot powers up, and needs the robot
perfectly still while it does. A robot switched on while being pushed, carried
or left on something that vibrates keeps the wrong bias until the next power
cycle.

Run this before and after a power cycle, on each robot, and compare. Launch the
bridge with stabilize_stationary_heading set to FALSE: with it true the drift is
frozen and this measures nothing.

    ros2 run pioneer_aria_slam stationary_drift_check.py
    ros2 run pioneer_aria_slam stationary_drift_check.py --ros-args \
        -p topic:=/robot1/odom -p seconds:=40.0 -p label:="robot1 after reboot"

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import os
import time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from nav_msgs.msg import Odometry


### Above this the heading is drifting, not merely noisy. A gyro that calibrated ###
### properly sits well under it; the fault measured on Brasilia_3841 was 13.5.   ###

DRIFT_SUSPECT_DEG_S = 0.5


def yaw_of(rotation):
    """Yaw of a quaternion, which is all a planar robot has."""
    return math.atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z))



def write_rows(path, rows, append=False):
    """
    Writes the rows, and if it cannot, prints them instead.

    Measurements cost a drive down a corridor and a tape measure. Losing them to
    a missing directory, which is what happened once, is not acceptable, so the
    directory is created and any failure falls back to the terminal, where the
    numbers can still be copied out.

    Arguments:

        path   (String)    = destination csv
        rows   (List Dict) = what to write
        append (Bool)      = add to an existing file instead of replacing it

    Return:

        (Bool) = True when the file was written
    """
    if not rows:
        return False

    try:
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)

        new = not append or not os.path.exists(path)

        with open(path, "a" if append else "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if new:
                writer.writeheader()
            writer.writerows(rows)

        return True

    except OSError as problem:
        print("\n  COULD NOT WRITE %s: %s" % (path, problem))
        print("  The measurements follow, so nothing is lost. Copy them out:\n")
        print("  " + ",".join(rows[0].keys()))
        for row in rows:
            print("  " + ",".join(str(v) for v in row.values()))
        print()
        return False


class StationaryDriftCheck(Node):

    def __init__(self):
        super().__init__("stationary_drift_check")


        ### Numeric parameters are declared with dynamic typing so that -p turns:=5 and
        ### -p turns:=5.0 both work. Without it rclpy rejects the integer form against a
        ### float default, which is a confusing failure for something the command line
        ### cannot distinguish. Every read casts explicitly.
        self.declare_parameter("topic", "/odom")
        self.declare_parameter("seconds", 40.0,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("label", "")
        self.declare_parameter("output", "stationary_drift.csv")

        self.seconds = float(self.get_parameter("seconds").value)
        self.label = self.get_parameter("label").value
        self.path_output = self.get_parameter("output").value

        topic = self.get_parameter("topic").value
        self.create_subscription(Odometry, topic, self.on_odom, 50)

        self.samples = []

        self.get_logger().info(
            "Reading %s for %.0f s. DO NOT TOUCH THE ROBOT." % (topic, self.seconds))

    def on_odom(self, msg):
        self.samples.append((
            time.time(),
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_of(msg.pose.pose.orientation),
            msg.twist.twist.linear.x,
            msg.twist.twist.angular.z,
        ))

    def unwrapped(self):
        """Heading without the jumps at +-pi, so a drift reads as a drift."""
        out = [self.samples[0][3]]

        for sample in self.samples[1:]:
            delta = sample[3] - out[-1]
            while delta > math.pi:
                delta -= 2.0 * math.pi
            while delta < -math.pi:
                delta += 2.0 * math.pi
            out.append(out[-1] + delta)

        return out

    def report(self):
        if len(self.samples) < 40:
            print("\n  Only %d samples. Is the bridge running and publishing?"
                  % len(self.samples))
            return

        times = [s[0] - self.samples[0][0] for s in self.samples]
        heading = self.unwrapped()

        duration = times[-1]
        drift = math.degrees(heading[-1] - heading[0])
        rate = drift / duration if duration > 0 else 0.0

        position = math.hypot(self.samples[-1][1] - self.samples[0][1],
                              self.samples[-1][2] - self.samples[0][2])

        worst_linear = max(abs(s[4]) for s in self.samples)
        worst_angular = max(abs(s[5]) for s in self.samples)

        print("\n" + "=" * 60)
        print("STATIONARY DRIFT CHECK" + ("   —   " + self.label if self.label else ""))
        print("=" * 60)
        print("  %d samples over %.1f s\n" % (len(self.samples), duration))

        ### Quarters, because a constant rate across them is a bias while a     ###
        ### rate that wanders is something else.                               ###

        print("  segment      drift        rate")
        quarter = len(heading) // 4

        for i in range(4):
            a, b = i * quarter, (i + 1) * quarter - 1
            span = times[b] - times[a]
            piece = math.degrees(heading[b] - heading[a])
            print("  %4.0f-%4.0f s  %+8.2f deg  %+6.2f deg/s"
                  % (times[a], times[b], piece, piece / span if span > 0 else 0.0))

        print("  %s" % ("-" * 40))
        print("  TOTAL        %+8.2f deg  %+6.2f deg/s   (%.2f turns)"
              % (drift, rate, abs(drift) / 360.0))
        print("\n  position drift            : %.4f m" % position)
        print("  worst reported linear vel : %.6f m/s" % worst_linear)
        print("  worst reported angular vel: %.6f rad/s" % worst_angular)

        print("\n  " + "-" * 56)

        if abs(rate) < DRIFT_SUSPECT_DEG_S:
            print("  HEALTHY. The heading holds still.")
        else:
            print("  DRIFTING at %.2f deg/s." % abs(rate))
            if worst_angular < 1e-6 and position < 1e-4:
                print("  Velocity and position both read zero, so this is not the")
                print("  encoders: it is the angle source. On an -sh robot that is")
                print("  the internal gyro, and a constant rate means its bias was")
                print("  not calibrated. Power the base down, leave it completely")
                print("  still, power up and wait 30 s without touching it.")
            else:
                print("  Something is also moving in position or velocity. Check")
                print("  that nothing is pushing or vibrating the robot.")

        folder = os.path.dirname(os.path.abspath(self.path_output))
        if folder:
            os.makedirs(folder, exist_ok=True)

        new = not os.path.exists(self.path_output)

        with open(self.path_output, "a", encoding="utf-8") as fh:
            if new:
                fh.write("etiqueta,muestras,duracion_s,deriva_deg,tasa_deg_s,"
                         "deriva_posicion_m\n")
            fh.write("%s,%d,%.1f,%.3f,%.4f,%.5f\n"
                     % (self.label or "sin etiqueta", len(self.samples),
                        duration, drift, rate, position))

        print("\n  appended to %s" % self.path_output)
        print("=" * 60 + "\n")


def main():
    rclpy.init()
    node = StationaryDriftCheck()

    deadline = time.time() + node.seconds

    try:
        while time.time() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
