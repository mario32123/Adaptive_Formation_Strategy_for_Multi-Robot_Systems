#!/usr/bin/env python3
"""
straight_line_test.py

Test C of the odometry protocol: drive a measured straight line and compare what
odometry claims with what the tape measure says.

Why a node instead of a topic pub
---------------------------------
The test is "drive until odometry reports 10 m, then measure". Watching the topic
and pressing Ctrl+C puts human reaction time inside the measurement: at 0.2 m/s
half a second is 0.10 m, which is the size of the error being looked for. This
node stops on the odometry reading itself, so the only error left is the tape.

It also ramps the speed up and down. Starting with a step command makes the
wheels slip, and slip at the start of every repetition is a systematic error
that would be read as a wheel-diameter error.

What it reports
---------------
Per repetition, with the physical measurements typed in at the end of each run:

    distance scale    what odometry over or under reports, as a factor
    lateral drift     how far the robot left the line, which is the signature
                      of one wheel being larger than the other
    heading change    odometry's own opinion of how straight it went

And the correction to apply to DistConvFactor in params/p3at.p.

Safety
------
The robot drives forward on its own. Keep the path clear. Ctrl+C stops it, and
the bridge stops it anyway if this node dies, because cmd_vel_timeout_s is 0.5 s.

Usage:
    ros2 run pioneer_aria_slam straight_line_test.py
    ros2 run pioneer_aria_slam straight_line_test.py --ros-args \
        -p distance_m:=10.0 -p speed_mps:=0.2 -p repetitions:=3 -p robot:=robot1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import math
import os
import time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


### Nominal value in params/p3at.p, the one the correction is applied to.      ###

DIST_CONV_FACTOR_NOMINAL = 0.46500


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


class StraightLineTest(Node):

    def __init__(self):
        super().__init__("straight_line_test")


        ### Numeric parameters are declared with dynamic typing so that -p turns:=5 and
        ### -p turns:=5.0 both work. Without it rclpy rejects the integer form against a
        ### float default, which is a confusing failure for something the command line
        ### cannot distinguish. Every read casts explicitly.
        self.declare_parameter("robot", "")
        self.declare_parameter("distance_m", 10.0,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("speed_mps", 0.2,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("repetitions", 3,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("ramp_m", 0.30,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("output", "straight_line_test.csv")

        ### Between repetitions the robot reverses along the same line instead of
        ### being carried back. It returns to roughly the start, by its own
        ### odometry, and the operator nudges it onto the mark before continuing.
        ### Only the forward leg is measured: the return is not recorded and its
        ### own error does not enter anything.

        self.declare_parameter("return_to_start", True)

        prefix = self.get_parameter("robot").value
        prefix = ("/" + prefix) if prefix else ""

        self.target = float(self.get_parameter("distance_m").value)
        self.speed = float(self.get_parameter("speed_mps").value)
        self.repetitions = int(self.get_parameter("repetitions").value)
        self.ramp = float(self.get_parameter("ramp_m").value)
        self.path_output = self.get_parameter("output").value
        self.return_to_start = bool(self.get_parameter("return_to_start").value)

        self.publisher = self.create_publisher(Twist, prefix + "/cmd_vel", 10)
        self.create_subscription(Odometry, prefix + "/odom", self.on_odom, 20)

        self.pose = None
        self.start = None
        self.direction = 1.0
        self.running = False
        self.finished = False
        self.rows = []

        self.create_timer(0.05, self.step)

        self.get_logger().info(
            "Straight line test: %.2f m at %.2f m/s, %d repetitions. "
            "Clear the path." % (self.target, self.speed, self.repetitions))

    def on_odom(self, msg):
        self.pose = (msg.pose.pose.position.x,
                     msg.pose.pose.position.y,
                     yaw_of(msg.pose.pose.orientation))

    def stop(self):
        """Zero velocity, sent several times so one lost message cannot leave it
        rolling."""
        for _ in range(5):
            self.publisher.publish(Twist())

    def step(self):
        if self.pose is None or self.finished or not self.running:
            return

        dx = self.pose[0] - self.start[0]
        dy = self.pose[1] - self.start[1]
        travelled = math.hypot(dx, dy)

        if travelled >= self.target:
            self.running = False
            self.stop()

            ### Cross-track, not the y of the odom frame. They are only the same
            ### when the robot starts aligned with that frame's x axis, which it
            ### is on the first repetition and never again, because the return
            ### leg leaves it facing wherever it ends up. Reporting the raw y
            ### mixed heading with drift and read as a change in behaviour when
            ### only the reference had moved.

            heading = self.start[2]
            cross = -dx * math.sin(heading) + dy * math.cos(heading)

            self.result = (travelled, dx, cross, self.pose[2] - self.start[2])
            return

        ### Trapezoidal profile: ramp in over the first stretch and out over the ###
        ### last, so neither end of the run slips.                              ###

        ### Full speed in the middle, tapering within self.ramp of either end.  ###
        ### The floor of 0.15 keeps it from stalling as it closes on the target. ###

        remaining = self.target - travelled
        factor = min(1.0, min(travelled, remaining) / self.ramp)
        factor = max(factor, 0.15)

        command = Twist()
        command.linear.x = self.speed * factor * self.direction
        self.publisher.publish(command)

    # ----------------------------------------------------------------- driving

    def run_once(self, index):
        """One repetition: drive, stop, ask for the tape measurements."""

        while self.pose is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

        self.start = self.pose
        self.result = None
        self.running = True

        print("\n--- repetition %d of %d: driving %.2f m ---"
              % (index, self.repetitions, self.target))

        ### Watchdog. Without it a frozen odometry topic leaves the loop with no ###
        ### exit while the robot keeps being commanded forward. Three times the  ###
        ### nominal duration plus a margin for the ramps.                        ###

        limit = 3.0 * (self.target / max(self.speed, 1e-3)) + 30.0
        started = time.time()

        while self.running and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if time.time() - started > limit:
                self.running = False
                self.stop()
                print("\n  ABORTED: %.0f s without reaching %.2f m. Odometry stalled,"
                      % (limit, self.target))
                print("  the robot is stuck, or it is slipping. Nothing recorded.")
                return False

        self.stop()

        if self.result is None:
            return False

        travelled, dx, dy, dyaw = self.result

        print("  odometry says : %.4f m travelled" % travelled)
        print("                  %.4f m sideways, heading changed %.2f deg"
              % (dy, math.degrees(dyaw)))
        print("\n  Measure on the floor, from the start mark:")

        measured = self.ask("    distance actually travelled [m]: ")
        lateral = self.ask("    deviation from the line, + to the left [m]: ")

        if measured is None or lateral is None:
            return False

        scale = measured / travelled if travelled > 1e-6 else float("nan")

        print("  -> odometry reads %+.2f %% off" % (100.0 * (1.0 / scale - 1.0)))

        self.rows.append({
            "repeticion": index,
            "odom_distancia_m": round(travelled, 4),
            "odom_lateral_m": round(dy, 4),
            "odom_giro_deg": round(math.degrees(dyaw), 3),
            "real_distancia_m": measured,
            "real_lateral_m": lateral,
            "factor_escala": round(scale, 5),
        })

        return True

    def drive_back(self):
        """
        Reverses along the line until odometry says it is back where it started.

        Not a measurement: it only saves carrying the robot. It lands within a
        few centimetres of the mark, which the operator then corrects by eye.
        """
        print("\n  returning to the start in reverse...")

        self.direction = -1.0
        self.start = self.pose
        self.result = None
        self.running = True

        limit = 3.0 * (self.target / max(self.speed, 1e-3)) + 30.0
        started = time.time()

        while self.running and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if time.time() - started > limit:
                break

        self.running = False
        self.direction = 1.0
        self.stop()

        print("  back at the start, within what odometry can tell.")

    def ask(self, prompt):
        """Reads a number from the terminal, None if the user gives up."""
        while True:
            try:
                text = input(prompt).strip().replace(",", ".")
            except EOFError:
                return None
            if text in ("", "q", "quit"):
                return None
            try:
                return float(text)
            except ValueError:
                print("      a number, please")

    def report(self):
        if not self.rows:
            return

        scales = [r["factor_escala"] for r in self.rows]
        mean = sum(scales) / len(scales)
        spread = max(scales) - min(scales)

        laterals = [abs(r["real_lateral_m"]) for r in self.rows]

        write_rows(self.path_output, self.rows)

        print("\n" + "=" * 60)
        print("TEST C  —  STRAIGHT LINE   (%d repetitions)" % len(self.rows))
        print("=" * 60)
        print("  scale factor    : %.5f   (spread across runs %.5f)" % (mean, spread))
        print("  odometry reads  : %+.2f %% off" % (100.0 * (1.0 / mean - 1.0)))
        print("  lateral drift   : %.3f m average over %.1f m"
              % (sum(laterals) / len(laterals), self.target))
        print("\n  Correction for params/p3at.p of THIS robot:")
        print("    DistConvFactor %.5f  ->  %.5f"
              % (DIST_CONV_FACTOR_NOMINAL, DIST_CONV_FACTOR_NOMINAL * mean))

        if spread > 0.01:
            print("\n  WARNING: the runs disagree by more than 1 %. Something is")
            print("  not repeatable: slip, uneven floor, or tyre pressure moving.")

        if sum(laterals) / len(laterals) > 0.05 * self.target / 10.0:
            print("\n  The lateral drift is large for a straight line. That is the")
            print("  signature of one wheel being larger than the other, which test")
            print("  D separates properly.")

        print("\n  written to %s" % self.path_output)
        print("=" * 60 + "\n")


def main():
    rclpy.init()
    node = StraightLineTest()

    try:
        for i in range(1, node.repetitions + 1):
            if not node.run_once(i):
                break
            if i < node.repetitions:
                if node.return_to_start:
                    node.drive_back()
                    input("\n  Nudge it exactly onto the mark, Enter to continue ")
                else:
                    input("\n  Put the robot back on the start mark, Enter to continue ")
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
