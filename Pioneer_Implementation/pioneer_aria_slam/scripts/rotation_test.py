#!/usr/bin/env python3
"""
rotation_test.py

Test B of the odometry protocol: turn a known number of times on the spot and
compare the angle odometry claims with the angle the floor says.

Why turning needs its own test
------------------------------
The reported angle is (right distance - left distance) / track width, so it
carries two errors at once: the wheel diameter, which the straight-line test
already measured, and the effective track width, which nothing has measured yet.
On a skid-steer platform the second one is the interesting one. The four wheels
slide sideways through every turn, so the width that describes the motion is not
the width you measure with a tape between the wheels, and it is not in any
datasheet.

The node stops on the odometry reading, not on a stopwatch, so no reaction time
enters the measurement. Several turns are used because the error accumulates: a
2 % error is 7 degrees after one turn and 36 degrees after five, and 36 degrees
is something a person can measure on a floor.

Both directions
---------------
Run it clockwise and counter-clockwise. A factor that comes out the same in both
is a track-width error. One that changes with the direction is something else,
usually the two sides not matching, and the UMBmark square separates it properly.

Measuring the result
--------------------
Before starting, lay a strip of tape on the floor along the robot's long axis and
mark the two ends against the body. When it stops, lay a second strip the same
way and measure the angle between them. Entering it as completed turns plus the
leftover angle avoids having to measure anything above 360 degrees.

Safety
------
The robot spins in place. Keep the area around it clear. Ctrl+C stops it, and the
bridge stops it anyway if this node dies.

Usage:
    ros2 run pioneer_aria_slam rotation_test.py
    ros2 run pioneer_aria_slam rotation_test.py --ros-args \
        -p turns:=5 -p speed_radps:=0.3 -p direction:=ccw -p repetitions:=2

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


class RotationTest(Node):

    def __init__(self):
        super().__init__("rotation_test")


        ### Numeric parameters are declared with dynamic typing so that -p turns:=5 and
        ### -p turns:=5.0 both work. Without it rclpy rejects the integer form against a
        ### float default, which is a confusing failure for something the command line
        ### cannot distinguish. Every read casts explicitly.
        self.declare_parameter("robot", "")
        self.declare_parameter("turns", 5.0,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("speed_radps", 0.3,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("direction", "cw")
        self.declare_parameter("repetitions", 2,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("ramp_rad", 0.35,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("output", "rotation_test.csv")

        prefix = self.get_parameter("robot").value
        prefix = ("/" + prefix) if prefix else ""

        self.turns = float(self.get_parameter("turns").value)
        self.speed = abs(float(self.get_parameter("speed_radps").value))
        self.repetitions = int(self.get_parameter("repetitions").value)
        self.ramp = float(self.get_parameter("ramp_rad").value)
        self.path_output = self.get_parameter("output").value

        ### Counter-clockwise is positive z in ROS, which is also positive yaw. ###

        sense = str(self.get_parameter("direction").value).lower()
        self.sense = -1.0 if sense in ("cw", "horario") else 1.0
        self.sense_name = "cw" if self.sense < 0 else "ccw"

        self.target = self.turns * 2.0 * math.pi

        self.publisher = self.create_publisher(Twist, prefix + "/cmd_vel", 10)
        self.create_subscription(Odometry, prefix + "/odom", self.on_odom, 50)

        self.yaw = None
        self.accumulated = 0.0
        self.previous_yaw = None
        self.running = False
        self.rows = []

        self.create_timer(0.05, self.step)

        self.get_logger().info(
            "Rotation test: %.1f turns %s at %.2f rad/s, %d repetitions. Clear the area."
            % (self.turns, self.sense_name, self.speed, self.repetitions))

    def on_odom(self, msg):
        self.yaw = yaw_of(msg.pose.pose.orientation)

    def stop(self):
        """Zero velocity, repeated so one lost message cannot leave it spinning."""
        for _ in range(5):
            self.publisher.publish(Twist())

    def step(self):
        if self.yaw is None or not self.running:
            return

        ### Accumulate across the +-pi wrap, or five turns would read as none.  ###

        if self.previous_yaw is not None:
            delta = self.yaw - self.previous_yaw
            while delta > math.pi:
                delta -= 2.0 * math.pi
            while delta < -math.pi:
                delta += 2.0 * math.pi
            self.accumulated += delta

        self.previous_yaw = self.yaw

        turned = abs(self.accumulated)

        if turned >= self.target:
            self.running = False
            self.stop()
            return

        ### Ramp in and out, so the wheels do not break traction at either end;  ###
        ### a skid-steer slips enough while turning without being helped.        ###

        remaining = self.target - turned
        factor = max(min(1.0, min(turned, remaining) / self.ramp), 0.15)

        command = Twist()
        command.angular.z = self.speed * factor * self.sense
        self.publisher.publish(command)

    def run_once(self, index):
        """One repetition: spin, stop, ask what the floor says."""

        while self.yaw is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

        self.accumulated = 0.0
        self.previous_yaw = None
        self.running = True

        print("\n--- repetition %d of %d: %.1f turns %s ---"
              % (index, self.repetitions, self.turns, self.sense_name))
        print("    mark the robot's axis on the floor BEFORE it starts.")
        input("    Enter when the mark is down ")

        self.running = True
        limit = 3.0 * (self.target / max(self.speed, 1e-3)) + 30.0
        started = time.time()

        while self.running and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if time.time() - started > limit:
                self.running = False
                self.stop()
                print("\n  ABORTED after %.0f s. Odometry stalled or the robot is "
                      "blocked. Nothing recorded." % limit)
                return False

        self.stop()

        reported = math.degrees(abs(self.accumulated))

        print("\n  odometry says : %.2f deg  (%.3f turns)" % (reported, reported / 360.0))
        print("\n  Measure on the floor:")

        ### Asked as turns plus leftover so that nothing above 360 degrees has to
        ### be measured with a protractor. The total kept being typed into the
        ### leftover box instead, three times across two robots, which turns 1860
        ### degrees into 5 x 360 + 1860. A leftover of 360 or more cannot be a
        ### leftover, so it is refused rather than silently believed.

        turns_done = self.ask("    complete turns it actually did [whole number]: ")

        if turns_done is None:
            return False

        while True:
            leftover = self.ask("    angle left over AFTER those %d turns, under 360 [deg]: "
                                % int(turns_done))

            if leftover is None:
                return False

            if abs(leftover) < 360.0:
                break

            print("      %g is not a leftover, it is %.1f turns. If the total you"
                  % (leftover, abs(leftover) / 360.0))
            print("      measured is %g degrees, the leftover is %g."
                  % (leftover, leftover - int(turns_done) * 360.0))

        real = turns_done * 360.0 + leftover

        print("    -> total %.1f deg = %d turns + %.1f" % (real, int(turns_done), leftover))
        factor = real / reported if reported > 1e-6 else float("nan")

        print("  real          : %.2f deg" % real)
        print("  -> odometry reads %+.2f %% off" % (100.0 * (1.0 / factor - 1.0)))

        self.rows.append({
            "repeticion": index,
            "sentido": self.sense_name,
            "vueltas_pedidas": self.turns,
            "odom_grados": round(reported, 3),
            "real_grados": round(real, 2),
            "factor_rotacion": round(factor, 5),
        })

        return True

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

        factors = [r["factor_rotacion"] for r in self.rows]
        mean = sum(factors) / len(factors)
        spread = max(factors) - min(factors)

        write_rows(self.path_output, self.rows, append=True)

        print("\n" + "=" * 60)
        print("TEST B  —  ROTATION   (%d repetitions, %s)"
              % (len(self.rows), self.sense_name))
        print("=" * 60)
        print("  rotation factor : %.5f   (spread %.5f)" % (mean, spread))
        print("  odometry reads  : %+.2f %% off" % (100.0 * (1.0 / mean - 1.0)))
        print("\n  Put this in the bridge of THIS robot:")
        print("    -p rotation_scale:=%.5f" % mean)

        print("\n  Run it again with direction:=%s before trusting the number: a"
              % ("ccw" if self.sense_name == "cw" else "cw"))
        print("  factor that matches in both senses is a track-width error, which")
        print("  this corrects. One that differs is the two sides not matching,")
        print("  which it does not, and which the UMBmark square separates.")

        if spread > 0.02:
            print("\n  WARNING: the repetitions disagree by more than 2 %. A skid-steer")
            print("  slips differently on different surfaces; check the floor is the")
            print("  same and that nothing shifted.")

        print("\n  appended to %s" % self.path_output)
        print("=" * 60 + "\n")


def main():
    rclpy.init()
    node = RotationTest()

    try:
        for i in range(1, node.repetitions + 1):
            if not node.run_once(i):
                break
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
