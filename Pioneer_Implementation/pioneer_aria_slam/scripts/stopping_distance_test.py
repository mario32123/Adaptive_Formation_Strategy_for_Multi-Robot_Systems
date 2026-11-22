#!/usr/bin/env python3
"""
stopping_distance_test.py

How far a Pioneer keeps going after it is told to stop.

Why this number is needed
-------------------------
The reactive avoidance reacts at a distance, and that distance is not a free
parameter: it has to cover the robot body, the step the control loop takes to
notice, and whatever the robot travels after the command to stop. Everything
else about the avoidance was decided offline. This is the one number the floor
has to supply, and until it is measured the reaction distance of 0.40 m rests
on an estimate.

The EVA this law was tuned on is a disc of 0.11 m that stops almost on the spot.
A Pioneer 3-AT with its batteries is an order of magnitude heavier, and nothing
in the simulation knows that.

What is measured
----------------
The robot is driven up to a commanded speed, held there until the odometry says
it is steady, and then told to stop. What counts is the distance from the
instant the zero is published to the instant the wheels are still, read from the
odometry, which is calibrated to about 0.4 % and needs no tape.

Several speeds, because the answer is not one number: if it grows with the
square of the speed the robot is braking, and if it grows linearly it is mostly
latency. The avoidance only needs the value at the speed it drives at, but the
shape says which of the two is being measured.

Safety
------
The robot drives forward. It needs a clear run of `run_up_m` plus a couple of
metres, and it refuses to start without `enable`. Ctrl+C stops it and writes
whatever was measured.

Usage:
    ros2 run pioneer_aria_slam stopping_distance_test.py --ros-args \
        -p robot:=labrovis -p enable:=true \
        -p log_csv:=calibration_data/stopping_labrovis.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import os
import signal
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from formation_pilot import write_rows


class StoppingDistance(Node):

    def __init__(self):
        super().__init__("stopping_distance_test")

        text = ParameterDescriptor(dynamic_typing=True)

        self.declare_parameter("robot", "labrovis", text)
        self.declare_parameter("speeds", [0.10, 0.15, 0.20, 0.25], text)
        self.declare_parameter("repetitions", 3, text)
        self.declare_parameter("run_up_m", 1.5, text)

        ### Twelve runs in a row all driving forward walk the robot down the
        ### corridor and into its far wall. It returns to where each run began
        ### instead, so the whole campaign fits in the length of one run plus a
        ### margin, and nobody has to carry it back between measurements.

        self.declare_parameter("return_speed_ms", 0.12, text)
        self.declare_parameter("return_tolerance_m", 0.05, text)
        self.declare_parameter("steady_s", 1.0, text)
        self.declare_parameter("still_speed_ms", 0.01, text)
        self.declare_parameter("still_s", 0.5, text)
        self.declare_parameter("rate_hz", 50.0, text)
        self.declare_parameter("enable", False, text)
        self.declare_parameter("log_csv", "", text)

        get = lambda name: self.get_parameter(name).value

        self.robot = str(get("robot"))
        self.speeds = [float(v) for v in get("speeds")]
        self.repetitions = int(get("repetitions"))
        self.run_up = float(get("run_up_m"))
        self.return_speed = float(get("return_speed_ms"))
        self.return_tolerance = float(get("return_tolerance_m"))
        self.steady_s = float(get("steady_s"))
        self.still_speed = float(get("still_speed_ms"))
        self.still_s = float(get("still_s"))
        self.rate_hz = float(get("rate_hz"))
        self.enabled = bool(get("enable"))
        self.log_path = str(get("log_csv"))

        self.plan = [(v, r) for v in self.speeds for r in range(self.repetitions)]
        self.index = 0

        self.phase = "waiting"
        self.phase_started = time.time()
        self.steady_since = None
        self.still_since = None
        self.brake_at = None
        self.peak_speed = 0.0
        self.run_start = None

        self.position = None
        self.speed = 0.0
        self.travelled = 0.0
        self.results = []
        self.stopping = False

        self.create_subscription(Odometry, "/%s/odom" % self.robot, self.on_odom, 20)
        self.command = self.create_publisher(Twist, "/%s/cmd_vel" % self.robot, 10)

        self.get_logger().info(
            "Stopping distance on %s: %d runs, speeds %s, %d repetitions."
            % (self.robot, len(self.plan),
               ", ".join("%.2f" % v for v in self.speeds), self.repetitions))
        self.get_logger().info(
            "Each run needs %.1f m of run-up plus the stop. Keep the lane clear."
            % self.run_up)

        if not self.enabled:
            self.get_logger().warn(
                "enable is false, so the robot will NOT move. Pass "
                "-p enable:=true once the lane is clear.")

        self.create_timer(1.0 / self.rate_hz, self.step)

    # ------------------------------------------------------------ callbacks

    def on_odom(self, message):
        here = (message.pose.pose.position.x, message.pose.pose.position.y)

        if self.position is not None:
            self.travelled += math.hypot(here[0] - self.position[0],
                                         here[1] - self.position[1])

        self.position = here

        ### The reported twist is what the base says it is doing, which is the
        ### signal that tells us the wheels have actually stopped.

        self.speed = math.hypot(message.twist.twist.linear.x,
                                message.twist.twist.linear.y)

    # ----------------------------------------------------------------- step

    def drive(self, speed):
        twist = Twist()
        twist.linear.x = speed
        self.command.publish(twist)

    def step(self):
        if self.phase == "done" or self.position is None:
            self.command.publish(Twist())
            return

        if not self.enabled:
            self.command.publish(Twist())
            return

        speed, repetition = self.plan[self.index]

        if self.phase == "waiting":
            self.get_logger().info("Run %d/%d: %.2f m/s, repetition %d"
                                   % (self.index + 1, len(self.plan), speed,
                                      repetition + 1))
            self.phase = "run up"
            self.phase_started = time.time()
            self.travelled = 0.0
            self.steady_since = None
            self.peak_speed = 0.0
            self.run_start = self.position
            return

        if self.phase == "returning":
            back = math.hypot(self.position[0] - self.run_start[0],
                              self.position[1] - self.run_start[1])

            if back <= self.return_tolerance or time.time() - self.phase_started > 40.0:
                self.command.publish(Twist())
                if back > self.return_tolerance:
                    self.get_logger().warn(
                        "  it did not get back to the start, %.2f m short." % back)
                self.phase = "waiting"
                return

            ### Straight back along its own axis. Nothing is measured here, so a
            ### gentle speed is enough and keeps the reverse leg undramatic.

            twist = Twist()
            twist.linear.x = -self.return_speed
            self.command.publish(twist)
            return

        if self.phase == "run up":
            self.drive(speed)
            self.peak_speed = max(self.peak_speed, self.speed)

            ### Steady means the base reports the speed it was asked for, not
            ### that a stopwatch ran out: a robot still accelerating would give
            ### a stopping distance for a speed it never reached.

            if self.speed >= 0.9 * speed:
                if self.steady_since is None:
                    self.steady_since = time.time()
                if time.time() - self.steady_since >= self.steady_s:
                    self.brake()
                    return
            else:
                self.steady_since = None

            if self.travelled > self.run_up:
                if self.steady_since is None:
                    self.get_logger().warn(
                        "  %.2f m/s was never reached in %.1f m; braking anyway."
                        % (speed, self.run_up))
                self.brake()
            return

        if self.phase == "braking":
            self.command.publish(Twist())

            if self.speed <= self.still_speed:
                if self.still_since is None:
                    self.still_since = time.time()
                if time.time() - self.still_since >= self.still_s:
                    self.finish_run(speed, repetition)
            else:
                self.still_since = None

            if time.time() - self.phase_started > 10.0:
                self.get_logger().warn("  it did not report standstill in 10 s.")
                self.finish_run(speed, repetition)

    def brake(self):
        self.command.publish(Twist())
        self.brake_at = self.travelled
        self.phase = "braking"
        self.phase_started = time.time()
        self.still_since = None

    def finish_run(self, speed, repetition):
        distance = self.travelled - self.brake_at

        self.results.append({
            "robot": self.robot,
            "commanded_ms": round(speed, 3),
            "repetition": repetition + 1,
            "peak_reported_ms": round(self.peak_speed, 4),
            "stopping_distance_m": round(distance, 4),
        })

        self.get_logger().info(
            "  reached %.3f m/s, stopped in %.3f m"
            % (self.peak_speed, distance))

        self.index += 1

        if self.index >= len(self.plan):
            self.phase = "done"
            self.report()
            self.stopping = True
            return

        self.get_logger().info("  returning %.2f m to the start of the run" % self.travelled)
        self.phase = "returning"
        self.phase_started = time.time()

    # --------------------------------------------------------------- output

    def report(self):
        print("\n" + "=" * 64)
        print("STOPPING DISTANCE, %s" % self.robot)
        print("=" * 64)
        print("  %-12s %-10s %12s %12s" % ("commanded", "reached", "stop (m)", "spread"))

        by_speed = {}
        for row in self.results:
            by_speed.setdefault(row["commanded_ms"], []).append(row)

        for speed in sorted(by_speed):
            rows = by_speed[speed]
            stops = [r["stopping_distance_m"] for r in rows]
            reached = [r["peak_reported_ms"] for r in rows]
            print("  %-12.2f %-10.3f %12.3f %12.3f" % (
                speed, sum(reached) / len(reached),
                sum(stops) / len(stops), max(stops) - min(stops)))

        print("-" * 64)

        fastest = max(by_speed)
        worst = max(r["stopping_distance_m"] for r in by_speed[fastest])

        ### The law compares against h = distance - body radius, so h is already
        ### the clearance from the carcass to the obstacle. Adding the radius
        ### back in counts it twice, which the first version of this report did.

        reaction = fastest * 0.05
        needed = reaction + worst

        print("  At the fastest speed tested the worst stop was %.3f m." % worst)
        print("  The reaction distance is compared against the clearance from")
        print("  the body, so it has to cover one control step at that speed")
        print("  plus the stop, and nothing else: %.3f + %.3f = %.3f m."
              % (reaction, worst, needed))
        print()
        print("  INFLUENCE_AVOIDANCE_M is 0.40 m, which leaves %.3f m of margin."
              % (0.40 - needed) if needed < 0.40 else
              "  INFLUENCE_AVOIDANCE_M is 0.40 m, which is %.3f m SHORT."
              % (needed - 0.40))

        ### Worst case rather than mean, because the reaction distance has to
        ### cover the bad stop and not the typical one.

        spread = max(by_speed[fastest], key=lambda r: r["stopping_distance_m"])
        tightest = min(by_speed[fastest], key=lambda r: r["stopping_distance_m"])
        print("  Spread at that speed: %.3f m to %.3f m over %d repetitions."
              % (tightest["stopping_distance_m"], spread["stopping_distance_m"],
                 len(by_speed[fastest])))

        ### Linear in v means latency; quadratic means braking. It decides
        ### whether driving slower buys as much as it looks like it should.

        ratios = []
        for speed in sorted(by_speed):
            rows = by_speed[speed]
            reached = sum(r["peak_reported_ms"] for r in rows) / len(rows)
            stop = sum(r["stopping_distance_m"] for r in rows) / len(rows)
            if reached > 1e-6:
                ratios.append(stop / reached)
        if len(ratios) > 1:
            print("  Stop over speed, per tier: %s s."
                  % ", ".join("%.2f" % r for r in ratios))
            print("  Constant means latency, growing means braking.")
        print("=" * 64 + "\n")

    def finish(self):
        try:
            for _ in range(5):
                self.command.publish(Twist())
                time.sleep(0.02)
        except Exception as problem:
            self.get_logger().error("could not publish the stop: %s" % problem)

        if self.results and self.phase != "done":
            self.report()

        if self.log_path and self.results:
            if write_rows(self.log_path, self.results):
                self.get_logger().info("%d runs written to %s"
                                       % (len(self.results), self.log_path))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = StoppingDistance()

    def requested_stop(signum, frame):
        node.stopping = True

    signal.signal(signal.SIGINT, requested_stop)
    signal.signal(signal.SIGTERM, requested_stop)

    try:
        while rclpy.ok() and not node.stopping:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
