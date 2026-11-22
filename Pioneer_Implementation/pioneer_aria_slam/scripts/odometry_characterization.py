#!/usr/bin/env python3
"""
odometry_characterization.py

Measures how wrong the Pioneer's odometry is, using the laser as the reference,
and turns the result into the four alpha parameters AMCL asks for.

Why the laser can referee
-------------------------
Odometry and localisation disagree, and the disagreement is exactly the odom
frame sliding against the map frame. If odometry were perfect, map -> odom would
never move. Every correction SLAM or AMCL applies to it is odometry error that
has just been caught, so logging that transform while driving measures the error
without a tape measure and without stopping the robot.

What it estimates
-----------------
Between two samples the robot's motion is decomposed the way the differential
motion model of AMCL decomposes it (Thrun, Burgard and Fox, Probabilistic
Robotics, chapter 5): a rotation, a translation, a second rotation.

    rot1    turn to face where it is going
    trans   drive there
    rot2    turn to the final heading

The same decomposition is computed twice, once from odometry and once from the
localised pose, and the difference is the error of that increment. AMCL models
the variance of those errors as

    var(rot1)  = alpha1 * rot1^2  + alpha2 * trans^2
    var(trans) = alpha3 * trans^2 + alpha4 * (rot1^2 + rot2^2)
    var(rot2)  = alpha1 * rot2^2  + alpha2 * trans^2

so the alphas come out of a least-squares fit of the measured squared errors
against those regressors. No tuning by hand, no guessing.

Running it
----------
Drive the robot around with SLAM or localisation already running, covering
straights and turns, for a few minutes. Then stop this node with Ctrl+C.

    ros2 run pioneer_aria_slam odometry_characterization.py
    ros2 run pioneer_aria_slam odometry_characterization.py --ros-args \
        -p robot:=robot1 -p output:=/tmp/odom_robot1.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import math
import os

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

import tf2_ros


### Below this the displacement has no meaningful direction: atan2 over a few
### millimetres returns noise, and the decomposition then reports a rot1 and a
### rot2 that are large and cancel each other. The first run of this node
### produced 503 increments of about one centimetre whose rot1 and rot2 came out
### at +176 and -176 degrees, summing to 94 false turns and making every alpha
### meaningless. Under this threshold the whole heading change becomes the first
### rotation, which is how a turn on the spot should be described anyway.

TRANS_FOR_DIRECTION_M = 0.05


### A robot does not teleport. When the localised pose moves much further than
### the wheels say it did, something moved the estimate and not the robot: a
### "2D Pose Estimate" dropped in RViz, or the filter reconverging after one.
### Those increments describe the operator, not the odometry, and they are
### dropped as they arrive rather than being left for the fit to argue with.
###
### A run where several of these appeared read as AMCL steadily degrading, with
### the last quarter of it at a median of 0.331 and a ninetieth percentile of
### 4.669, when the robot and the filter were both fine.

JUMP_EXCESS_M = 0.25
JUMP_EXCESS_RAD = 0.35


def yaw_of(rotation):
    """
    Yaw of a quaternion, which is all a planar robot has.

    Arguments:

        rotation (Quaternion) = orientation

    Return:

        (Float) = yaw in radians
    """
    return math.atan2(
        2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z))


def wrap(angle):
    """
    Angle folded into -pi..pi, so a turn across the discontinuity does not read
    as a six radian error.

    Arguments:

        angle (Float) = radians

    Return:

        (Float) = the same angle in -pi..pi
    """
    return math.atan2(math.sin(angle), math.cos(angle))


def decompose(x0, y0, th0, x1, y1, th1):
    """
    Motion from one pose to the next, as the differential model splits it.

    Arguments:

        x0, y0, th0 (Float) = pose before
        x1, y1, th1 (Float) = pose after

    Return:

        (Float, Float, Float) = rot1, trans, rot2
    """
    dx, dy = x1 - x0, y1 - y0
    trans = math.hypot(dx, dy)

    ### Below the threshold the heading of the segment is noise, not a
    ### direction, so the whole change of heading becomes the first rotation and
    ### the translation is still reported, because its own error is still real.

    if trans < TRANS_FOR_DIRECTION_M:
        return wrap(th1 - th0), trans, 0.0

    rot1 = wrap(math.atan2(dy, dx) - th0)
    rot2 = wrap(th1 - th0 - rot1)

    return rot1, trans, rot2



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


class OdometryCharacterization(Node):

    def __init__(self):
        super().__init__("odometry_characterization")


        ### Numeric parameters are declared with dynamic typing so that -p turns:=5 and
        ### -p turns:=5.0 both work. Without it rclpy rejects the integer form against a
        ### float default, which is a confusing failure for something the command line
        ### cannot distinguish. Every read casts explicitly.
        self.declare_parameter("robot", "")
        self.declare_parameter("output", "odometry_characterization.csv")
        self.declare_parameter("rate_hz", 10.0,
                               ParameterDescriptor(dynamic_typing=True))

        ### A sample is only kept once the robot has moved enough that its own   ###
        ### error is larger than the noise of the localisation it is compared    ###
        ### against. At 0.05 m an increment carries about a millimetre of        ###
        ### odometry error while AMCL moves by centimetres, so the fit would     ###
        ### measure the particle filter instead of the wheels. 0.50 m is the     ###
        ### compromise: still plenty of samples in a ten minute drive, and the   ###
        ### odometry error is no longer the smaller term.                        ###

        self.declare_parameter("min_trans_m", 0.50,
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("min_rot_rad", 0.25,
                               ParameterDescriptor(dynamic_typing=True))

        prefix = self.get_parameter("robot").value
        prefix = (prefix + "/") if prefix else ""

        self.frame_map = prefix + "map"
        self.frame_odom = prefix + "odom"
        self.frame_base = prefix + "base_link"

        self.path_output = self.get_parameter("output").value
        self.min_trans = float(self.get_parameter("min_trans_m").value)
        self.min_rot = float(self.get_parameter("min_rot_rad").value)

        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)

        self.previous = None
        self.samples = []
        self.jumps = 0
        self.distance_total = 0.0
        self.rotation_total = 0.0

        period = 1.0 / float(self.get_parameter("rate_hz").value)
        self.timer = self.create_timer(period, self.step)

        self.get_logger().info(
            "Characterising %s against %s. Drive the robot: straights and turns, "
            "several minutes. Ctrl+C when done." % (self.frame_odom, self.frame_map))

    def pose_in(self, parent):
        """
        Pose of the base in a frame, or None while the transform is not there yet.

        Arguments:

            parent (String) = reference frame

        Return:

            (Float, Float, Float) or None = x, y, yaw
        """
        try:
            tf = self.buffer.lookup_transform(parent, self.frame_base,
                                              rclpy.time.Time())
        except tf2_ros.TransformException:
            return None

        return (tf.transform.translation.x,
                tf.transform.translation.y,
                yaw_of(tf.transform.rotation))

    def step(self):
        """One sample: both poses, and the increment since the last one."""

        pose_odom = self.pose_in(self.frame_odom)
        pose_map = self.pose_in(self.frame_map)

        if pose_odom is None or pose_map is None:
            return

        if self.previous is None:
            self.previous = (pose_odom, pose_map)
            return

        (ox0, oy0, oth0), (mx0, my0, mth0) = self.previous

        travelled = math.hypot(pose_odom[0] - ox0, pose_odom[1] - oy0)
        turned = abs(wrap(pose_odom[2] - oth0))

        ### Two kinds of increment, decided before anything is decomposed.
        ###
        ### DRIVING, once enough ground has been covered: the direction of the
        ### displacement is then a real direction and the full rot1/trans/rot2
        ### split means what the motion model says it means.
        ###
        ### TURNING, when the heading has moved a lot and the robot has barely
        ### left its place: the displacement has no direction to speak of, so the
        ### whole heading change becomes rot1 and rot2 is zero.
        ###
        ### Anything else keeps accumulating. The earlier version triggered on
        ### either threshold and decomposed the same way regardless, so a robot
        ### drifting a few degrees while driving was sampled every five
        ### centimetres: 86 % of those increments came out as a rot1 and a rot2
        ### of around +176 and -176 degrees cancelling each other, and only four
        ### increments in a whole run carried any information about driving.

        ### The trigger and the classifier are separate on purpose. Making the
        ### turn case require a small translation IN THE TRIGGER deadlocked it:
        ### a straight leg ends leaving some distance uncounted, and while the
        ### robot then spun on the spot that leftover never shrank, so the turn
        ### threshold could never be met and the whole spin went unsampled. Now
        ### either threshold fires the sample, and what it is called is decided
        ### afterwards, by how far it actually moved.

        if travelled < self.min_trans and turned < self.min_rot:
            return

        kind = "turn" if travelled < TRANS_FOR_DIRECTION_M else "drive"

        ### Checked before the increment is kept, so a repositioning does not
        ### become a sample and does not become the reference for the next one
        ### either: the increment after a jump is measured from where the robot
        ### really is.

        jump_trans = abs(math.hypot(pose_map[0] - mx0, pose_map[1] - my0) - travelled)
        jump_rot = abs(abs(wrap(pose_map[2] - mth0)) - turned)

        if jump_trans > JUMP_EXCESS_M or jump_rot > JUMP_EXCESS_RAD:
            self.previous = (pose_odom, pose_map)
            self.jumps += 1
            return

        self.previous = (pose_odom, pose_map)

        if kind == "drive":
            rot1_o, trans_o, rot2_o = decompose(ox0, oy0, oth0, *pose_odom)
            rot1_m, trans_m, rot2_m = decompose(mx0, my0, mth0, *pose_map)
        else:
            rot1_o = wrap(pose_odom[2] - oth0)
            trans_o = travelled
            rot2_o = 0.0
            rot1_m = wrap(pose_map[2] - mth0)
            trans_m = math.hypot(pose_map[0] - mx0, pose_map[1] - my0)
            rot2_m = 0.0

        self.distance_total += trans_o
        self.rotation_total += abs(rot1_o) + abs(rot2_o)

        self.samples.append({
            "tipo": kind,
            "rot1_odom": rot1_o, "trans_odom": trans_o, "rot2_odom": rot2_o,
            "rot1_map": rot1_m, "trans_map": trans_m, "rot2_map": rot2_m,
            "err_rot1": wrap(rot1_m - rot1_o),
            "err_trans": trans_m - trans_o,
            "err_rot2": wrap(rot2_m - rot2_o),
        })

    # ------------------------------------------------------------------ report

    def without_jumps(self, samples):
        """
        Samples with the localisation jumps taken out.

        AMCL does not drift, it corrects: when the filter reconverges the pose
        snaps, and that snap lands in the increment as a huge apparent error.
        One such increment showed the robot moving 8.4 times further than
        odometry said. Those are not odometry errors and they dominate a
        variance, so they are rejected on a median absolute deviation, which a
        few extreme values cannot drag along the way a mean would.

        Arguments:

            samples (List Dict) = every increment recorded

        Return:

            (List Dict) = the ones that describe odometry rather than the filter
        """
        def mad(values):
            middle = sorted(values)[len(values) // 2]
            spread = sorted(abs(v - middle) for v in values)[len(values) // 2]
            return middle, (spread or 1e-9) * 1.4826

        centre_t, scale_t = mad([x["err_trans"] for x in samples])
        centre_r, scale_r = mad([x["err_rot1"] for x in samples])

        return [x for x in samples
                if abs(x["err_trans"] - centre_t) < 5.0 * scale_t
                and abs(x["err_rot1"] - centre_r) < 5.0 * scale_r]

    def fit_alphas(self):
        """
        Least squares of the squared errors against the regressors of the model.

        Solved in closed form rather than with a library: two unknowns and a
        diagonal-ish normal equation, and it keeps the node free of scipy.

        Return:

            (Dict) = alpha1 to alpha4
        """
        def solve(targets, first, second):
            """Non-negative least squares of target = a*first + b*second."""
            s11 = sum(f * f for f in first)
            s22 = sum(s * s for s in second)
            s12 = sum(f * s for f, s in zip(first, second))
            t1 = sum(t * f for t, f in zip(targets, first))
            t2 = sum(t * s for t, s in zip(targets, second))

            determinant = s11 * s22 - s12 * s12

            if abs(determinant) < 1e-12:
                ### Not enough variety in the drive: one regressor explains      ###
                ### everything, so only the ratio it supports is reported.       ###
                a = t1 / s11 if s11 > 1e-12 else 0.0
                b = t2 / s22 if s22 > 1e-12 else 0.0
                return max(a, 0.0), max(b, 0.0)

            a = (t1 * s22 - t2 * s12) / determinant
            b = (t2 * s11 - t1 * s12) / determinant

            return max(a, 0.0), max(b, 0.0)

        kept = self.without_jumps(self.samples)

        rot_sq = ([s["rot1_odom"] ** 2 for s in kept]
                  + [s["rot2_odom"] ** 2 for s in kept])
        trans_sq = [s["trans_odom"] ** 2 for s in kept] * 2
        err_rot_sq = ([s["err_rot1"] ** 2 for s in kept]
                      + [s["err_rot2"] ** 2 for s in kept])

        alpha1, alpha2 = solve(err_rot_sq, rot_sq, trans_sq)

        err_trans_sq = [s["err_trans"] ** 2 for s in kept]
        trans_sq_1 = [s["trans_odom"] ** 2 for s in kept]
        rot_sum_sq = [s["rot1_odom"] ** 2 + s["rot2_odom"] ** 2 for s in kept]

        alpha3, alpha4 = solve(err_trans_sq, trans_sq_1, rot_sum_sq)

        return {"alpha1": alpha1, "alpha2": alpha2,
                "alpha3": alpha3, "alpha4": alpha4}

    def report(self):
        """Writes the samples and prints what to put in the AMCL parameters."""

        if len(self.samples) < 30:
            self.get_logger().warn(
                "Only %d samples. Drive longer: a few minutes with straights "
                "and turns." % len(self.samples))
            return

        write_rows(self.path_output, self.samples)

        alphas = self.fit_alphas()

        err_t = [abs(s["err_trans"]) for s in self.samples]
        err_r = [abs(s["err_rot1"]) + abs(s["err_rot2"]) for s in self.samples]

        print("\n" + "=" * 62)
        print("ODOMETRY CHARACTERISATION  (%d increments)" % len(self.samples))
        print("=" * 62)
        turning = sum(1 for x in self.samples if x["tipo"] == "turn")
        driving = len(self.samples) - turning

        print("  increments      : %d turning on the spot, %d translating"
              % (turning, driving))

        if self.jumps:
            print("  discarded       : %d where the localised pose moved much further"
                  % self.jumps)
            print("                    than the wheels did. A pose set by hand in RViz,")
            print("                    or the filter settling after one. Not odometry.")

        if driving < 30 or turning < 30:
            print("  WARNING: the fit needs both kinds. Drive again with more of the")
            print("  one that is short: long straights, and turns on the spot.")

        print("  driven          : %.1f m and %.1f rad (%.0f deg) of turning"
              % (self.distance_total, self.rotation_total,
                 math.degrees(self.rotation_total)))
        print("  translation error: %.4f m per increment on average, worst %.4f"
              % (sum(err_t) / len(err_t), max(err_t)))
        print("  heading error    : %.2f deg per increment on average, worst %.2f"
              % (math.degrees(sum(err_r) / len(err_r)), math.degrees(max(err_r))))

        if self.distance_total > 1e-6:
            print("  drift            : %.1f %% of distance driven"
                  % (100.0 * sum(err_t) / self.distance_total))

        ### Systematic component. The mean error is a bias, not noise: if the   ###
        ### wheels are smaller than the parameter says, odometry under-reports   ###
        ### every single increment and the mean comes out positive. Separating   ###
        ### it matters because a bias is corrected by recalibrating, while the   ###
        ### alphas only describe what is left over afterwards.                   ###

        sum_trans_o = sum(s["trans_odom"] for s in self.samples)
        sum_trans_m = sum(s["trans_map"] for s in self.samples)
        sum_rot_o = sum(abs(s["rot1_odom"]) + abs(s["rot2_odom"]) for s in self.samples)
        sum_rot_m = sum(abs(s["rot1_map"]) + abs(s["rot2_map"]) for s in self.samples)

        print("\n  SYSTEMATIC component, which recalibration removes:")

        if sum_trans_o > 1e-6:
            scale = sum_trans_m / sum_trans_o
            print("    distance scale   : %.4f   (odometry reads %+.2f %% off)"
                  % (scale, 100.0 * (scale - 1.0)))
            print("      -> DistConvFactor 0.46500 would become %.5f"
                  % (0.46500 * scale))

        if sum_rot_o > 1e-6:
            scale_rot = sum_rot_m / sum_rot_o
            print("    rotation scale   : %.4f   (odometry reads %+.2f %% off)"
                  % (scale_rot, 100.0 * (scale_rot - 1.0)))
            print("      -> effective wheelbase is off by the same factor")

        print("\n  Both numbers are measured against the laser, not against the")
        print("  floor. Confirm them with tests C and B before changing params.")

        print("\n  Put these in the amcl block of nav2_pioneer_params.yaml:\n")
        for key in ("alpha1", "alpha2", "alpha3", "alpha4"):
            print("    %s: %.4f" % (key, alphas[key]))
        print("    alpha5: 0.2        # unused by the differential model")

        print("\n  samples written to %s" % self.path_output)
        print("=" * 62 + "\n")


def main():
    rclpy.init()
    node = OdometryCharacterization()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
