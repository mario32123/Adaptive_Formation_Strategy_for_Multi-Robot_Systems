"""
Draft: how the control computer talks to the Pioneer robots.

The point of the drawing is the thing that is easy to assume and wrong: no ROS 2
runs on a robot. Each Pioneer serves two serial ports over TCP and nothing else,
so the wireless link carries SERIAL BYTES, not ROS messages, and every node of
the stack -- bridge, lidar driver, localisation, map and the mission itself --
runs on one computer. The control loop therefore closes over the network, which
is what makes the loop rate and the tunnels part of the method rather than
details of the installation.

Everything drawn here is read off the bring-up and the launch file:

    docs/bring_up_commands.md          the two socat services on each robot
    pioneer_aria_slam/launch/          the nodes, their parameters and rates
      pioneer_swarm.launch.py
    pioneer_aria_ros2_slam_bridge.cpp  the ARIA connection and the clamps

Output:
    figures/comms_architecture.png

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


HERE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

### The palette of the thesis, so that this can be promoted to a figure of the
### chapter without being redrawn. Commands travel down in blue and
### measurements travel up in orange, and the two are told apart by direction
### and by position as well as by hue.

COMMAND = "#2a78d6"
SENSING = "#eb6834"
LINK = "#7a4fbf"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

COMPUTER_FACE = "#eef4fc"
COMPUTER_EDGE = "#2a78d6"
LINK_FACE = "#f3effa"
LINK_EDGE = "#7a4fbf"
ROBOT_FACE = "#fdf0e9"
ROBOT_EDGE = "#eb6834"
NODE_FACE = "#ffffff"
NODE_EDGE = "#c9c9c4"

SIZE_BAND = 9.5
SIZE_NODE = 7.6
SIZE_BODY = 6.5
SIZE_WIRE = 6.2


def band(axes, y, height, face, edge, label):
    """
    One of the three layers the system is built in.

    The name sits in a margin on the left, turned on its side, so that the
    lanes the arrows travel in are never crossed by a heading. Laying the
    headings across the top of each band is what the first draft did, and the
    descending command arrow was written over by two of them.
    """
    axes.add_patch(FancyBboxPatch((2, y), 96, height,
                                  boxstyle="round,pad=0.0,rounding_size=1.2",
                                  facecolor=face, edgecolor=edge,
                                  linewidth=1.3, zorder=1))

    axes.plot([11.5, 11.5], [y + 1.6, y + height - 1.6], "-", color=edge,
              linewidth=0.8, alpha=0.45, zorder=2)

    axes.text(6.6, y + height / 2.0, label, rotation=90, ha="center",
              va="center", fontsize=SIZE_BAND, fontweight="bold", color=edge,
              zorder=4, linespacing=1.5)


def node(axes, x, y, width, height, title, body, face=NODE_FACE,
         edge=NODE_EDGE):
    """One process, with what it does under its name."""
    axes.add_patch(FancyBboxPatch((x, y), width, height,
                                  boxstyle="round,pad=0.0,rounding_size=0.7",
                                  facecolor=face, edgecolor=edge,
                                  linewidth=0.9, zorder=3))

    axes.text(x + width / 2.0, y + height - 1.4, title, ha="center", va="top",
              fontsize=SIZE_NODE, fontweight="bold", color=INK, zorder=4)

    axes.text(x + width / 2.0, y + height - 3.7, body, ha="center", va="top",
              fontsize=SIZE_BODY, color=INK_SOFT, zorder=4, linespacing=1.45)


def wire(axes, start, end, colour, label=None, side="right", dashed=False):
    """An arrow between two boxes, carrying the name of what travels on it."""
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                   mutation_scale=9, color=colour,
                                   linewidth=1.1, shrinkA=0.6, shrinkB=0.6,
                                   linestyle="--" if dashed else "-",
                                   zorder=5))

    if label is None:
        return

    mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    offsets = {"right": (1.2, 0), "left": (-1.2, 0),
               "above": (0, 1.0), "below": (0, -1.0)}
    align = {"right": ("left", "center"), "left": ("right", "center"),
             "above": ("center", "bottom"), "below": ("center", "top")}
    dx, dy = offsets[side]
    ha, va = align[side]

    axes.text(mid[0] + dx, mid[1] + dy, label, ha=ha, va=va,
              fontsize=SIZE_WIRE, color=colour, zorder=6,
              bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                        edgecolor="none", alpha=0.92))


def draw(axes):
    """The three layers, top to bottom, in the order the loop runs."""

    ### The sentence the figure exists for, as its own heading.

    axes.text(50, 98.2,
              "Every ROS 2 node runs on the control computer. "
              "The wireless link carries serial bytes, not ROS messages,\n"
              "so the control loop closes on the computer and not on any robot.",
              ha="center", va="top", fontsize=SIZE_BODY + 1.2, style="italic",
              color=INK, zorder=7, linespacing=1.5)

    ### ------------------------------------------- the control computer

    band(axes, 56, 39, COMPUTER_FACE, COMPUTER_EDGE,
         "Control computer")

    node(axes, 14, 82, 46, 10, "inspection_mission.py",
         "Formation Selector + Formation Controller\n"
         "10 Hz: reads three poses, publishes\none Twist per robot")

    node(axes, 64, 82, 31, 10, "RViz + map_server",
         "the map, and the operator's\nsingle 2D Pose Estimate\n"
         "at the start of a run")

    ### The three stacks are identical and differ only in their namespace, so
    ### one is drawn and the multiplicity is stated rather than repeated.

    axes.add_patch(FancyBboxPatch((14, 57), 81, 22,
                                  boxstyle="round,pad=0.0,rounding_size=0.9",
                                  facecolor="none", edgecolor=INK_SOFT,
                                  linewidth=0.9, linestyle=(0, (5, 3)),
                                  zorder=2))

    axes.text(22, 78.2, "x3, one namespace per robot", ha="left", va="top",
              fontsize=SIZE_BODY, style="italic", color=INK_SOFT, zorder=4)

    node(axes, 30, 67.5, 48, 8.4, "amcl",
         "localisation against the map, publishes map -> odom")

    node(axes, 15, 58, 32, 8.0, "bridge  (C++, ARIA)",
         "ArRobotConnector over TCP\nclamps 0.25 m/s and 0.8 rad/s, 20 Hz")

    node(axes, 55, 58, 38, 8.0, "rplidar_node",
         "reads the pty the tunnel exposes\nas /tmp/rplidar_<robot>")

    wire(axes, (17.5, 82), (17.5, 66), COMMAND, "cmd_vel", side="left")
    wire(axes, (54, 75.9), (54, 82), SENSING, "amcl_pose  +  TF map -> odom",
         side="left")
    wire(axes, (38, 66), (38, 67.5), SENSING, "odom,  TF odom -> base_link",
         side="right")
    wire(axes, (68, 66), (68, 67.5), SENSING, "scan", side="right")
    wire(axes, (72, 82), (72, 75.9), SENSING, "/map,  initialpose",
         side="right", dashed=True)

    ### --------------------------------------------------- the wireless link

    band(axes, 33, 17, LINK_FACE, LINK_EDGE, "Wi-Fi\n192.168.31.0/24")

    node(axes, 15, 36.5, 37, 9.0, "TCP  8101",
         "ARCOS packets, exactly as\nARIA writes them to a serial port")

    node(axes, 57, 36.5, 36, 9.0, "TCP  8102",
         "raw lidar bytes\n460 800 baud")

    wire(axes, (24, 58), (24, 45.5), COMMAND, "velocity", side="left")
    wire(axes, (42, 45.5), (42, 58), SENSING, "odometry, sonar", side="right")
    wire(axes, (70, 45.5), (70, 58), SENSING, "scan bytes", side="right")

    wire(axes, (24, 36.5), (24, 29), COMMAND)
    wire(axes, (42, 29), (42, 36.5), SENSING)
    wire(axes, (70, 29), (70, 36.5), SENSING)

    ### ------------------------------------------------------- the robot

    band(axes, 2, 27, ROBOT_FACE, ROBOT_EDGE,
         "Pioneer 3-AT   x3\nLEIA   LABROVIS   CIC\nno ROS 2 on board")

    node(axes, 15, 18.5, 78, 6.6, "socat   x2",
         "the only software running on the robot: two serial ports served over TCP")

    node(axes, 15, 4.5, 37, 11.0, "/dev/ttyS0    ARCOS firmware",
         "the wheel loop of the base, on the\nmicrocontroller: tracks the commanded\n"
         "velocity, counts the encoders,\nreads the sonar ring")

    node(axes, 57, 4.5, 36, 11.0, "/dev/ttyUSB0    RPLIDAR C1",
         "one scan plane, 0.15 m ahead\nof the turning centre")

    wire(axes, (24, 18.5), (24, 15.5), COMMAND)
    wire(axes, (42, 15.5), (42, 18.5), SENSING)
    wire(axes, (70, 15.5), (70, 18.5), SENSING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out", default=os.path.join(
        HERE, "figures", "comms_architecture.png"))
    args = parser.parse_args()

    figure = plt.figure(figsize=(9.0, 8.6))
    axes = figure.add_axes([0.01, 0.055, 0.98, 0.935])
    axes.set_xlim(0, 100)
    axes.set_ylim(0, 101)
    axes.axis("off")

    draw(axes)

    handles = [
        Line2D([], [], color=COMMAND, linewidth=1.6,
               label="commands, computer to robot"),
        Line2D([], [], color=SENSING, linewidth=1.6,
               label="measurements, robot to computer"),
        Line2D([], [], color=SENSING, linewidth=1.6, linestyle="--",
               label="map and the operator's initial pose"),
    ]

    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  fontsize=7.4, bbox_to_anchor=(0.5, 0.004),
                  handlelength=2.0, columnspacing=2.4)

    figure.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    print("  wrote %s" % args.out)
    plt.close(figure)


if __name__ == "__main__":
    main()
