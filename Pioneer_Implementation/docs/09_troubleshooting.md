# 9. Troubleshooting

## Nothing appears in RViz

The map is shown, `map_server` and the three `amcl` nodes report `active`, and
setting a pose estimate has no visible effect.

The lidars are missing. Without a scan AMCL never corrects, so there is no
`map -> <robot>/odom` transform, and nothing can be drawn in the `map` frame: no
laser, no particle cloud, no robot. An active lifecycle state means the node
started, not that it has data. Check, in this order:

```bash
ls -l /tmp/rplidar_*                       # three pseudo-terminals
ss -tnp | grep :8102                       # three lidar connections
ros2 topic hz /leia/scan                   # and /labrovis/scan, /cic/scan
ros2 run tf2_ros tf2_echo map leia/odom
```

Then check the robot-side services of document 1.

## A lidar stops after a restart

Stopping the stack leaves every lidar mid-stream, and the next `rplidar_node`
can die with `unexpected error, code: 80008000`, a serial timeout. It is not a
lidar fault and the robot does not need a reboot. Restart the lidar tunnel of
that robot, which reopens the serial port through the robot-side `fork`, then
the lidar node.

If a tunnel is restarted while the stack runs, the lidar node can stay attached
to the old, dead pseudo-terminal. Its transforms then fall behind and, because
the formation reads every robot from one transform tree, the whole swarm lags.
Restart that robot's lidar node as well.

## A base does not sync

The log shows `Syncing 0` or `Attempting to correct syncCount`. Two bridges are
talking to the same robot. The launch relaunches a bridge by itself after a few
seconds, so wait and check `ss -tnp | grep :8101` before starting one by hand.
A restarted bridge resets the odometry of its robot, so set its pose again in
RViz.

## The reserve robot is never admitted

* **Its localization uncertainty is too high.** The mission logs the reason.
  AMCL publishes a covariance only after the robot moves; drive it half a metre
  after setting its pose.
* **It is parked too far north.** The tail slot never comes within `1.20 m`.
  The log says how far the slot is.
* **It has no pose at all.** `cic is held in reserve but has no pose` means its
  stack is down or its pose was never set.

## The leader holds and a follower does not move

The log repeats `Holding the leader: <robot> is behind`, and the follower has
`v = 0`, `w = 0`.

Two rules are acting on each other. The leader waits while a follower is more
than `0.40 m` from the point it was sent to. A follower whose body overlaps
another body is stopped unconditionally, before any right-of-way rule, and has
no escape while a leg is being driven. If a follower ends up overlapping the
leader and far from its slot, each robot waits for the other. This is a known
limitation. It appeared only when a robot was admitted into a wall slot, a case
the admission test now prevents. Stop the run with `Ctrl+C`.

## A robot stops near a wall or a teammate

The contact gate stops a robot whose body comes within the body margin (`0.08 m`
in the campaign) of another body, and reverses it. A robot that has used its
reversing budget backs off until it can turn, looks for a place from which its
straight line passes the teammate more widely, drives there and tries again; two
attempts are allowed per point. A margin of `0.14 m`, the node default, stopped a
robot alongside a parked teammate in a passage that had room to spare, which is
why the campaign used `0.08 m`. The smaller margin is not free: localization
scatter is `0.04` to `0.08 m` per robot, so watch the robots.

## A run is missing its data

The samples are written only on a clean shutdown. A run stopped with `kill -9`,
or a terminal closed while it ran, leaves no `.csv`. Always stop with `Ctrl+C`.

## A run stops with a timeout

`<robot> did not reach <point> in 150 s` stops the mission. Look at the last
reason the log printed for that robot: a robot that hunts for a heading needs a
wider heading tolerance (argument 5), and one stopped by the contact gate needs
the station geometry checked with `plot_stations.py`.

## The odometry of one robot seems wrong

If the wheels report motion that the scan does not show, check the drivetrain.
The encoders sit on the motors, so a broken transmission still produces odometry:
the motor turns, the wheel does not. On one robot of the campaign the cause was
the pins of the drive pinions. The calibration tools of document 8 tell the two
apart.
