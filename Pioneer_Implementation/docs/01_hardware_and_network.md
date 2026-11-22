# 1. Hardware and network

## The robots

The swarm is made of three Pioneer 3-AT robots. Each robot is a skid-steer base
of `0.64 x 0.56 m`, enclosed by a disc of `0.850 m` in diameter. Its ARCOS
firmware closes the wheel loop and accepts body velocities. The bridge of this
package clamps those commands to `0.25 m/s` and `0.8 rad/s`.

Each robot carries:

* an **onboard Linux computer**, connected to the base through a serial port
  (`/dev/ttyS0` in the campaign) and to the lidar through USB (`/dev/ttyUSB0`);
* a **SLAMTEC RPLIDAR C1** planar lidar at `460800` baud, mounted `0.15 m`
  forward, `0.02 m` to the left and `0.25 m` above the base frame, rotated by
  `180°`;
* the **sonar ring** of the Pioneer, published by the bridge but not used by
  the mission (`use_sonar:=false`).

Nothing of the control runs on the robots. The onboard computer only exposes the
two serial ports on the network.

| Robot | Role in the chain | Calibration (`config/robots/<name>.yaml`) |
| --- | --- | --- |
| LEIA | Leader | Gyro disabled, because its gyro is faulty. |
| LABROVIS | First follower | Gyro enabled, with a separate rotation factor for each direction, because its motors do not match. |
| CIC | Second follower, tail | Gyro enabled, no correction: it was measured and needed none. |

Mixing these files does not raise an error. It makes one robot believe things
about its odometry that are true of another, so check the names when a robot is
replaced.

## The control computer

One computer runs everything: the three ROS 2 stacks (one per robot, each with
its bridge, lidar driver and AMCL localization), the map server, RViz and the
mission. The campaign ran on Ubuntu 22.04 under WSL2 with ROS 2 Humble. The
mission runs at `10 Hz`, and every control cycle crosses the wireless network
twice: the poses come in and the velocity commands go out.

## Network layout

Each robot exposes two TCP ports:

| Port | Carries |
| --- | --- |
| `8101` | The base serial port: ARCOS packets, odometry and sonar in, velocity commands out. |
| `8102` | The lidar serial port. |

On the control computer, each lidar port is turned back into a local
pseudo-terminal, `/tmp/rplidar_<robot>`, that the standard `rplidar_ros` driver
opens as if the lidar were plugged in. The swarm launch file starts those
tunnels itself (document 4).

```
 robot (onboard computer)                         control computer
 ---------------------------------                ---------------------------------------------
 /dev/ttyS0   <-> socat TCP :8101  <== Wi-Fi ==>  bridge (ARIA) -> /<robot>/odom, /<robot>/cmd_vel
 /dev/ttyUSB0 <-> socat TCP :8102  <== Wi-Fi ==>  socat pty /tmp/rplidar_<robot> -> rplidar_node -> /<robot>/scan
                                                  amcl (per robot) -> map -> <robot>/odom
                                                  inspection_mission.py -> /<robot>/cmd_vel
```

## Robot-side services

Run on each robot, over `ssh`, one session per robot:

```bash
sudo socat TCP-LISTEN:8101,fork,reuseaddr /dev/ttyS0,raw,echo=0 &
sudo stty -F /dev/ttyUSB0 460800 raw -echo
sudo socat -d -d TCP-LISTEN:8102,fork,reuseaddr /dev/ttyUSB0,raw,echo=0 &
```

The options of one `socat` address are separated by commas with **no spaces**.
With spaces, `socat` reads several addresses and refuses to start.

Check from the control computer that all six ports answer before going further:

```bash
for ip in 192.168.31.100 192.168.31.248 192.168.31.247; do
  for p in 8101 8102; do
    timeout 3 bash -c "cat </dev/null >/dev/tcp/$ip/$p" \
      && echo "$ip:$p open" || echo "$ip:$p CLOSED"
  done
done
```

Replace the addresses with those of your robots. The launch files take them as
arguments (`leia_host:=`, `labrovis_host:=`, `cic_host:=`).

## Frames

One map, and one odometry tree per robot, so that no robot can claim another's
transforms:

```
map
 +-- leia/odom     -> leia/base_link     -> leia/laser
 +-- labrovis/odom -> labrovis/base_link -> labrovis/laser
 +-- cic/odom      -> cic/base_link      -> cic/laser
```

Each AMCL publishes `map -> <robot>/odom`. The bridges publish the rest. The
mission reads every pose from this tree; there is no ground truth and no marker
of any kind in the loop.
