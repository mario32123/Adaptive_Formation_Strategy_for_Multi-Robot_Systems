#!/bin/bash
### Experiment A: the swarm loses a follower and finishes the tour anyway.
###
### CIC is dropped from the swarm at the moment the laboratorio_3 station
### closes. From then on LEIA and LABROVIS carry the mission on their own:
### they regroup as a pair, run the remaining legs, and at every station that
### follows, the point that was CIC's is covered by LABROVIS in a pass of its
### own, after the first inspection window and with its own tape reading.
###
### Why the loss happens at the close of the station and not on arrival
### -------------------------------------------------------------------
### Because a robot that fails on its own inspection point is parked on top of
### it, and no survivor can then be sent there. Dropping CIC once it has
### inspected middle_west leaves no point stranded under a body that cannot be
### moved, and leaves the corpse inside a room rather than in the corridor:
### the corridor into laboratorio_3 holds a free span of about 1.65 m, and a
### Pioneer stopped in the middle of it leaves 0.545 m to each wall against a
### body 0.56 m wide. Nothing gets past that.
###
### What is simulated and what is not
### ---------------------------------
### Only the cause. lose_robot puts CIC into the node's blind set, the
### transform lookup starts returning None for it, and the swarm then finds it
### lost through the same watch that a killed namespace or a dropped network
### link would trip. Nothing downstream knows the difference. CIC is stopped
### with a zero velocity before it is dropped and is left powered and parked,
### and its last pose is kept so the others drive around it.
###
### Everything in this swarm runs on the operator's own machine, so a loss
### that is real rather than injected needs no keyboard on the robot either:
### killing the cic namespace from another terminal severs the socat that is
### the link, and this same code handles it. Worth doing once as confirmation
### after the injected runs work.
###
### Pass a run name as the first argument, otherwise the next free
### loss_follower_N is used. Every tuned number comes from
### inspection_params.sh, the same file the nominal tour reads, so the two are
### comparable.

set -e

RUN_PREFIX=loss_follower
source "$(dirname "${BASH_SOURCE[0]}")/inspection_params.sh"

VICTIM=cic
WHERE=laboratorio_3

preflight "$STA" "$RTE" "$MAP" "$SEL" "$SEL_PAIR"

echo "losing  $VICTIM when the $WHERE station closes"
echo

ros2 run pioneer_aria_slam inspection_mission.py --ros-args \
  -p enable:=true -p control_law:=bioinspired \
  -p leader:=leia -p followers:='[labrovis,cic]' \
  -p stations_yaml:="$STA" -p lab:="$LAB" -p station:=station_1 \
  -p body_margin_m:="$MARGIN" -p leg_timeout_s:="$TIMEOUT" \
  -p heading_tolerance_rad:="$HEADING" -p arrive_tolerance_m:="$ARRIVE" \
  -p formation_dwell_s:="$DWELL" \
  -p lose_robot:="$VICTIM" -p lose_at:="$WHERE" -p lost_after_s:=5.0 \
  -p routes_yaml:="$RTE" -p use_sonar:=false \
  -p weights_csv:="$SEL" -p weights_key:=PSO_3robots \
  -p weights_csv_pair:="$SEL_PAIR" -p weights_key_pair:=PSO_2robots \
  -p map_yaml:="$MAP" \
  -p log_csv:="formation_data/${RUN}.csv" 2>&1 | { trap "" INT; tee "$LOG"; }

score_run
