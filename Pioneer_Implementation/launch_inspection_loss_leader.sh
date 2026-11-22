#!/bin/bash
### Experiment A.2: the swarm loses its leader and promotes a follower.
###
### LEIA is dropped at the moment the automation_laboratory station closes,
### which is the first station of the tour. The follower nearest the robot
### that failed takes the head of the chain, the other stays as the follower,
### and the pair runs the whole of the rest of the tour: two more stations and
### three legs.
###
### Why this room
### -------------
### The rule the methodology states is proximity to the failed leader, and in
### a chain of three that rule can only ever answer one thing while the chain
### is formed: the inner follower sits 1.643 m from the leader and the tail
### 2.324 m, so the inner one wins by construction. It is only at a station,
### with the robots scattered on their own surveyed points, that the geometry
### of the room decides. Measured on those poses:
###
###     automation     LEIA on south_west    CIC 1.377 m   LABROVIS 1.853 m
###     laboratorio_3  LEIA on middle_east   CIC 1.625 m   LABROVIS 1.277 m
###     vision         LEIA on south_east    CIC 3.680 m   LABROVIS 3.527 m
###
### So automation promotes the TAIL and laboratorio_3 promotes the inner link.
### Running the experiment in automation shows the criterion choosing the
### robot that the chain order would not have chosen, which is the only way
### to show it is choosing at all. Vision is no good for it: 0.153 m of margin
### is inside the 0.05 to 0.14 m of localisation scatter these poses carry, so
### the answer there is not reproducible between runs.
###
### Why at the close of the station
### -------------------------------
### Because the leader has by then inspected its own point, so nothing is
### stranded under a body nobody can move, and because the others are standing
### on their points, which is the geometry above. The swarm stops commanding
### LEIA the instant it goes blind and the bridge holds a robot that is given
### nothing within half a second, so the body ends up within centimetres of
### where it failed and that is what the rule measures against.
###
### Pass a run name as the first argument, otherwise the next free
### loss_leader_N is used. Every tuned number comes from inspection_params.sh,
### the same file the nominal tour and the follower-loss run read.

set -e

RUN_PREFIX=loss_leader
source "$(dirname "${BASH_SOURCE[0]}")/inspection_params.sh"

VICTIM=leia
WHERE=automation_laboratory

preflight "$STA" "$RTE" "$MAP" "$SEL" "$SEL_PAIR"

echo "losing  $VICTIM when the $WHERE station closes; expect CIC to take over"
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
