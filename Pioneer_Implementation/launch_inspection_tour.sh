#!/bin/bash
### Launch the full inspection tour, interactively.
###
### Runs in the foreground on purpose: the mission asks the operator to drive
### the leader to each dispatch point, waits for a keypress to start, and asks
### for the tape readings. All of that needs a terminal.
###
### The tour is a cycle and repeats: when the swarm comes back to
### vision_and_robotics and finishes that station, stop it with Ctrl+C. That
### writes the log. A kill -9 does not: the samples are held in memory and
### written on a clean shutdown.
###
### Pass a run name as the first argument, otherwise the next free tour_N is
### used, so a relaunch never overwrites a previous run. The rest of the
### arguments, and every tuned number, live in inspection_params.sh, which the
### fault-injection launchers read as well so that the runs stay comparable.

set -e

RUN_PREFIX=tour
source "$(dirname "${BASH_SOURCE[0]}")/inspection_params.sh"

preflight "$STA" "$RTE" "$MAP" "$SEL"

### The log is kept as well as shown, because the CSV holds what the swarm did
### and the log holds why: the phase it was in, the reason each robot was
### given, the tape readings, and whatever refused to happen. Reconstructing a
### run from the samples alone means guessing at all of that.
###
### tee ignores SIGINT on purpose. Ctrl+C reaches every process in the
### foreground group, and a tee that died first would drop the very lines that
### say whether the samples were written.

ros2 run pioneer_aria_slam inspection_mission.py --ros-args \
  -p enable:=true -p control_law:=bioinspired \
  -p leader:=leia -p followers:='[labrovis,cic]' \
  -p stations_yaml:="$STA" -p lab:="$LAB" -p station:=station_1 \
  -p body_margin_m:="$MARGIN" -p leg_timeout_s:="$TIMEOUT" \
  -p heading_tolerance_rad:="$HEADING" -p arrive_tolerance_m:="$ARRIVE" \
  -p formation_dwell_s:="$DWELL" \
  -p routes_yaml:="$RTE" -p use_sonar:=false \
  -p weights_csv:="$SEL" -p weights_key:=PSO_3robots -p map_yaml:="$MAP" \
  -p log_csv:="formation_data/${RUN}.csv" 2>&1 | { trap "" INT; tee "$LOG"; }

score_run
