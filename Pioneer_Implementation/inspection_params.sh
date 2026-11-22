### Everything the inspection launchers share.
###
### Sourced, never run. It is here so that the nominal campaign and the
### fault-injection runs cannot drift apart: the five tours of 2026-11-13 and
### the runs that lose a robot are meant to be compared against each other, and
### a margin or a timeout that differs between them by accident would make that
### comparison meaningless. One file, one set of numbers.
###
### The caller sets RUN_PREFIX before sourcing, so each experiment names its
### runs apart. Positional arguments keep the meaning they had in
### launch_inspection_tour.sh and reach this file unchanged, because sourcing
### does not create a new argument list:
###
###     $1 run name   $2 room   $3 margin   $4 timeout
###     $5 heading    $6 arrival tolerance  $7 close-up dwell

### Everything is resolved from where this file lives, so a clone works
### wherever it is placed. The colcon workspace is this directory, and the
### runs are written to formation_data/ beside it.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
cd "$HERE"
mkdir -p formation_data

source /opt/ros/humble/setup.bash
source install/setup.bash

### So the prompts appear as they are written instead of sitting in a buffer.
export PYTHONUNBUFFERED=1

STA=$PWD/pioneer_aria_slam/config/inspection_points.yaml
RTE=$PWD/pioneer_aria_slam/config/tour_routes.yaml
MAP=$PWD/pioneer_aria_slam/maps/mapa_pioneer_2026_10_04_edit.yaml
SEL=$REPO/Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO_3robots.csv

### The network of a swarm of two. The admissibility thresholds scale with the
### size of the chain -- 3.599 m of free span along an axis for three robots
### against 2.437 m for a pair -- so a swarm that loses a robot and keeps
### reading the three-robot policy goes on refusing shapes its body now fits.
### Unused by a run that never changes size.
SEL_PAIR=$REPO/Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO_2robots.csv

### The room the swarm is standing in. The default is read out of the route
### file rather than written here, because on 2026-11-12 the tour was reordered
### to start at automation_laboratory and this line still named
### vision_and_robotics, so the mission refused the run. Reading starts_at means
### replanning the tour cannot leave a stale room behind. Standing anywhere
### other than starts_at needs resume_mid_tour:=true as well, which the mission
### refuses to assume.
LAB=${2:-$(sed -n 's/^starts_at:[[:space:]]*//p' "$RTE" | head -1)}

### The contact gate: how much body-to-body air a robot keeps from a parked
### teammate before it stops dead. The node's own default is 0.14 m and that is
### what stopped tour 20 at laboratorio_3: LABROVIS came alongside LEIA with
### 0.10 m of air, 0.04 m short, backed out its 0.25 m allowance and then stood
### still for 50 s with 0.97 m left to drive. There was 2.24 m of free floor
### between LEIA's centre and the west wall at that spot, so the room was never
### the problem; the law crept past instead of going round, and the gate then
### froze it where it crept to.
###
### 0.08 m leaves the gate in place with daylight under the figure that failed.
### It is NOT free: the amcl scatter on these poses is 0.04 to 0.08 m per robot,
### so 0.08 m of commanded air can be contact on a bad estimate. Watch them.
### Pass a third argument to change it, or 0.14 to put it back.
MARGIN=${3:-0.08}

### How long a robot gets to reach one point before the mission gives up. The
### node's default is 90 s and tour 20 lost on it by four tenths of a second:
### LABROVIS came unstuck at 89.9 s, already doing 0.25 m/s with 0.97 m left,
### and the timer fired on the next cycle. The timeout is there to stop a run
### that is truly wedged, and a robot that spends two minutes on one point is
### worth watching, but it should not cut off one that is moving again.
TIMEOUT=${4:-150}

### How near the recorded heading a robot has to be before it counts as on its
### point. The node's default is 0.10 rad, 5.7 degrees, and in tour 21 LEIA
### spent 96 of its 128 s on middle_east hunting for it: the position error was
### already 0.06 to 0.10 m, well inside arrive_tolerance_m, and the yaw swung
### between -32 and +39 degrees with the command pinned at the 0.6 rad/s clamp
### the whole time. It never entered a 5.7 degree window and never would have.
###
### Two things make that window unreachable here. The turn saturates above 0.4
### rad of error, so the robot arrives at the window already turning at full
### rate and carries past it; and laboratorio_3 is the room where the node
### itself warns that one axis cannot be seen and raises its own localisation
### limit from 0.35 to 0.70 m, so the yaw it is chasing is partly noise.
###
### 0.35 rad is 20 degrees. An inspection heading says which way the robot
### looks, and 20 degrees is well inside what that needs. Set it back to 0.10
### with a fifth argument if a station ever needs the pose held tighter.
HEADING=${5:-0.35}

### Position tolerance on the point. Raised a little for the same station, but
### it was NOT the cause of the hunting above: LEIA was inside the old 0.12 m
### for the whole 96 s.
ARRIVE=${6:-0.15}

### How long the swarm is held closed up on each dispatch point before the
### robots are sent to their inspection points. 30 s is what n-gone needs: the
### selector asks for it at the vision and robotics dispatch pose and it fits
### there with 0.74 m in the tightest slot, but adopting it can take the whole
### relax_wait_s = 20 s when the followers do not confirm it themselves. Tour
### 21 gave that phase 0.06 s and recorded n-gone 0.0 % with the selector
### asking 33 times. 0.0 restores that.
DWELL=${7:-30}

### The run name. A fault-injection run is NOT called tour_N: mixed into the
### same directory as the nominal campaign, a glob over tour_*.csv would score
### a run whose swarm lost a robot halfway as if it were one of the five.
RUN_PREFIX=${RUN_PREFIX:-tour}

if [ -n "$1" ]; then
    RUN="$1"
else
    N=1
    while [ -e "formation_data/${RUN_PREFIX}_${N}.csv" ]; do N=$((N + 1)); done
    RUN="${RUN_PREFIX}_${N}"
fi

LOG="formation_data/${RUN}.log"

### Everything the mission reads, checked before a robot is asked to move.
preflight() {
    for f in "$@"; do
        [ -f "$f" ] || { echo "missing: $f"; exit 1; }
    done

    echo "run      $RUN"
    echo "samples  formation_data/${RUN}.csv   (written on Ctrl+C, NOT on kill -9)"
    echo "log      $LOG"
    echo "starting $LAB"
    echo
}

### Score the run while the operator is still standing there, so a run that
### produced nothing usable is known now and not a week later. It reads the
### samples and writes beside them; it drives nothing and cannot disturb a
### robot, and if it fails the samples and the log are already on disk.
score_run() {
    echo
    echo "samples  formation_data/${RUN}.csv"
    echo "log      $LOG"

    if [ -s "formation_data/${RUN}.csv" ]; then
        echo
        echo "scoring the run..."
        python3 pioneer_aria_slam/scripts/compute_metrics.py \
            "formation_data/${RUN}.csv" || echo "  metrics failed; the samples are safe"
    fi
}
