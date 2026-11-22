#!/bin/bash
### Experiment B: the swarm gains a robot it did not start with.
###
### The run begins as a PAIR -- LEIA leading, LABROVIS following -- and does
### the automation laboratory station two-handed, which means one of its three
### points is covered in a second pass exactly as it is when a robot is lost.
### CIC is parked off the route and is admitted at the tail as the pair turns
### south into the corridor on leg 1. Laboratory 3 and vision and robotics
### then run as a full chain of three.
###
### Why this is the experiment and not the reverse of A
### ---------------------------------------------------
### A and A.2 both demonstrate the same capability: the swarm survives
### shrinking. Growing is a different claim, and the part of the controller it
### tests is the part shrinking never touches -- the admissibility thresholds
### have to scale UP. A chain of three needs 3.599 m of free span along an axis
### where a pair needs 2.437 m, so a swarm that grows while still reading the
### pair's network accepts shapes its body no longer fits. That is the failure
### this run exists to show does not happen.
###
### What runs join_1 and join_2 showed, on 2026-11-15
### --------------------------------------------------
### join_1 admitted CIC on the EAST-WEST stretch of leg 1 and deadlocked the
### swarm. Everything about the admission worked -- 2.99 m from the leader,
### sigma 0.06 m, crew rebuilt, three-robot network loaded, leader holding for
### the tail -- but nothing tested the place the robot was admitted INTO. On
### that stretch the route pins the chain to Line_x, and the tail slot of a
### chain of THREE lands at (13.93, 0.39) and (12.94, 0.97), both inside the
### block east of the corridor, 0.00 m of clearance. CIC was given a slot
### 4.68 m away through a wall, set off across the leader's nose, clipped the
### corner of the block, and stopped 0.555 m from LEIA where the contact gate
### holds a robot. The leader was already stopped waiting for the tail.
###
### join_2 added the slot test and CIC was never admitted at all. Two reasons,
### and the second is the one that matters:
###
###   it was parked in join_1's place. Reconstructed from the refusals, which
###   carry the distance to the leader and to the slot: eighteen independent
###   solutions, all at (9.76, 2.74) within three centimetres.
###
###   the side the chain is laid on is a HISTORY, not a direction. The shape
###   comes from the route, but which side is "behind" comes from
###   update_direction, which will only reverse a sign after the leader has
###   committed sign_commit_m, 1.20 m, in the new sense. Leg 1 starts by
###   going NORTH out of the automation regroup, so sign_y is +1 when the
###   swarm turns south into the corridor, and it stays +1 until the leader
###   is a metre and a fifth down it. For that metre the slots are laid
###   AHEAD of the leader. Measured in join_2: the follower offset was
###   (0.00, -1.16) from t=287.6 to t=307.6 and flipped to (0.00, +1.16) at
###   t=310.1, with the leader at y = -0.63.
###
### That costs a formed swarm nothing, because in convoy the followers retrace
### the track and not the slot: LABROVIS carried a 2.27 m formation error
### through the whole of it and snapped back to 0.08 m when the sign flipped.
### It costs a JOIN everything, because the join reads the slot.
###
### So the parking pose is not chosen against the route's direction. It is
### chosen against where the slot actually is once the sign has settled, which
### is a metre and a fifth into the corridor and not at its mouth.
###
### Where CIC goes, and why there
### -----------------------------
### Park it at
###
###     x = 8.20 m    y = 2.20 m    heading -90 degrees, facing south
###
### and it does NOT have to be exact. See the tolerance below.
###
### IN the mouth of the long corridor, north of the turn, on the line the tail
### slot sweeps down. Drawn in figures/join_point.png, redrawn from the map
### and the route by
###
###     python3 pioneer_aria_slam/scripts/plot_join_point.py
###
### which simulates update_direction as well as the route and prints these
### same numbers, so the two cannot drift apart:
###
###     clearance to the nearest obstacle        1.00 m
###     distance to leg 1, the pair's only path  1.54 m
###                        before the join
###     admitted when the leader reaches         (8.14, -0.79)
###     the slot it takes                        (8.14, 1.53), 0.67 m away
###
### How exact it has to be
### ----------------------
### Not very, and this is worth knowing on the floor. The moment of the join
### is not set by where the robot stands: it is set by the sign settling,
### which happens with the leader at about (8.14, -0.79) whatever the reserve
### is doing. At that instant the tail slot is (8.14, 1.53), and anything
### within join_slot_m of it that can also see the leader inside
### join_radius_m is let in. So the question is only whether the robot is
### inside a 1.20 m circle about (8.14, 1.53).
###
### Swept against the map, the route and the pair's own path, the places that
### are ALL of standable, let in, and never within 1.05 m of a passing robot
### make a patch roughly
###
###     x from 7.60 to 8.90     y from 1.40 to 2.70
###
### which is 1.3 m across at its widest. (8.20, 2.20) is the middle of it, so
### there is about half a metre of slack in every direction. Half a metre is
### more than the pose can be out by after a reseed, so pacing it out is
### enough; there is nothing to measure.
###
### The two edges are different failures and only one of them is quiet.
### North of y = 2.70 the slot never comes within 1.20 m and the robot is
### simply never let in, which the log says. South of about y = 1.40 the
### robot is let in, but it is standing where the pair turns the corner and
### drives through: at y = 1.00 the leader's own path passes 0.72 m away,
### inside the 0.85 m at which two of these bodies touch. Err north.
###
### Replayed against the poses and the signs join_2 actually recorded, rather
### than against the plan, a robot standing here is admitted with the leader
### at (8.12, -0.42) and its slot 0.02 m away. The same replay says the two
### earlier choices would not have worked: (9.76, 2.74), where it stood, never
### gets nearer than 1.83 m, and (8.30, 2.70) reaches its slot only when the
### leader is already 3.12 m off, which the old 3.0 m radius would have shut
### out by 12 cm. Hence 4.0 m below. The slot test is the real gate now and
### the radius is only there to say the swarm is in the room.
###
### 1.34 m off the pair's path is enough: the law bends from 1.05 m between
### centres and is hard at 0.90 m, so the pair never feels the parked body as
### it turns the corner. LABROVIS comes down the corridor behind the leader
### and passes no nearer than that.
###
### The pose IS on leg 2, which comes back up this corridor later. That is not
### a conflict: by then CIC is the tail of the chain and the floor is simply
### being used twice.
###
### Facing south because that is the way the chain is travelling when the
### robot is let in. Parked pointing along the corridor it falls in behind
### without having to turn round in its own width first.
###
### Two things to do before pressing enter
### --------------------------------------
### Give CIC a position estimate in RViz like the others, and then TELEOPERATE
### IT HALF A METRE. AMCL publishes amcl_pose only when its filter updates and
### the filter only updates when the robot moves, so a robot that has been
### reseeded and left standing carries nav2's initial covariance of 0.5 m^2,
### which is sigma 0.707 m. The admission refuses anything above the station's
### limit of 0.35 m and will say so in the log. join_1 did this correctly:
### sigma was 0.06 m at the moment of the join.
###
### How the join is triggered
### -------------------------
### Two gates, and the second is the one join_1 was missing.
###
###   join_radius_m   the swarm has to be beside the robot. This is a loss
###                   stated the other way round: a robot leaves the swarm
###                   when it can no longer be placed, and joins it when it
###                   can be placed and is near. 4.0 m, loose on purpose.
###
###   join_slot_m     the robot has to be beside the PLACE IN the swarm it
###                   would take, and that place has to hold a body. 1.20 m,
###                   a little over one spacing.
###
### The radius opens first and the slot test holds the admission shut until
### the chain has turned south AND its sign has settled. Nothing names a
### formation or a waypoint: the geometry decides, so moving the parked robot
### needs no file edited and no geofence surveyed.
###
### What the slot test does NOT check is which side of the leader the slot is
### on. It does not need to here: through the whole wrong-side stretch the
### slots are 2.5 m or more from this parking pose and the test refuses them
### on distance. A different parking pose could sit next to a wrong-side slot
### and be let in a metre before the chain mirrors. If one ever does, the
### check to add is a dot product, not another radius.
###
### join_at pins it to the automation laboratory, which is the room the mission
### is in for its own station AND for the whole of leg 1 -- lab_now changes
### only on arriving at the next station. So the join can happen on this pass
### and not on a later lap.
###
### What to expect in the log
### -------------------------
### While the pair is on the east-west stretch, once:
###
###     cic is ... m from the leader but ... m from the Line_x slot it would
###     take, at (12.94, 0.97) ... It is near the swarm and not near a place
###     in it, so it waits.
###
### once every ten seconds, not once a cycle: join_2 wrote that line 359 times
### in 47 s because the first version compared the whole sentence, numbers and
### all, against the last one.
###
### Then, as the chain turns south:
###
###     cic joins the swarm now, at the tail, ... m from the leader ...,
###     0.0x m from the Line_y slot at (8.1x, 1.9x) that it takes
###     Formation Selector reloaded for 3 robots from ...PSO_3robots.csv
###     Crew rebuilt (cic joined): ... 3 robots in the chain, was 2.
###     Holding the leader: cic is behind.
###
### That last one is the existing chain-patience rule doing the right thing:
### the leader stops while the tail closes up. In join_1 it never stopped
### saying it, because the tail could not move. This time the tail is already
### standing in its slot and has centimetres to cover.
###
### Pass a run name as the first argument, otherwise the next free join_N is
### used. Every tuned number comes from inspection_params.sh, the same file the
### nominal tour and the two loss runs read, so the runs stay comparable.

set -e

RUN_PREFIX=join
source "$(dirname "${BASH_SOURCE[0]}")/inspection_params.sh"

NEWCOMER=cic
WHERE=automation_laboratory
JOIN_RADIUS=4.0
JOIN_SLOT=1.20

PARK_X=8.20
PARK_Y=2.20

preflight "$STA" "$RTE" "$MAP" "$SEL" "$SEL_PAIR"

echo "starting as a pair: leia leading, labrovis following"
echo "holding  $NEWCOMER at ($PARK_X, $PARK_Y) facing south"
echo "joins    once the chain is south down the corridor AND its sign has"
echo "         settled: leader within $JOIN_RADIUS m, tail slot within $JOIN_SLOT m and clear"
echo
echo "before pressing enter: reseed $NEWCOMER in RViz AND drive it half a metre,"
echo "or AMCL never publishes a covariance for it and the join is refused."
echo

ros2 run pioneer_aria_slam inspection_mission.py --ros-args \
  -p enable:=true -p control_law:=bioinspired \
  -p leader:=leia -p followers:='[labrovis]' \
  -p stations_yaml:="$STA" -p lab:="$LAB" -p station:=station_1 \
  -p body_margin_m:="$MARGIN" -p leg_timeout_s:="$TIMEOUT" \
  -p heading_tolerance_rad:="$HEADING" -p arrive_tolerance_m:="$ARRIVE" \
  -p formation_dwell_s:="$DWELL" \
  -p join_robot:="$NEWCOMER" -p join_at:="$WHERE" \
  -p join_radius_m:="$JOIN_RADIUS" -p join_slot_m:="$JOIN_SLOT" \
  -p routes_yaml:="$RTE" -p use_sonar:=false \
  -p weights_csv:="$SEL" -p weights_key:=PSO_3robots \
  -p weights_csv_pair:="$SEL_PAIR" -p weights_key_pair:=PSO_2robots \
  -p map_yaml:="$MAP" \
  -p log_csv:="formation_data/${RUN}.csv" 2>&1 | { trap "" INT; tee "$LOG"; }

score_run
