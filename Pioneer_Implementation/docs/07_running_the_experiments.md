# 7. Running the experiments

Every experiment is one launcher in `Pioneer_Implementation/`. They all source
`inspection_params.sh`, so the nominal campaign and the runs that change the
team share the same settings and can be compared with each other.

| Launcher | Experiment | Starts with | Ends with | Run names |
| --- | --- | --- | --- | --- |
| `launch_inspection_tour.sh` | Nominal inspection tour | LEIA, LABROVIS, CIC | the same three | `tour_<N>` |
| `launch_inspection_join.sh` | Admission of a new follower | LEIA, LABROVIS | three, CIC admitted at the tail | `join_<N>` |
| `launch_inspection_loss_leader.sh` | Failure of the leader | three | LABROVIS and CIC, CIC promoted | `loss_leader_<N>` |
| `launch_inspection_loss_follower.sh` | Loss of a follower | three | LEIA and LABROVIS | `loss_follower_<N>` |

The first three are the experiments reported for this platform, five runs each.
The fourth is provided but was not part of the reported campaign.

## Before every run

1. The swarm stack is running and the three robots are connected (document 4).
2. The initial poses are set and every scan sits on the walls.
3. No teleoperation terminal is open.
4. The robots stand at the dispatch pose of the starting laboratory, in the
   order of the chain.

## The nominal tour

```bash
cd Pioneer_Implementation
./launch_inspection_tour.sh
```

The launcher checks that every file it needs exists, prints the run name, and
starts `inspection_mission.py`. The mission then drives the whole tour without
intervention. At each of the three laboratories it repeats five phases:

1. **Travel.** The leader follows the planned route and the followers keep the
   nominal spacing of `1.162 m`. While a leg is driven, the chain is held to the
   line aligned with the next `1.2 m` of route, because every leg narrows to
   `0.40`-`0.43 m` of clearance.
2. **Close-up.** At the dispatch pose the swarm holds formation for `30 s`, and
   the selector's answer is adopted without the travel restriction if its slots
   lie on free floor.
3. **Dispatch.** The robots go one at a time to their inspection points, in the
   order leader, first follower, second follower.
4. **Inspection.** Each robot turns to the surveyed heading and dwells.
5. **Regrouping.** The robots return to the regroup pose and the chain re-forms.

The run ends by itself when the leader is back on the first dispatch pose.

### Positional arguments

`inspection_params.sh` gives every launcher the same optional arguments, in this
order:

| # | Meaning | Default | Note |
| --- | --- | --- | --- |
| 1 | Run name | next free `<prefix>_<N>` | |
| 2 | Starting laboratory | `starts_at` of `tour_routes.yaml` | Starting anywhere else also needs `resume_mid_tour:=true`. |
| 3 | Body margin of the contact gate (m) | `0.08` | The node's own default is `0.14`. |
| 4 | Time allowed per point (s) | `150` | The node's own default is `90`. |
| 5 | Heading tolerance at a point (rad) | `0.35` | The node's own default is `0.10`. |
| 6 | Position tolerance at a point (m) | `0.15` | The node's own default is `0.12`. |
| 7 | Close-up dwell (s) | `30` | |

The reported campaign ran with these defaults. The node defaults differ, so a run
started by hand with `ros2 run` and no parameters does **not** reproduce the
campaign; use the launchers.

## Admission of a new follower

The run starts as a pair, LEIA leading and LABROVIS following. CIC stands outside
the chain and is admitted at the tail during the first leg.

**Before pressing Enter:**

1. Park CIC at `(8.20, 2.20) m`, heading `-90°` (facing south, down the long
   corridor). It does not have to be exact: anywhere in a patch roughly from
   `x = 7.6` to `8.9 m` and `y = 1.4` to `2.7 m` works. Err towards the north:
   south of the patch the pair drives past CIC at the corner.
2. Set CIC's pose in RViz **and then drive it about half a metre** with
   teleoperation. AMCL publishes a covariance only after the robot moves; a robot
   that has been placed and left standing carries the initial covariance, above
   the admission limit, and is never admitted.

```bash
./launch_inspection_join.sh
```

CIC is admitted at the first control step at which four conditions hold
together:

| Condition | Value | Launcher variable |
| --- | --- | --- |
| The leader is near the reserve robot | within `4.00 m` | `JOIN_RADIUS` |
| The tail slot of a chain one robot longer is near the reserve robot | within `1.20 m` | `JOIN_SLOT` |
| That slot holds a body | map clearance at least the half-width | |
| The reserve robot is well localized | standard deviation at most `0.35 m` | |

The admission is decided by geometry, not by time or by waypoint. The side of the
leader on which the followers stand reverses only after the leader has travelled
`1.20 m` in the new direction, so for the first metre of the southbound corridor
the slots lie ahead of the leader. That is why the parking pose is further down
the corridor than its mouth. `pioneer_aria_slam/scripts/plot_join_point.py` draws
this geometry and recomputes the parking envelope; run it after moving a station
or the route.

Expected messages, in order:

```
cic is ... m from the leader but ... m from the Line_x slot it would take ... so it waits.
cic joins the swarm now, at the tail, ... m from the leader ...
Formation Selector reloaded for 3 robots from ...PSO_3robots.csv
Crew rebuilt (cic joined): ... 3 robots in the chain, was 2.
Holding the leader: cic is behind.
```

The refusal is repeated at most once every ten seconds per reason. The last line
is the leader waiting for the new tail to close up, which takes a few tenths of a
metre.

## Failure of the leader

The run starts with three robots. Once the Automation Laboratory has been worked,
the mission sends LEIA a zero velocity, leaves it on its point and disregards its
pose. The ordinary loss detector declares it lost after `5 s`, the follower
nearest the leader's last pose is promoted (CIC in the campaign geometry), and
the selector loads the two-robot network. The promoted robot takes over the
inspection points of the leader's role; its own points are covered by LABROVIS
on a second pass.

```bash
./launch_inspection_loss_leader.sh
```

The robot and the station are set in the launcher (`VICTIM=leia`,
`WHERE=automation_laboratory`). This emulates a leader that stops and drops out
of the control loop. It does not test a robot that fails while moving.

Expected messages:

```
leia is being dropped from the swarm now, at automation_laboratory ...
leia is lost (no pose for 5.0 s) ...
Formation Selector reloaded for 2 robots from ...PSO_2robots.csv
Crew rebuilt (leia lost, cic promoted): leader cic, followers labrovis. 2 robots in the chain, was 3.
```

## Stopping a run, and what is recorded

The samples are held in memory and written **only on a clean shutdown**: when the
mission ends by itself or is stopped with **`Ctrl+C`**. Never stop it with
`kill -9`; the run would be lost.

Each run produces, in `Pioneer_Implementation/formation_data/`:

| File | Content |
| --- | --- |
| `<run>.csv` | One row per robot per control step: poses, phase, formation, slots, selector inputs and outputs, distances, commanded velocities and localization uncertainty. |
| `<run>.log` | The console output of the mission, including every event above. |
| `<run>_metrics.csv` | The metrics of the run, computed automatically right after it ends (document 8). |

Fault-injection runs are named apart from the nominal ones, so a glob over
`tour_*.csv` never scores a run that lost a robot as if it were nominal.
