# 6. Stations and routes

The mission reads two configuration files:

* `pioneer_aria_slam/config/inspection_points.yaml`: where the swarm stops and
  where each robot inspects;
* `pioneer_aria_slam/config/tour_routes.yaml`: the route the leader follows
  between stations.

## Stations

The building holds three laboratories, and each is one station with five poses:

| Pose | Role |
| --- | --- |
| `dispatch` | Where the swarm arrives in formation and from which each robot is sent to its point. |
| three inspection `points` | Where each robot stands and faces the machine for the dwell. |
| `regroup` | Where the chain re-forms before the next leg. |

Every pose has a heading, because the chain is laid out from the heading of the
dispatch and regroup poses and a robot faces its machine while it inspects.

Each inspection point carries the robot that surveyed it in `recorded_with`.
**That field is also the assignment:** the robot named there inspects that
point. A promoted leader answers for the points of the role it takes over, and
the points it leaves behind are covered by the remaining robot on a second pass.

Other fields worth knowing:

| Field | Meaning |
| --- | --- |
| `clearance_m` | Clearance of the pose against the map when it was surveyed. |
| `sigma_x`, `sigma_y` | Localization uncertainty of the robot when the pose was recorded. |
| `no_avoidance: true` | This point is driven in a straight line with teammate avoidance and the contact gate disabled. In the campaign only the south-central point of Laboratory 3 carries it, because its only approach passes `0.78 m` from the robot on the neighbouring point. Use it only for a point that cannot be reached otherwise, and only under observation. |

### Surveying a new pose

Thirteen of the fifteen campaign poses were recorded by driving a robot to the
place and reading its localization estimate, so they are poses the swarm has
actually reached. Do the same for a new pose: teleoperate the robot there, wait
until its estimate is stable, and copy `/<robot>/amcl_pose` into the file.

### Checking the stations

```bash
python3 pioneer_aria_slam/scripts/plot_stations.py -o figures/inspection_stations.png
```

draws the building and one panel per station, so that a point against a wall or
two points crowding each other are visible.

## Routes

`tour_routes.yaml` holds the planned legs. Each leg joins the regroup pose of
one station to the dispatch pose of the next, and records its waypoints, its
length and its worst clearance. `starts_at` names the laboratory the tour starts
from; the launchers read it, so a reordered tour cannot leave a stale room in a
script.

The campaign tour starts and ends at the Automation Laboratory and visits
Laboratory 3 and the Vision and Robotics Laboratory: three legs of `13.37`,
`16.95` and `9.78 m`. The Vision and Robotics Laboratory is placed in the middle
because its dispatch pose is the only one where the *n-gon* fits, so the
selector can choose it during the mission.

### Planning routes

The legs are planned once, before the campaign, with the bio-inspired planner of
`../Path_Planning_Bio-inspired` running over the occupancy grid:

```bash
python3 pioneer_aria_slam/scripts/plan_routes.py -o /tmp/tour_routes.yaml                     # PSO
python3 pioneer_aria_slam/scripts/plan_routes.py -o /tmp/tour_routes.yaml --algorithm astar   # A* baseline
python3 pioneer_aria_slam/scripts/plan_routes.py --compare -o /tmp/tour_routes.yaml           # both, reported side by side
```

**Without `-o` the planner overwrites `config/tour_routes.yaml`, the route of
the reported campaign.** Write to another file first and copy it over once it has
been checked. Other options: `--clearance` (default `0.45 m`), the clearance the
route is asked to keep; `--seed` (default `1`); `-s` and `-m` for another
stations file or map.

The planner is the one of the path-planning study with three adaptations for a
building: it descends the shortest-path distance through free space instead of
the straight-line distance, it can step in every direction, and it requires each
waypoint to clear the half-width of the body, with a penalty for passing close
to walls. `plot_routes.py` draws the result.

Re-plan whenever a station moves. The mission replays the stored route; it does
not plan while it runs.
