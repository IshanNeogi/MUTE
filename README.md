# MUTE

MUTE simulates a commercial ship transiting Southern Resident Killer Whale (SRKW) habitat
in the Salish Sea, and optimizes the ship's route and speed to reduce its underwater noise
exposure to nearby mammals while accounting for the pilotage cost of the voyage.

There are two independent pipeline versions, `v1/` and `v2/`:

| | v1 | v2 |
|---|---|---|
| **Route optimization** | OMPL (`ABIT*`) — disabled by default, known running issues | GA-based lateral-offset search (`pymoo`) — working, actively developed |
| **Speed optimization** | ETA-bound — one value per fixed *time* interval, against a fixed schedule | Waypoint-bound — one value per *waypoint*, acceleration-limited, schedule as an output |

**v2 is the reliable, actively-developed pipeline** — it's what `Start_MUTE.sh` runs by
default. v1 still exists for comparison but its route optimization stage is off by default.

For full configuration reference, the theory behind each subsystem, and how to set a
voyage up well, see **[RUN_GUIDE.md](RUN_GUIDE.md)**.

## Environment setup

MUTE needs ROS2 Humble, OMPL (built from source), and a long list of Python packages
(`pymoo`, `pyproj`, `geopandas`, `scikit-learn`, ...) — `.devcontainer/Dockerfile` installs
all of it. **Open this repo in the devcontainer** (VS Code's "Reopen in Container", or a
GitHub Codespace) rather than trying to replicate that setup by hand; `build.sh` below
assumes ROS2 is already installed and sourced. The repo also uses Git LFS for shapefiles and
RBF model data — make sure `git lfs pull` has actually fetched that content (`git lfs
ls-files` should show real files, not just pointers) before building.

## Building

```bash
bash build.sh
```
Builds both `v1/` and `v2/` as independent colcon workspaces (`bash build.sh v1` or
`bash build.sh v2` to build just one).

## Running

```bash
bash Start_MUTE.sh
```
This runs a complete one-button voyage — environment, route optimization, mammal sighting
forecasts, noise source, ship, and speed optimization — all started and torn down
automatically, with live progress bars for each optimization stage. Runs v2 by default;
pass `v1` explicitly (`bash Start_MUTE.sh v1`) for the legacy pipeline instead. Before
running, take a look at `config/voyage_config.yaml`, `config/optimization_config.yaml`, and
`config/sighting.yaml` — see [RUN_GUIDE.md](RUN_GUIDE.md) for what each field does and how
to set them well.

### Or: the interactive browser simulator

```bash
bash Start_sim.sh
```
Opens a live, no-ROS browser visualisation (`http://localhost:8765`) of a voyage: the ship
starts out following the baseline route/speed, and automatically transitions onto the
optimizer's output once a triggered optimization cycle completes — re-adopting again on
every subsequent cycle. See [RUN_GUIDE.md](RUN_GUIDE.md) for how it decides when to
re-optimize and what each panel shows.

## Checking the result

Each run gets its own folder under `Runs/`, e.g.:
```
Runs/Run_v2_test_2026-07-13_14-32-07_483920/
```
At the end of the run, an interactive HTML visualisation is generated automatically —
open `visualisation.html` from that folder in any browser. It includes an animated map
with ship and mammal tracks, a toggleable received-level overlay, source/received-level
time-series charts, and a pilotage cost panel, all synced to a shared time slider.

## Development plans

### Short-term
- Fix v1's OMPL route optimization — currently has known running issues and is disabled
  by default in `Start_MUTE.sh`.
- Bring v1 up to the same standard as v2 where practical (config, output layout), rather
  than maintaining two increasingly divergent pipelines.

### Long-term
- Multi-species support — the mammal-sighting pipeline is currently calibrated
  specifically for SRKW (audiogram, motion model); broadening this to other species is
  an open direction.
- Validation against real acoustic-monitoring / AIS vessel-traffic data, rather than
  synthetic sightings and a baseline route CSV.
- A more refined transmission-loss model — the current RBF interpolator is a fast
  surrogate for a physics-based propagation model; improving its fidelity/training data
  would improve every downstream objective that depends on it.
- Potential deployment as a live pilotage decision-support tool, rather than a purely
  offline research simulation.

*(This roadmap is a starting point — adjust freely as priorities shift.)*

## Authors
- Akash Venkateshwaran — akash.venkateshwaran@gmail.com — [@akash-venkateshwaran](https://github.com/akash-venkateshwaran)
- Ishan Neogi — ishanneogi2000@gmail.com

## License
This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
