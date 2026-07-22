# MUTE

MUTE simulates a commercial ship transiting Southern Resident Killer Whale (SRKW) habitat
in the Salish Sea, and optimizes the ship's speed (and, eventually, route) to reduce its
underwater noise exposure to nearby mammals while accounting for the pilotage cost of the
voyage.

There are two independent pipeline versions, `v1/` and `v2/`, differing in their
speed-optimization framework — v1 optimizes against a fixed schedule (**ETA-bound**), v2
optimizes per waypoint with schedule as an output (**waypoint-bound**). v2 is the newer of
the two and has proven more reliable. **Route optimization is not currently working
reliably in either version** (a known issue being actively fixed) — right now, speed
optimization is what's actually demonstrated.

For full configuration reference, the theory behind each subsystem, and how to set a
voyage up well, see **[RUN_GUIDE.md](RUN_GUIDE.md)**.

## Building

```bash
bash build.sh
```
Builds both `v1/` and `v2/` as independent colcon workspaces (`bash build.sh v1` or
`bash build.sh v2` to build just one).

## Running

```bash
bash Start_MUTE.sh v2
```
This runs a complete one-button voyage: environment, path planning, mammal sighting
forecasts, noise source, ship, and speed optimization, all started and torn down
automatically. Use `v2` for now — it's the more reliable pipeline. Before running, take a
look at `config/voyage_config.yaml` and `config/sighting.yaml` — see
[RUN_GUIDE.md](RUN_GUIDE.md) for what each field does and how to set them well.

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
- Build v2's route optimization from scratch — planned to use a `pymoo`-based GA (like
  its speed optimizer) rather than OMPL, so both optimization stages share one framework.
- Fix the standalone browser simulator (`simulator/sim.py`) — currently has known bugs
  and isn't part of the documented workflow yet.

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

## License
This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
