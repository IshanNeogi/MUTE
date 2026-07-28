# MUTE Run Guide

## Contents
- [What MUTE does](#what-mute-does)
- [Quick Start](#quick-start)
- [Configuring a voyage](#configuring-a-voyage)
- [Configuring mammal sightings](#configuring-mammal-sightings--configsightingyaml)
- [Running `Start_MUTE.sh`](#running-start_mutesh)
- [Run directory contents](#run-directory-contents)
- [The browser simulator](#the-browser-simulator)
- [Theory](#theory)
- [Visualisation](#visualisation)
- [Replaying in RViz](#replaying-in-rviz)
- [Stopping and restarting](#stopping-and-restarting)
- [Advanced: manual per-node startup](#advanced-manual-per-node-startup)
- [Tips](#tips)

---

## What MUTE does

MUTE simulates a commercial ship transiting Southern Resident Killer Whale (SRKW) habitat
in the Salish Sea, and searches for a route and speed profile that reduces the ship's
underwater noise exposure to nearby mammals while accounting for the pilotage cost
(time + distance) of the voyage. Every part of the pipeline — the ship's source noise, how
that noise attenuates to a mammal's location, and where the mammals actually are — feeds
into optimization loops that a genetic algorithm (GA) searches over.

There are two independent pipeline versions, kept as fully separate colcon workspaces
(`v1/`, `v2/`) so they never collide on package names.

| | v1 | v2 |
|---|---|---|
| **Route optimization** | OMPL `ABIT*` planner over an SE2 state space — **disabled by default** (known running issues, not fully resolved) | GA-based lateral-offset search (`pymoo`) against real sighting-driven mammal paths — **working, actively developed** |
| **Speed optimization** | ETA-bound — one value per fixed *time* interval, against a fixed schedule | Waypoint-bound — one value per *waypoint*, acceleration-limited kinematics, schedule as an *output* |
| **Where it lives** | `v1/src/*` | `v2/src/*` |

**v2 is the pipeline to use** — its route optimization actually works, and its speed
optimization has proven more reliable in practice. v1 remains for comparison, but with
route optimization off by default, a v1 run only demonstrates speed optimization.

This guide covers both **running a manual/test voyage** (editing the config files and
launching `Start_MUTE.sh` directly) and **the interactive browser simulator**
(`Start_sim.sh`) — a live, no-ROS visualisation that can trigger `Start_MUTE.sh` itself
mid-voyage.

---

## Quick Start

```bash
bash build.sh            # first time only (or after pulling code changes) — builds both v1 and v2
```
Edit `config/voyage_config.yaml`, `config/optimization_config.yaml`, and
`config/sighting.yaml` (see [below](#configuring-a-voyage)), then either:

```bash
bash Start_MUTE.sh       # one complete voyage, start to finish, then exit
```
or
```bash
bash Start_sim.sh        # live browser playback — http://localhost:8765
```

`Start_MUTE.sh` runs v2 by default (`bash Start_MUTE.sh v1` for the legacy pipeline) in
`test` mode — no prompts, live progress bars for each optimization stage — and at the end
automatically generates an HTML visualisation of the completed run; open
`visualisation.html` from that run's folder under `Runs/` (see
[Run directory contents](#run-directory-contents)). Everything below explains what happens
during a run and how to configure it well.

---

## Configuring a voyage

Voyage parameters are split across two files: **`config/voyage_config.yaml`** describes the
voyage itself (ship, route, cost, simulator settings) and is read by both pipeline versions;
**`config/optimization_config.yaml`** holds GA-tuning parameters for the two optimizers,
organized by which one reads each section (route optimization vs. speed optimization).
Both files are read directly at node startup — there's no separate "compile" step, just
edit and re-run. Both are thoroughly commented inline; this section covers the *why* behind
each field rather than duplicating those comments — open the files themselves for exact
defaults and value ranges.

### `config/voyage_config.yaml`

**`voyage`** — `name` is purely descriptive (shown in the simulator UI and written into its
`ship_state.yaml`); not read by the ROS pipeline at all.

**`ship`** — `type` and `length_ft` feed the JOMOPANS-ECHO ship source-level model directly
(see [Ship source level](#ship-source-level--jomopans-echo)) — pick the closest real vessel
category (`"Containership"`, `"Vehicle Carrier"`, `"Tanker"`, `"Bulker"`, `"Cruise"`; anything
else falls back to a generic profile) and use the real vessel length if modelling a specific
ship. `min_speed_kn`/`max_speed_kn` are the speed-GA's search bounds in **both** versions —
keep these realistic for the vessel class, since too wide a range just gives the GA more
useless search space for the same evaluation budget. `acceleration_limit_kn_per_hr` is the
max allowed `|Δspeed|` between consecutive optimizer decision points (consecutive *time*
steps in v1, consecutive *waypoints* in v2) — in v2 this is also the literal physical ramp
rate the ship node (and the browser simulator) uses to bring actual speed toward the GA's
target, and now the pilotage cost's rates below are the literal figures the ship node
reads too, not independently-hardcoded numbers that happened to match.

**`route`** — `waypoints_csv` (`config/baselinePath.csv` by default) is the baseline route:
columns are `index, speed_kn, lon, lat`. Both v1 and v2 read this same file — v1 uses it as
the OMPL start/end/baseline path (and can bend away from it if route optimization is
enabled); v2 always starts from it, optimizing both the lateral offset (route optimization)
and the speed at each point.

**`pilotage`** — `time_rate_per_day` / `distance_rate_per_nm` feed a linear cost model
(`cost = distance_rate_per_nm × distance_NM + time_rate_per_day × elapsed_days`), read by
both ship nodes and the browser simulator. Reported in `simulation_results.txt` and the live
pilotage panels — it is **not** currently a term in the GA's own objective function (the GA
optimizes noise exposure only, subject to the distance/acceleration/schedule *constraints*
described below; pilotage cost is a downstream number you read off the result, not something
the optimizer trades against noise directly).

**`simulator`** — read only by `simulator/sim.py` (see
[The browser simulator](#the-browser-simulator)), not by a manual `Start_MUTE.sh` run.
`pipeline_version` picks which version the simulator triggers when it re-runs the optimizer
mid-playback; it has no effect on a `Start_MUTE.sh` run you launch yourself (you choose the
version directly, as its first argument).

### `config/optimization_config.yaml`

**`route_optimization`** — **[v2 only]**. GA-based lateral-offset search: it searches
`num_control_points` lateral offsets along the baseline route, evaluated at
`num_waypoints`-point resolution, against a sequential soft-maximin objective across mammals
(every `mammal_switch_interval` generations, refocus on whichever mammal has the worst
best-ever-found transmission loss, while every other mammal gets a soft penalty if it
regresses below its own best-ever value — see `v2/src/path_planning/path_planning/py_route_ga.py`'s
module docstring for the full rationale). The published result is always decoded back out
at the baseline CSV's full resolution after the GA converges, regardless of
`num_waypoints`/`num_control_points` — those only control the GA's own internal search
resolution. v1 has no equivalent section here; its route planner uses OMPL, not a tunable
GA. **How to set it well**: same dimensionality-vs-budget tradeoff as speed optimization
below — `pop_size`/`n_gen` were tuned against ~30 control points; raising
`num_control_points` a lot without also raising the population/generation budget will
visibly hurt convergence.

**`mammal_paths`** — **[v2 only]**. Feeds the route optimizer's own mammal-position input
(real, sighting-driven Layer 1 + Layer 2 forecasts — see
[Mammal motion forecasting](#mammal-motion-forecasting)), independent of the mammal nodes
spawned during the actual voyage.

**`speed_optimization`** — `sel_max_weight` is the blend weight between the single
worst-exposed mammal and the mean across all mammals (`cost = w·max(SEL) + (1−w)·mean(SEL)`),
shared by both versions: `1.0` optimizes purely for the loudest-affected mammal, `0.0`
purely for the average. `num_waypoints` **[v2 only]** is the speed GA's own coarse working
resolution (independent of route optimization's, since the two GAs' tractable sizes aren't
necessarily the same). `time_penalty_weight` **[v2 only]** is what keeps the GA from just
slowing the whole voyage down uniformly instead of trading speed for quiet only near
mammals, since v2 has no fixed schedule to hold to (see the file's own comments for concrete
value ranges). `schedule_slack_hr`/`dist_tolerance_nm` **[v1 only]** give v1's fixed-schedule
GA room to actually plan speed changes and a numerical-precision allowance on its
distance-matching constraint, respectively.

---

## Configuring mammal sightings — `config/sighting.yaml`

```yaml
sightings:
  - lat: 49.10
    lon: -123.35
    direction: S
    speed_kmh: null
    sighted_at: "2026-07-12 22:00 PDT"
    species: 0
    description: "Strait of Georgia — south of Fraser delta"
```

Each entry is one independent sighting report, treated as one mammal. Fields:
- `lat`, `lon` — the position where the mammal was actually sighted (not where it is now
  — see the forecasting theory below, which projects forward from this point).
- `direction` — cardinal compass direction (`N`, `S`, `E`, `W`, `NE`, `SW`, ...) the animal
  was observed travelling. Converted internally to a heading in radians.
- `speed_kmh` — observed travel speed in km/h. Leave `null` to use a default (2.5 km/h,
  a typical SRKW travel pace) if you don't have a real measurement.
- `sighted_at` — wall-clock timestamp of the sighting, `"YYYY-MM-DD HH:MM PDT"` (or PST).
  This is the single most important field for realism: everything downstream measures
  **how long ago** this was relative to "now" (see below) and projects the animal forward
  by that much elapsed time. A sighting from 5 minutes ago produces a tight, confident
  cluster of likely current positions; one from many hours ago produces a much wider,
  more uncertain spread.
- `species` — currently always `0`; the audiogram/hearing-sensitivity model used
  throughout the pipeline is specifically calibrated for *Orcinus orca* (killer whale),
  so this isn't yet a real species selector.
- `description` — free text, for your own reference only.

**"Now" depends on how the sighting is being processed**: for a manual `Start_MUTE.sh`
run (test mode), "now" is your machine's actual current wall-clock time at the moment the
mammal generator runs — so a `sighted_at` more than a few hours in the past will project a
very diffuse, low-confidence mammal position. **Keep `sighted_at` recent (relative to when
you actually run `Start_MUTE.sh`) if you want a tight, meaningful forecast** — this is the
single easiest way to get a "bad" run: a stale timestamp doesn't error out, it just quietly
produces a near-uniform cloud of possible positions across the whole search area, which
gives the optimizer very little useful signal to act on.

Add as many sightings as you want — each becomes a separate mammal node. Positions must
fall within the environment's shoreline/bounding-box data (`v1/src/environment/`) or the
land-mask step will have nothing sensible to avoid around them.

### The theory: how a sighting becomes a forecast trajectory

This part is genuinely two-stage, implemented in `mammalMotion/` and shared unchanged by
both v1 and v2 (a sighting isn't reprocessed differently per pipeline version):

**Layer 1 — "where is it most likely now?"** Starting from the sighted position, this
runs a large Monte-Carlo ensemble (default 1000 particles) of a stochastic velocity
process forward in (simulated) time by however long ago the sighting was. The velocity
itself follows an **Ornstein–Uhlenbeck (O-U) process** — a mean-reverting random walk
calibrated from real SRKW tracking data (Lin, 2023, SFU thesis — `ALPHA = 2.48 h⁻¹`
mean-reversion rate, `SIGMA = 26.77 km·h^-3/2` diffusion coefficient). Practically: the
animal's heading and speed drift randomly but keep reverting back toward its last known
direction of travel, rather than doing an unconstrained random walk — this keeps the
ensemble's spread physically realistic instead of exploding in all directions. Particles
that would cross onto land are bounced off a precomputed land mask. The single most likely
current position is then taken as the mode (peak) of the resulting position density (a
KDE over the whole particle cloud) — this is "Layer 1's answer."

**Layer 2 — "where does it go from here?"** Starting from Layer 1's mode, this runs a
*second*, similar O-U ensemble forward another 15 simulated minutes (with the same
mean-reversion and coastal-avoidance behaviour), and picks the single most probable path
through that short window. This becomes the mammal's actual forecast trajectory — written
to `config/mammal_configs/layer2_path_<i>.csv` as `(minute, lat, lon)` rows — which is
exactly what the ROS mammal nodes publish as ground truth position during the run, and
what both the route optimizer and the speed-optimization GA read directly to know where
each mammal will be at any point in their own search.

In short: **a recent, accurate sighting produces a tight Layer 1 mode and a confident
Layer 2 path; a stale one produces a diffuse Layer 1 mode (wide KDE) and a Layer 2 path
that's not much more than a shrug.** The optimizer can only be as good as this input.

---

## Running `Start_MUTE.sh`

```bash
bash Start_MUTE.sh              # v2, test mode
bash Start_MUTE.sh v1           # v1, test mode
bash Start_MUTE.sh v1 test      # explicit — "test" is already the default
```

### Source mode: test vs. simulator

The optional second argument (`test` or `simulator`, default `test`) is how the pipeline
knows whether it's a manual run you triggered or one the simulator triggered
automatically. You'll never need to pass `simulator` by hand — that's exclusively how
`simulator/sim.py` invokes this same script (see
[The browser simulator](#the-browser-simulator)). In `test` mode, every interactive prompt
this script would otherwise show is already auto-answered by environment variables it sets,
so in practice you won't see any of them; `test` vs `simulator` mainly shows up in each
run's folder name (`_test_` vs `_sim_`).

### What happens, node by node

Each step below corresponds to a numbered phase the script prints (`[1/6]` … `[6/6]`), with
a live progress bar for the two GA stages and the ship simulation itself. The theory behind
each step is expanded in the [Theory](#theory) section further down.

1. **Environment** (`environment` package) — serves bathymetry, shoreline polygons, and
   shipping-lane polygons to every other node via ROS services. Nothing else can start
   meaningfully without this.
2. **Path planning** (`path_planning` package) —
   - **v1**: loads the baseline route CSV and computes a nominal ETA (+
     `schedule_slack_hr`). `Start_MUTE.sh` sets `MUTE_PATHPLAN_MODE=1`, which is
     path-planning's own **"run the baseline route as-is, skip OMPL"** option — so a
     `Start_MUTE.sh` v1 run does **not** run route optimization by default; only the speed
     GA (step 6) does, because OMPL route optimization (`ABIT*`) has known running issues
     that aren't fully resolved yet. You can still try it (change `MUTE_PATHPLAN_MODE=1` to
     `2`/`3` near the top of `Start_MUTE.sh`, or run `path_planning` manually — see
     [Advanced](#advanced-manual-per-node-startup)) but don't expect it to be reliable.
   - **v2**: runs the GA-based lateral-offset route optimizer (see
     [Route optimization](#route-optimization) below) against real sighting-driven mammal
     paths, with a live progress bar tracking its generations, then publishes the optimized
     waypoints and plots `optimized_path_map.png` straight into the run directory.
3. **Mammals** (`mammals` package + `mammalMotion/generate_mammal_state.py`) — first runs
   the sighting → Layer 1 → Layer 2 forecast pipeline described above (auto-answered "yes"
   via `MUTE_GENERATE_STATES`), then spawns one ROS node per resulting mammal, each
   publishing its forecast position (`.../m*_state`) on a timer.
4. **Noise source** (`noise_source_model` package) — computes the ship's own broadband
   source level each simulated minute from its current speed, using the JOMOPANS-ECHO
   model (see [Ship source level](#ship-source-level--jomopans-echo)), and publishes it as
   `/source_noise_spl`.
5. **Ship** (`ship` package) — creates this run's folder under `Runs/` (see
   [below](#run-directory-contents)), then waits in standby for `/nav_ready`,
   `/speed_ready`, and a valid start state before it starts moving.
6. **Speed optimization** (`speed_optimization` package) — waits for mammal topics to
   appear, then runs the genetic algorithm described in
   [Speed optimization](#speed-optimization-genetic-algorithm), with its own live progress
   bar. Auto-answered via `MUTE_OPT_MODE`/`MUTE_OPT_CONFIRM_TOPICS` (v1: always mode `"2"`,
   optimize).

Once the ship signals it's reached its destination (`ship_track.csv` saved), the script
tears everything down (`restart.sh`), then — for a `test`-mode run only — automatically
generates and opens the HTML visualisation.

---

## Run directory contents

Every run gets its own folder under `Runs/`:
```
Runs/Run_<version>_<source>_<date>_<time>_<id>/
```
e.g. `Runs/Run_v2_test_2026-07-13_14-32-07_483920/` — `<version>` is `v1`/`v2`, `<source>`
is `test`/`sim`, and `<id>` is a 6-digit ID computed deterministically from the other
three fields (so it's reproducible, not random, but effectively unique per run). Both
versions write into this same shared folder.

```
info.yaml                          version, source, run ID, ship type, start position, mammal topics
baseline_path_map.png              [v2] baseline route, plotted before any nodes start
baseline_waypoints.csv             [v2] the pre-optimization baseline downsample
optimized_path_map.png             [v2] plotted the instant the route-optimization GA finishes
waypoints.csv                      [v2] the GA-optimized route, full baseline resolution
original_waypoints.csv             [v1] waypoints from the baseline route CSV
optimized_waypoints.csv            [v1] OMPL-optimized waypoints (same as original unless route optimization was enabled)
original_speeds.csv                speeds from the baseline route CSV
optimized_speeds.csv               GA-optimized speeds
ga_progress.csv                    speed-optimization GA: generation, f_min, and (v1) path_diff / (v2) total_time_hr
speed_opt_convergence.png          speed-optimization GA convergence curve
optimized_speed_and_positions.png  [v1] speed profile, ship+mammal tracks, SPL spectrum
simulation_results.txt             arrival time, distance, pilotage cost breakdown
ship_track.csv                     ship lat/lon/heading/speed_knots per simulated minute
source_noise_spl.csv               ship source SPL per simulated minute per frequency band
ship_data/ship_data_0.db3          ROS 2 bag — /ship_state, /clock, /source_noise_spl,
                                    /optimized_speeds, /ship_optimized_waypoints, /m*_state
mammal_data/<topic>_received_level.csv   received level + lat/lon/heading/speed per mammal per timestep
mammal_data/<topic>_state_TL/            TL bag file per mammal
logs/*.log                         full stdout/stderr from every node in this run
visualisation.html                 generated automatically at the end of a test-mode run
```

---

## The browser simulator

```bash
bash Start_sim.sh              # http://localhost:8765
```

`simulator/sim.py` is a standalone, no-ROS browser visualisation of a voyage that can
trigger `Start_MUTE.sh` itself (in `simulator` source mode) whenever the set of visible
mammals changes during playback — no manual re-run needed to see the optimizer react to a
new sighting.

### Source of truth: `simulator/source/`

Every launch of `Start_sim.sh` clears `simulator/source/` and re-seeds it with a fresh copy
of `config/baselinePath.csv` — this is the ship's starting path/speed for that session.
When a triggered optimizer cycle finishes, `simulator/sim.py` copies that run's
`waypoints.csv` and `optimized_speeds.csv` into `simulator/source/` too, and the ship
transitions onto them automatically (retargeting to whichever waypoint in the new list is
nearest to its current position — no snap, no restart). This re-fires on every subsequent
optimizer cycle, so the ship keeps adopting each new result as it arrives. Clicking
**Restart** reverts the ship to the baseline route/speed and waits for a fresh cycle to
complete again.

### Navigation model

The ship steers waypoint-to-waypoint: its actual speed continuously ramps toward whichever
waypoint it's currently heading to (bounded by `acceleration_limit_kn_per_hr`), and its
heading is recomputed toward that target every tick — the same acceleration-limited,
waypoint-indexed model v2's ship node runs during an actual `Start_MUTE.sh` voyage, not a
fixed time-parameterized playback. ETA and projected pilotage cost are therefore live
estimates that update as speed/position change, not a fixed number computed once at start.

### Controls and panels

- **Play / Pause / Restart** — Restart reverts to the baseline route/speed (see above) and
  clears the current mission log.
- **Record** — accumulates `(sim_time, lat, lon, heading, speed_kn, cum_dist_nm,
  pilotage_cost)` rows into a timestamped CSV in `simulator/` when stopped.
- **Publish State** — writes `simulator/ship_state.yaml` immediately, regardless of the
  normal `state_interval_min` cadence.
- **Mission Log** — a running event log (mission start/pause/reset, mammal arrivals,
  optimizer triggered/done, route/speed adoption) plus a **Speed Profile** tab showing the
  active waypoint list's speed profile from the ship's current position onward, tagged
  `baseline` or `optimized`.
- Speed multiplier buttons (`1×`/`10×`/`60×`/`600×`) scale simulated time relative to real
  time (`real_secs_per_sim_min` in `voyage_config.yaml` sets the 1× baseline).
- The ship info panel, pilotage cost panel, and per-mammal panels update live from the same
  state feed the map and charts use (`/state`, server-sent events).

---

## Theory

### Ship source level — JOMOPANS-ECHO

The ship's own radiated noise (before any propagation loss) is computed with the
JOMOPANS-ECHO model (`v1/src/noise_source_model/models/jomopans_echo/model.py`), a
published semi-empirical model relating source level to ship speed, length, and class
across a set of third-octave frequency bands (12.5 Hz–10 kHz). Source level rises with
`60·log10(speed)` and `20·log10(length)` relative to class-specific reference curves — in
practice, this means **speed reductions have an outsized effect on noise** compared to
almost anything else the optimizer can control, which is exactly why slowing down near
mammals is the dominant strategy either pipeline converges on.

### Transmission loss — RBF surrogate model

Sound doesn't travel through water at a flat rate — real transmission loss (TL) depends on
bathymetry, range, and frequency in a way that's expensive to compute from first
principles inside a GA's inner loop (which evaluates thousands of candidate speed/route
profiles). Instead, both pipelines use a Radial Basis Function (RBF) interpolator
(`v1/src/noise_propagation_model/.../models/RBF/`) pre-fit to a physics-based propagation
model's outputs — at runtime, querying `(ship_lat, ship_lon, mammal_lat, mammal_lon)`
returns an interpolated TL estimate in a fraction of the time a full physics solve would
take, which is what actually makes running a GA over this objective tractable at all.
`optimization_config.yaml`'s `route_optimization.tl_model` picks between a `"full"`
(29-band + PCA, production fidelity) and `"light"` (faster, less accurate) variant of this
model for the route optimizer specifically.

### Noise exposure objective (SEL)

For each candidate speed/route, the GA computes, per mammal, per timestep: source level
minus transmission loss = received level at the mammal's (forecast) position. These are
converted to energy, summed over the whole voyage, and converted back to a single Sound
Exposure Level (SEL) per mammal (dB re 1 µPa²·s or ·h depending on the timestep units used).
Note: an audiogram-based hearing-threshold function exists in the codebase (`audiog.py`,
calibrated from a 2017 JASA killer-whale behavioural-audiogram study) but is **not
currently applied** to the objective — the current cost is raw received SEL, not "SEL above
hearing threshold."

### Route optimization

**v1 — OMPL (`ABIT*`), disabled by default, known running issues.** v1's path planning node
runs OMPL's `ABIT*` (Advanced Batch Informed Trees) planner over an SE2 (x, y, heading)
state space, using a custom `NoiseObjective`
(`v1/src/path_planning/path_planning/new_objectives2.py`) whose state cost is the *mean*
transmission loss (via the RBF model) from that point to every currently-known mammal — the
planner searches for a path that maximizes this (i.e. minimizes proximity / maximizes
attenuation) subject to reaching the goal, staying in the shipping lane, and respecting the
shoreline. This runs continuously in a background thread (mode `"2"`), re-solving and
shrinking its per-solve time budget after the first solution. Mammal positions used here are
a **one-time snapshot taken at startup** — the route does not keep re-bending as mammals
move during the voyage. This mode is not enabled by `Start_MUTE.sh`'s default
`MUTE_PATHPLAN_MODE=1` — see the note under step 2 of
[What happens, node by node](#what-happens-node-by-node) for how to try it anyway.

**v2 — GA-based lateral-offset search, working.** v2's path planning node runs a `pymoo`
single-objective GA (`v2/src/path_planning/path_planning/py_route_ga.py`) that searches
lateral offsets at `route_optimization.num_control_points` control points along the baseline
route (spline-interpolated and resampled to `num_waypoints` for fitness evaluation), against
real sighting-driven mammal paths (`optimization_config.yaml`'s `mammal_paths` section) —
same adaptive mutation/crossover annealing and early-stopping approach as the speed GA below.
The objective is a **sequential soft-maximin** across mammals: every
`mammal_switch_interval` generations, the GA refocuses on whichever mammal currently has the
worst best-ever-found transmission loss, while every other mammal is charged a soft penalty
(`mammal_regression_penalty`) if its own TL regresses below its best-ever value. This avoids
three failure modes plain aggregate objectives hit here: a plain mean/sum dilutes a single
mammal's local improvement, a plain max stalls the GA once the current worst mammal is
locally optimized, and a hard per-mammal floor reintroduces a feasibility-desert problem
(validated empirically in `sandbox/route_ga_test/` before being ported into the main
pipeline). Staying in the shipping lane is a soft penalty (`lane_penalty_weight`), not a
hard constraint. The published route is always decoded back out at the baseline CSV's full
resolution after the GA converges — `num_waypoints`/`num_control_points` only affect the
GA's own internal search, not what downstream nodes (speed optimizer, ship) receive.

### Speed optimization (genetic algorithm)

Both versions use `pymoo`'s single-objective GA (adaptive polynomial mutation and SBX
crossover, annealed over the run — higher exploration early, more exploitation late; see
`optimization_config.yaml` for exact rates/population/generation counts), searching directly
for a speed profile that minimizes the SEL objective above, seeded with a jittered version
of the baseline speed profile rather than a purely random initial population.

- **v1 — ETA-bound**: one decision variable per fixed **time** step
  (`timestep = 0.15 h` ≈ 9 minutes), with two constraints: total distance covered must
  match the route length (within `dist_tolerance_nm`), and `|Δspeed|` between consecutive
  timesteps must not exceed `acceleration_limit_kn_per_hr`. Because the route is
  fixed-schedule (ETA), and mammal positions are pre-cached against a fixed time grid,
  this is fully vectorizable and the same mammal trajectory is reused across the whole GA
  population every generation.
- **v2 — waypoint-bound**: one decision variable per **waypoint** (see
  `speed_optimization.num_waypoints`), with a single acceleration constraint (no distance
  constraint — the fixed route already guarantees total distance by construction) plus the
  `time_penalty_weight` lateness cost added directly into the objective. Because each
  candidate's own speeds determine how long it takes to reach each waypoint, mammal
  positions must be re-evaluated per-candidate, per-generation — slightly more expensive per
  evaluation than v1, but this is what lets it directly penalize "arriving late" as part of
  the same cost the GA is minimizing.

**Getting a good result out of the GA**: the population/generation budget in
`optimization_config.yaml` was tuned against ~30 decision variables for both the route and
speed GAs. Push either GA's waypoint/control-point count much higher without also raising
its budget, and convergence visibly degrades — not because of a deeper flaw, but because
population-based search fundamentally needs more evaluations to cover a higher-dimensional
space with the same confidence. Check `ga_progress.csv`'s `f_min` column after a run — if
it's still trending down steeply at the last generation rather than having flattened out
(or the route GA's early-stopping never triggered), the GA didn't actually converge and the
result shouldn't be read as "optimal."

### Mammal motion forecasting

Covered in full under [Configuring mammal sightings](#configuring-mammal-sightings--configsightingyaml)
above — the O-U-process Layer 1 (most-likely-current-position) + Layer 2
(most-likely-forward-path) pipeline that turns a `sighted_at` timestamp and position into
the actual trajectory every other subsystem treats as ground truth.

### Pilotage cost

`cost = distance_rate_per_nm × total_distance_NM + time_rate_per_day × elapsed_days`, a
straightforward linear model. Both ship nodes and the browser simulator read
`time_rate_per_day`/`distance_rate_per_nm` directly from `voyage_config.yaml`'s `pilotage`
section — reported in `simulation_results.txt` and the run's live cost panel — see the note
under [`voyage_config.yaml`](#configvoyage_configyaml) above regarding its relationship (or
lack thereof) to the optimizer's own objective.

---

## Visualisation

```bash
bash exec/Start_viz.sh              # interactive — choose any run from Runs/
bash exec/Start_viz.sh <run_dir>    # non-interactive — visualise that run directly
```
A `test`-mode `Start_MUTE.sh` run does this for you automatically at the end (simulator-
triggered runs skip it, since the simulator has its own live map). The generated
`visualisation.html` includes:
- Animated map with ship and mammal tracks, Play/Pause, time slider
- Toggleable broadband received-level overlay (RBF model)
- Source SPL and received-level time-series charts with a synced time cursor
- Ship info panel (type, length, start/end coordinates, speed)
- Pilotage cost panel (total, per hour, per NM, current at slider position)
- Per-mammal panels (position and received level updating with the slider)

---

## Replaying in RViz

The bag file contains everything needed for a full replay:
```bash
# Terminal A — play back the recorded run
ros2 bag play Runs/Run_<version>_<source>_<date>_<time>_<id>/ship_data/

# Terminal B — launch visualisation (subscribes to replayed topics)
source v1/install/setup.bash   # or v2/install/setup.bash
ros2 launch visualisation visual_launch.py
```

---

## Stopping and restarting

`Start_MUTE.sh` already calls this for you on completion or Ctrl+C, but you can run it
directly any time to force a clean stop:
```bash
bash restart.sh
```
This kills all MUTE ROS nodes, clears DDS shared memory, and restarts the ROS daemon.
Verify everything is gone with `ros2 node list` (should return empty) — if stale nodes
remain, `ros2 daemon stop && ros2 daemon start` flushes the DDS discovery cache.

---

## Advanced: manual per-node startup

For debugging a single node in isolation, each one has its own launcher under `exec/` —
these are **not** used by `Start_MUTE.sh`, which starts every node itself with the right
environment variables already set:

```bash
bash exec/Start_env.sh          # Terminal 1 — environment
bash exec/Start_pathplan.sh     # Terminal 2 — path planning (prompts 1/2/3 interactively)
bash exec/Start_mammals.sh      # Terminal 3 — mammals (reads mammals_config.yaml)
bash exec/Start_speedOpt.sh     # Terminal 4 — speed optimization (prompts 1/2/3 interactively)
bash exec/Start_ship.sh         # Terminal 5 — ship
bash exec/Start_noiseSource.sh  # Terminal 6 — noise source
```
Start them in this order (each depends on services/topics the previous ones provide) —
`environment` first, `ship` only after `path planning` and `mammals` are already running
(speed optimization needs to discover mammal topics before it can run its GA), and
`noise source` any time after `ship`. Since none of `MUTE_PATHPLAN_MODE`,
`MUTE_OPT_MODE`, `MUTE_GENERATE_STATES`, etc. are set in this mode, every prompt each node
would normally show appears for real — this is genuinely a manual/debugging path, not a
faster way to run a voyage.

---

## Tips

- **Checking which settings a run used**: open that run's `info.yaml` — it records the
  pipeline version, source mode, run ID, ship type, start position, and mammal topics.
- **Resuming interrupted speed optimization** (v1 only): the GA checkpoints its
  population to `v1/src/ship/case_studies/Case_3/optimal_population_<gen>.csv` every 20
  generations — pass the latest one via the interactive menu's option 3 if you're running
  a node manually (see [Advanced](#advanced-manual-per-node-startup)).
- **A run that "does nothing useful"**: the most common cause is a stale `sighted_at` in
  `sighting.yaml` — check `ga_progress.csv`'s `f_min` column; if the cost barely changes
  across generations, the mammal forecast was probably too diffuse to give the optimizer
  any real signal to act on.
- **`pkill -f "ros2 run"` does not work** here — the nodes run as installed Python
  executables, not via `ros2 run` as a wrapper process; use `restart.sh` instead.
