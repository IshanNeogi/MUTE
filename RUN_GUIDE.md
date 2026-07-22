# MUTE Run Guide

## What MUTE does

MUTE simulates a commercial ship transiting Southern Resident Killer Whale (SRKW) habitat
in the Salish Sea, and searches for a route and/or speed profile that reduces the ship's
underwater noise exposure to nearby mammals while accounting for the pilotage cost
(time + distance) of the voyage. Every part of the pipeline — the ship's source noise, how
that noise attenuates to a mammal's location, and where the mammals actually are — feeds
into a single optimization loop that a genetic algorithm (GA) searches over.

There are two independent pipeline versions, kept as fully separate colcon workspaces
(`v1/`, `v2/`) so they never collide on package names. **The real difference between them
is the speed-optimization framework** — v1 was implemented by Akash Venkateshwaran and
optimizes speed against a fixed schedule (**ETA-bound**); v2 optimizes speed per waypoint
with schedule as an output (**waypoint-bound**). v2 is the newer of the two and has proven
more reliable in practice:

| | v1 | v2 |
|---|---|---|
| **Speed optimization** | ETA-bound — one value per fixed *time* interval (GA), against a fixed schedule | Waypoint-bound — one value per *waypoint* (GA), with acceleration-limited kinematics, schedule as an output |
| **Route optimization** | Planned to keep using OMPL long-term | Planned to move to a `pymoo`-based GA (not yet implemented) |
| **Where it lives** | `v1/src/*` | `v2/src/*` |

**Route (path) optimization is not currently working reliably in either version** — this
is a known running/implementation issue being actively fixed, not a permanent design
limit. **Right now, only speed optimization is actually demonstrated** by either pipeline;
everywhere this guide says "route optimization," treat it as describing intended/target
behaviour rather than something you should expect to reproduce today.

This guide focuses on **running a manual/test voyage yourself** — editing the two config
files and launching `Start_MUTE.sh` directly. The standalone browser simulator
(`simulator/sim.py`, `Start_sim.sh`) also has known bugs still being fixed and isn't
covered in depth here.

---

## Quick Start

```bash
bash build.sh            # first time only (or after pulling code changes) — builds both v1 and v2
```
Edit `config/voyage_config.yaml` and `config/sighting.yaml` (see the two sections below),
then:
```bash
bash Start_MUTE.sh
```
With no arguments this prompts you for `v1` or `v2` — **select `v2`** (see the note below
step 2 of [What happens, node by node](#what-happens-node-by-node): a default `v1` run
skips route optimization anyway, so `v2` gives the more representative one-button result
right now). It then runs entirely in `test` mode (no prompts beyond that — see
[Source mode](#source-mode-test-vs-simulator)), and at the end automatically generates an
HTML visualisation of the completed run — open `visualisation.html` from that run's folder
under `Runs/` (see [Run directory contents](#run-directory-contents)) in any browser to see
the result. Everything below explains what happens during that run and how to configure it
well.

---

## Configuring a voyage — `config/voyage_config.yaml`

Every field below is read directly by the ROS nodes at startup — there's no separate
"compile" step, just edit and re-run.

### `voyage`
```yaml
voyage:
  name: "Basic Testing"
```
Purely descriptive — shown in the simulator UI and written into its `ship_state.yaml`.
Not read by v1/v2's ROS pipeline at all. Name your scenario however helps you tell runs
apart later (the run folder itself already carries a unique ID — see
[Run directory contents](#run-directory-contents)).

### `ship`
```yaml
ship:
  name: "OKIANA"
  type: "Other"
  length_ft: 697.18
  min_speed_kn: 8.0
  max_speed_kn: 14.5
  acceleration_limit_kn_per_hr: 9.0
```
- `name` — descriptive only.
- `type` — feeds the JOMOPANS-ECHO ship source-level model (see
  [Ship source level](#ship-source-level--jomopans-echo)) directly. Recognized categories
  with dedicated low-frequency behaviour are `"Containership"`, `"Vehicle Carrier"`,
  `"Tanker"`, `"Bulker"`, and `"Cruise"`; anything else (including `"Other"`) falls back to
  a generic profile. Pick the closest real category if you want a realistic source
  spectrum — the exact label matters to the model, not just for display.
- `length_ft` — also a direct JOMOPANS-ECHO input (longer ships are louder at a given
  speed). Use the real vessel length if you're modelling a specific ship.
- `min_speed_kn` / `max_speed_kn` — the GA's search bounds in **both** v1 and v2. Keep
  these realistic for the vessel class — too wide a range just gives the GA more useless
  search space to cover for the same population/generation budget (see
  [Speed optimization](#speed-optimization-genetic-algorithm) for why that matters).
- `acceleration_limit_kn_per_hr` — max allowed `|Δspeed|` between consecutive optimizer
  decision points (consecutive *time* steps in v1, consecutive *waypoints* in v2). In v2
  this is also the literal physical ramp rate the ship node uses to bring its actual speed
  toward the GA's target — so it's not just a GA constraint there, it directly shapes the
  simulated ship's kinematics.

### `route`
```yaml
route:
  waypoints_csv: "simulator/baselinePath.csv"
  num_waypoints: 30
```
- `waypoints_csv` — path (relative to the repo root) to the CSV defining the baseline
  route: columns are `index, speed_kn, lon, lat`, one row per point. **Both v1 and v2 read
  this same file** — v1 uses it as the OMPL start/end/baseline path (and can bend away
  from it); v2 always follows it exactly, just optimizing the speed at each point.
- `num_waypoints` — **[v2 only]**. `baselinePath.csv` is densely sampled (hundreds of
  rows) — too many to use directly as GA decision variables (each one is a free variable
  the GA must search over). This downsamples to an evenly-spaced subset of that size,
  always keeping the first and last row exactly (ship start/end position is never
  affected). **How to set it well**: this is a direct dimensionality-vs-search-budget
  tradeoff. With the GA's fixed budget (pop=20, 500 generations — see below), ~30
  waypoints converges cleanly; ~300 does not (confirmed empirically — the GA goes
  essentially flat long before 500 generations, because the same evaluation budget now
  has to cover a search space with 10x the free variables). If you want a finer-grained
  speed profile, raise the GA's population size and/or generation count to compensate
  (`pop_size`/`num_gen` in `v2/src/speed_optimization/speed_optimization/py_speed_optimizer.py`)
  rather than just raising `num_waypoints` alone.

### `pilotage`
```yaml
pilotage:
  time_rate_per_day: 10000.0     # $/day
  distance_rate_per_nm: 50.0     # $/NM
```
Linear cost model: `cost = distance_rate_per_nm × distance_NM + time_rate_per_day × elapsed_days`.
This is reported in `simulation_results.txt` and the live pilotage panel in the HTML
dashboard — it is **not** currently a term in the GA's own objective function (the GA
optimizes noise exposure only, subject to the distance/acceleration/schedule
*constraints* described below — pilotage cost is a downstream number you read off the
result, not something the optimizer trades against noise directly).

### `optimization`
```yaml
optimization:
  sel_max_weight: 0.95
  schedule_slack_hr: 0.75   # [v1 only]
  dist_tolerance_nm: 0.5    # [v1 only]
  time_penalty_weight: 10.0 # [v2 only]
```
- `sel_max_weight` — blend weight between the single worst-exposed mammal and the mean
  across all mammals: `cost = w·max(SEL) + (1−w)·mean(SEL)`. `1.0` optimizes purely for
  the loudest-affected mammal (ignores how the others fare); `0.0` optimizes purely for
  the average (a very loud exposure to one mammal can get washed out by several quiet
  ones). `0.95` is a reasonable "mostly worst-case, but not blind to everyone else"
  default — lower it if you have several mammals and want the GA to actually trade off
  between them rather than fixating on whichever one happens to be closest.
- `schedule_slack_hr` — **[v1 only]**. v1 fixes total voyage time (ETA) before the GA
  runs, since its GA operates on a fixed timestep grid, not waypoints. Without slack, the
  ETA is exactly the baseline nominal transit time, giving the GA zero room to slow down
  anywhere without also having to speed up elsewhere to compensate — in practice, close
  to no freedom to trade speed for quiet. This adds extra minutes to the published ETA so
  there's real room to plan speed changes. Larger slack → more freedom to slow down near
  mammals, at the cost of a slower nominal schedule.
- `dist_tolerance_nm` — **[v1 only]**. The GA's speed profile must integrate to
  (approximately) the same total distance as the route; this is the allowed slack on that
  distance-matching constraint, in nautical miles. It's a numerical-precision allowance,
  not a schedule allowance — keep it small (large values let the GA "cheat" the distance
  constraint rather than genuinely respecting the route length).
- `time_penalty_weight` — **[v2 only]**. v2 has no fixed schedule (route is fixed, speeds
  are free, so total time is an output) — without a time cost, the GA has no reason not to
  just slow the whole voyage down uniformly instead of trading speed for quiet only near
  mammals. This is the cost (same units as the SEL objective, ~100–115 in practice)
  charged per hour later than the baseline-speed schedule; arriving early is never
  penalized. `0` = no time pressure at all; `~5–15` = mild pressure, real tradeoffs get
  made (recommended starting point); `~50–100` = heavy pressure, the optimizer barely
  tolerates running late.

### `simulator`
```yaml
simulator:
  port: 8765
  real_secs_per_sim_min: 60.0
  update_hz: 10
  state_interval_min: 30.0
  pipeline_version: "v2"   # whatever you last set it to — toggle as needed
```
All of this is read only by `simulator/sim.py`, not by a manual `Start_MUTE.sh` run — see
the brief [note on the simulator](#a-note-on-the-simulator) at the end. `pipeline_version`
picks which version the simulator triggers when it needs to re-run the optimizer; it has
no effect when you run `Start_MUTE.sh` yourself (you choose the version directly, either
interactively or as its first argument).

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
what both the OMPL route optimizer and the speed-optimization GA read directly (as
`mammal_motion_configs[i]['csv_path']`) to know where each mammal will be at any point in
their own search.

In short: **a recent, accurate sighting produces a tight Layer 1 mode and a confident
Layer 2 path; a stale one produces a diffuse Layer 1 mode (wide KDE) and a Layer 2 path
that's not much more than a shrug.** The optimizer can only be as good as this input.

---

## Running `Start_MUTE.sh`

```bash
bash Start_MUTE.sh              # prompts for v1 or v2
bash Start_MUTE.sh v1           # skip the prompt
bash Start_MUTE.sh v1 test      # explicit — "test" is already the default
```

### Source mode: test vs. simulator

The optional second argument (`test` or `simulator`, default `test`) is how the pipeline
knows whether it's a manual run you triggered or one the simulator triggered
automatically. You'll never need to pass `simulator` by hand — that's exclusively how
`simulator/sim.py` invokes this same script. In `test` mode, every interactive prompt this
script would otherwise show (the path-planning menu, the speed-optimization menu, the
mammal-topic confirmation) is already auto-answered by environment variables the script
sets — see below — so in practice you won't see any of them; `test` vs `simulator` mainly
shows up in each run's folder name (`_test_` vs `_sim_`) and in which auto-answers apply
where an explicit env var isn't already set.

### What happens, node by node

Each step below corresponds to a numbered phase the script prints (`[1/6]` … `[6/6]`).
The theory behind each is expanded in the [Theory](#theory) section further down.

1. **Environment** (`environment` package) — serves bathymetry, shoreline polygons, and
   shipping-lane polygons to every other node via ROS services. Nothing else can start
   meaningfully without this.
2. **Path planning** (`path_planning` package) —
   - **v1**: loads the baseline route CSV and computes a nominal ETA (+
     `schedule_slack_hr`). `Start_MUTE.sh` sets `MUTE_PATHPLAN_MODE=1`, which is
     path-planning's own **"run the baseline route as-is, skip OMPL"** option — so a
     `Start_MUTE.sh` v1 run does **not** run route optimization; only the speed GA (step 6)
     does. This is the current default specifically because OMPL route optimization
     (`ABIT*`, see [Route optimization](#route-optimization-v1s-planned-approach-currently-unreliable)) has known
     running issues that aren't fully resolved yet — not a deliberate permanent choice.
     You can still try it (change `MUTE_PATHPLAN_MODE=1` to `2`/`3` near the top of
     `Start_MUTE.sh`, or run `path_planning` manually — see
     [Advanced](#advanced-manual-per-node-startup)) but don't expect it to be reliable
     until that work lands.
   - **v2**: publishes the fixed, downsampled waypoint list immediately — no route
     optimization here yet at all (unlike v1, there's no mode to switch on): v2's route
     optimization hasn't been built yet, and is planned to use a `pymoo`-based GA rather
     than OMPL when it is.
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
   `/speed_ready`, ETA, and a valid start state before it starts moving.
6. **Speed optimization** (`speed_optimization` package) — waits for mammal topics to
   appear, then runs the genetic algorithm described in
   [Speed optimization](#speed-optimization-genetic-algorithm). Auto-answered via
   `MUTE_OPT_MODE`/`MUTE_OPT_CONFIRM_TOPICS` (v1: always mode `"2"`, optimize).

Once the ship signals it's reached its destination (`ship_track.csv` saved), the script
tears everything down (`restart.sh`), then — for a `test`-mode run only — automatically
generates and opens the HTML visualisation.

---

## Run directory contents

Every run gets its own folder under `Runs/`:
```
Runs/Run_<version>_<source>_<date>_<time>_<id>/
```
e.g. `Runs/Run_v1_test_2026-07-13_14-32-07_483920/` — `<version>` is `v1`/`v2`, `<source>`
is `test`/`sim`, and `<id>` is a 6-digit ID computed deterministically from the other
three fields (so it's reproducible, not random, but effectively unique per run). Both
versions write into this same shared folder.

```
info.yaml                          version, source, run ID, ship type, ETA, start position, mammal topics
original_waypoints.csv             [v1] waypoints from the baseline route CSV
optimized_waypoints.csv            [v1] OMPL-optimized waypoints (same as original if option 1 was ever chosen)
waypoints.csv                      [v2] the fixed, downsampled waypoint list actually used
original_speeds.csv                speeds from the baseline route CSV
optimized_speeds.csv               GA-optimized speeds
ga_progress.csv                    generation, f_min, and (v1) path_diff / (v2) total_time_hr per generation
simulation_results.txt             arrival time, distance, pilotage cost breakdown
ship_track.csv                     ship lat/lon/heading/speed_knots per simulated minute
source_noise_spl.csv               ship source SPL per simulated minute per frequency band
speed_opt_convergence.png          GA convergence curve
optimized_speed_and_positions.png  [v1] speed profile, ship+mammal tracks, SPL spectrum
ship_data/ship_data_0.db3          ROS 2 bag — /ship_state, /clock, /source_noise_spl,
                                    /optimized_speeds, /ship_optimized_waypoints, /m*_state
mammal_data/<topic>_received_level.csv   received level + lat/lon/heading/speed per mammal per timestep
mammal_data/<topic>_state_TL/            TL bag file per mammal
logs/*.log                         full stdout/stderr from every node in this run
visualisation.html                 generated automatically at the end of a test-mode run
```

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
principles inside a GA's inner loop (which evaluates thousands of candidate speed
profiles). Instead, both pipelines use a Radial Basis Function (RBF) interpolator
(`v1/src/noise_propagation_model/.../models/RBF/`) pre-fit to a physics-based propagation
model's outputs — at runtime, querying `(ship_lat, ship_lon, mammal_lat, mammal_lon)`
returns an interpolated TL estimate in a fraction of the time a full physics solve would
take, which is what actually makes running a GA over this objective tractable at all.

### Noise exposure objective (SEL)

For each candidate speed profile, the GA computes, per mammal, per timestep: source
level minus transmission loss = received level at the mammal's (forecast) position. These
are converted to energy, summed over the whole voyage, and converted back to a single
Sound Exposure Level (SEL) per mammal (dB re 1 µPa²·s or ·h depending on the timestep
units used). The final cost blends the worst-exposed mammal against the mean across all
of them, per `sel_max_weight` (see above). Note: an audiogram-based hearing-threshold
function exists in the codebase (`audiog.py`, calibrated from a 2017 JASA killer-whale
behavioural-audiogram study) but is **not currently applied** to the objective — the
current cost is raw received SEL, not "SEL above hearing threshold."

### Route optimization (v1's planned approach, currently unreliable)

**Not exercised by a default `Start_MUTE.sh` run, and not currently reliable even if you
enable it** — this is v1's intended long-term route-optimization approach, but it has
known running issues still being worked through (see the note under step 2 of
[What happens, node by node](#what-happens-node-by-node) above). v2 has no route
optimization implemented yet at all — the plan there is a `pymoo`-based GA instead of
OMPL, to keep both optimization stages (route and speed) on the same framework. This
section describes what v1's OMPL approach does when enabled (mode `2`/`3`), as a
description of the target design, not a guarantee of what you'll see today.

v1's path planning node runs OMPL's `ABIT*` (Advanced Batch Informed Trees) planner over
an SE2 (x, y, heading) state space, using a custom `NoiseObjective`
(`v1/src/path_planning/path_planning/new_objectives2.py`) whose state cost is the *mean*
transmission loss (via the same RBF model) from that point to every currently-known
mammal — the planner searches for a path that maximizes this (i.e. minimizes proximity /
maximizes attenuation) subject to reaching the goal, staying in the shipping lane, and
respecting the shoreline. This runs continuously in a background thread (mode `"2"`),
re-solving and shrinking its per-solve time budget after the first solution, so the route
keeps refining while the rest of the simulation proceeds. Mammal positions used here are a
**one-time snapshot taken at startup** — the route does not keep re-bending as mammals
move during the voyage.

### Speed optimization (genetic algorithm)

Both versions use `pymoo`'s single-objective GA (population 20, 500 generations, with an
adaptive polynomial mutation rate 0.3→0.01 and SBX crossover rate 0.95→0.7 over the run —
higher exploration early, more exploitation later), searching directly for a speed
profile that minimizes the SEL objective above, seeded with a jittered version of the
baseline speed profile rather than a purely random initial population.

- **v1 — ETA-bound**: one decision variable per fixed **time** step
  (`timestep = 0.15 h` ≈ 9 minutes), with two constraints: total distance covered must
  match the route length (within `dist_tolerance_nm`), and `|Δspeed|` between consecutive
  timesteps must not exceed `acceleration_limit_kn_per_hr`. Because the route is
  fixed-schedule (ETA), and mammal positions are pre-cached against a fixed time grid,
  this is fully vectorizable and the same mammal trajectory is reused across the whole GA
  population every generation.
- **v2 — waypoint-bound**: one decision variable per **waypoint** (see `num_waypoints`), with a single
  acceleration constraint (no distance constraint — the fixed route already guarantees
  total distance by construction) plus the `time_penalty_weight` lateness cost added
  directly into the objective. Because each candidate's own speeds determine how long it
  takes to reach each waypoint, mammal positions must be re-evaluated per-candidate,
  per-generation (looked up at each candidate's own candidate-specific arrival time) —
  slightly more expensive per evaluation than v1, but this is what lets it directly
  penalize "arriving late" as part of the same cost the GA is minimizing.

**Getting a good result out of the GA**: the population/generation budget above (pop=20,
500 gens ≈ 10,000 evaluations) was tuned against ~30 decision variables. Push
`num_waypoints` (v2) or shrink `timestep` (v1) much higher without also raising the GA's
budget, and convergence visibly degrades — not because of a deeper flaw, but because
population-based search fundamentally needs more evaluations to cover a higher-dimensional
space with the same confidence. Check `ga_progress.csv`'s `f_min` column after a run — if
it's still trending down steeply at generation 500 rather than having flattened out, the
GA didn't actually converge and the result shouldn't be read as "optimal."

### Mammal motion forecasting

Covered in full under [Configuring mammal sightings](#configuring-mammal-sightings--configsightingyaml)
above — the O-U-process Layer 1 (most-likely-current-position) + Layer 2
(most-likely-forward-path) pipeline that turns a `sighted_at` timestamp and position into
the actual trajectory every other subsystem treats as ground truth.

### Pilotage cost

`cost = distance_rate_per_nm × total_distance_NM + time_rate_per_day × elapsed_days`, a
straightforward linear model reported in `simulation_results.txt` and the run's live cost
panel — see the note under [`pilotage`](#pilotage) above regarding its relationship (or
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
  pipeline version, source mode, run ID, ship type, ETA, start position, and mammal
  topics.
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

---

## A note on the simulator

`simulator/sim.py` (launched via `Start_sim.sh`) is a standalone, no-ROS browser
visualisation of a voyage that can trigger `Start_MUTE.sh` itself (in `simulator` source
mode) whenever the set of visible mammals changes during playback. It has known bugs
currently being worked through and isn't documented in depth here yet — this guide will
be extended once it's stable.
