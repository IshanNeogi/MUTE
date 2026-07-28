#!/bin/bash
# One-button MUTE launch — runs either pipeline version:
#   v1 — OMPL route optimization + fixed-schedule speed optimization
#   v2 — fixed waypoints, acceleration-limited waypoint speeds + time penalty
#
# Usage: bash Start_MUTE.sh [v1|v2] [test|simulator]
#
# Version selection (1st arg):
#   - Defaults to v2 (the actively-developed pipeline) if omitted.
#   - Pass v1 explicitly to run the legacy OMPL pipeline instead. This is also
#     how the simulator invokes it (see simulator/sim.py), using
#     config/voyage_config.yaml's simulator.pipeline_version.
#
# Source mode (2nd arg):
#   - Defaults to "test" — a manual run you triggered yourself.
#   - The simulator explicitly passes "simulator" when it triggers a run
#     (see simulator/sim.py's Simulation._call_optimizer). This is exported as
#     MUTE_SOURCE for the ROS nodes — it's what tags each Runs/ folder's name
#     (test/sim) and lets v1's speed_optimizer auto-skip its interactive
#     prompts on simulator-triggered runs.
#
# Logs for all nodes are written to the ship's Run directory under logs/.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

VERSION="${1:-v2}"

if [ "$VERSION" != "v1" ] && [ "$VERSION" != "v2" ]; then
    echo "Invalid version '$VERSION' — expected v1 or v2."
    exit 1
fi

SOURCE_MODE="${2:-test}"
if [ "$SOURCE_MODE" != "test" ] && [ "$SOURCE_MODE" != "simulator" ]; then
    echo "Invalid source mode '$SOURCE_MODE' — expected test or simulator."
    exit 1
fi
export MUTE_SOURCE="$SOURCE_MODE"

source "$VERSION/install/setup.bash"

if [ "$VERSION" = "v1" ]; then
    export MUTE_PATHPLAN_MODE=1
    export MUTE_OPT_MODE=2
fi
export MUTE_GENERATE_STATES=1
export MUTE_OPT_CONFIRM_TOPICS=1
# Without this, Python stdout is block-buffered when redirected to a log file
# (not a tty) — prints like GA generation progress would sit unflushed for a
# long time instead of showing up live to progress_bar_wait_for's polling below.
export PYTHONUNBUFFERED=1

if [ "$VERSION" == "v2" ]; then
    # Run directory created upfront (tools/make_run_dir.py) — every v2 node
    # reads it from MUTE_RUN_DIR at startup instead of waiting on the ship
    # node to create and broadcast it partway through the launch sequence.
    # Logs and route maps are written straight into it from the start;
    # nothing stages in a temp dir first. [v2 only] — v1 still creates its
    # own run directory internally (ship node), unchanged.
    RUN_DIR=$(python3 tools/make_run_dir.py "$VERSION" "$SOURCE_MODE")
    export MUTE_RUN_DIR="$RUN_DIR"
    TMPLOG="$RUN_DIR/logs"

    # Baseline route map — plotted immediately, before any nodes start,
    # straight from config/voyage_config.yaml's route.waypoints_csv (no
    # pipeline output needed yet). Also snapshots the baseline as
    # baseline_waypoints.csv — the viz dashboard's "original route" trace for
    # v2 runs reads this, not waypoints.csv (which is the optimized result).
    python3 tools/plot_route_maps.py baseline \
        "$RUN_DIR/baseline_path_map.png" "$RUN_DIR/baseline_waypoints.csv"
else
    TMPLOG="/tmp/mute_${VERSION}_launch_logs"
    rm -rf "$TMPLOG" && mkdir -p "$TMPLOG"
fi

LAUNCH_START=$SECONDS
ENV_PID="" PP_PID="" MAMMAL_PID="" NS_PID="" SHIP_PID="" OPT_PID=""

# ── Cleanup — kills all tracked PIDs then runs restart.sh ────────────────────
cleanup() {
    echo ""
    echo "Shutting down — killing all MUTE ($VERSION) nodes..."
    for pid in "$OPT_PID" "$SHIP_PID" "$NS_PID" "$MAMMAL_PID" "$PP_PID" "$ENV_PID"; do
        [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
    done
    # v2's mammals_launch_new.py runs until externally signaled (no /ETA to know
    # when the voyage is "done"), unlike v1 where it exits on its own once /ETA
    # is reached — harmless no-op if the process already exited.
    pkill -TERM -f mammals_launch_new 2>/dev/null || true
    sleep 1
    bash restart.sh
    echo "Clean. Exiting."
    exit 1
}

trap cleanup INT TERM

elapsed() { echo $(( SECONDS - LAUNCH_START )); }

# Waits for a pattern in a log file, printing elapsed time each second.
# Respects Ctrl+C — cleanup trap fires if the user interrupts during a wait.
wait_for() {
    local logfile="$1"
    local pattern="$2"
    local label="$3"
    local t0=$SECONDS
    printf "  %-52s" "$label ..."
    while ! grep -q "$pattern" "$logfile" 2>/dev/null; do
        sleep 1
        printf "\r  %-52s [%ds]" "$label ..." $(( SECONDS - t0 ))
    done
    printf "\r  ✓ %-50s [%ds]\n" "$label" $(( SECONDS - t0 ))
}

# Repeats a (possibly multi-byte) character N times without going through
# `tr`, which operates byte-wise and mangles multi-byte UTF-8 characters like
# █/░ (confirmed: `tr ' ' '█'` emits N copies of just block char's *first*
# byte, not N whole characters, even under a UTF-8 locale).
repeat_char() {
    local char="$1" n="$2"
    if [ "$n" -gt 0 ]; then
        printf "%.0s${char}" $(seq 1 "$n")
    fi
}

# [v2 only] Renders a live progress bar from a growing log file instead of
# streaming its raw contents — replaces the old `tail -f` of speedopt.log +
# ship.log, which produced garbled/interleaved output (this function's own
# \r redraw was racing against tail's writes) and buried real content under
# `==> file <==` banners every time the two files interleaved.
#
# Polls `logfile` once a second for the latest "<label> line matching
# progress_regex" (an extended regex with exactly two numeric capture groups:
# current, total — e.g. "GA running: gen ([0-9]+) / ([0-9]+)" or
# "Ship progress: waypoint ([0-9]+) / ([0-9]+)"), redrawing a bar in place
# until done_pattern (a plain grep pattern) appears, signaling completion.
# Before any progress line has appeared yet (e.g. GA still generating mammal
# paths, or waiting on mammal states), falls back to a plain elapsed spinner.
progress_bar_wait_for() {
    local logfile="$1"
    local progress_regex="$2"
    local done_pattern="$3"
    local label="$4"
    local t0=$SECONDS
    local bar_width=30

    while ! grep -q "$done_pattern" "$logfile" 2>/dev/null; do
        local match cur tot
        match=$(grep -oE "$progress_regex" "$logfile" 2>/dev/null | tail -1)
        if [[ -n "$match" ]]; then
            cur=$(grep -oE '[0-9]+' <<< "$match" | sed -n '1p')
            tot=$(grep -oE '[0-9]+' <<< "$match" | sed -n '2p')
        else
            cur=""; tot=""
        fi

        if [[ -n "$cur" && -n "$tot" && "$tot" -gt 0 ]]; then
            local pct=$(( cur * 100 / tot ))
            (( pct > 100 )) && pct=100
            local filled=$(( pct * bar_width / 100 ))
            local empty=$(( bar_width - filled ))
            local bar
            bar="$(repeat_char '█' "$filled")$(repeat_char '░' "$empty")"
            printf "\r  %-28s [%s] %3d%%  (%d/%d)  [%ds]\033[K" \
                "$label" "$bar" "$pct" "$cur" "$tot" $(( SECONDS - t0 ))
        else
            printf "\r  %-28s starting... [%ds]\033[K" "$label" $(( SECONDS - t0 ))
        fi
        sleep 1
    done

    local full_bar
    full_bar="$(repeat_char '█' "$bar_width")"
    printf "\r  ✓ %-28s [%s] 100%%  [%ds]\033[K\n" "$label" "$full_bar" $(( SECONDS - t0 ))
}

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║          MUTE ($VERSION) — Starting pipeline           ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── 1. Environment ────────────────────────────────────────────────────────────
echo "[1/6] Environment node"
ros2 run environment envi_exe > "$TMPLOG/env.log" 2>&1 &
ENV_PID=$!
wait_for "$TMPLOG/env.log" "Envi Node is started" "Bounds service"

# ── 2. Path planning ──────────────────────────────────────────────────────────
if [ "$VERSION" = "v1" ]; then
    echo "[2/6] Path planning node  (mode 1 — case study)"
else
    echo "[2/6] Path planning node  (v2 — GA-based lateral-offset route optimization)"
fi
ros2 run path_planning navig_exe > "$TMPLOG/pathplan.log" 2>&1 &
PP_PID=$!
if [ "$VERSION" = "v1" ]; then
    wait_for "$TMPLOG/pathplan.log" "Received shiplane" "Ship lane loaded"
else
    # v2 now runs a route-optimization GA (against real sighting-driven mammal
    # paths) between fetching the shipping lane and publishing waypoints —
    # waiting on "Received shiplane" here would let mammals_launch_new.py
    # (step 3) start regenerating the same mammal-path CSVs path_planning's
    # GA is still using, mid-run. Wait for the GA to actually finish instead,
    # showing live progress from its "GA running: gen X / Y" log line.
    progress_bar_wait_for "$TMPLOG/pathplan.log" \
        'GA running: gen ([0-9]+) / ([0-9]+)' "Optimized route (" \
        "Route optimization"
    # Optimized route map — plotted the instant the GA finishes and
    # path_planning saves waypoints.csv straight to $RUN_DIR (it already
    # knows MUTE_RUN_DIR from the start, no waiting on the ship node).
    python3 tools/plot_route_maps.py optimized \
        "$RUN_DIR/waypoints.csv" "$RUN_DIR/optimized_path_map.png"
fi

# ── 3. Mammal nodes ───────────────────────────────────────────────────────────
echo "[3/6] Mammal nodes  (generating states from sightings)"
python3 -u "$VERSION/src/mammals/launch/mammals_launch_new.py" > "$TMPLOG/mammals.log" 2>&1 &
MAMMAL_PID=$!
wait_for "$TMPLOG/mammals.log" "Mammals spawned" "Mammals spawned"
echo "      (individual mammal nodes initialize 30-40 s in background)"

# ── 4. Noise source ───────────────────────────────────────────────────────────
echo "[4/6] Noise source node"
ros2 run noise_source_model noise_source_exe > "$TMPLOG/noise_source.log" 2>&1 &
NS_PID=$!
wait_for "$TMPLOG/noise_source.log" "SourceModel Node is started" "Noise source ready"

# ── 5. Ship ───────────────────────────────────────────────────────────────────
echo "[5/6] Ship node"
ros2 run ship ship_exe > "$TMPLOG/ship.log" 2>&1 &
SHIP_PID=$!
wait_for "$TMPLOG/ship.log" "Standby" "Ship standing by — waiting for ready signals"

# ── 6. Speed optimizer ────────────────────────────────────────────────────────
if [ "$VERSION" = "v1" ]; then
    echo "[6/6] Speed optimizer  (mode 2 — optimize from ship_state.yaml waypoint)"
else
    echo "[6/6] Speed optimizer  (v2 — waypoint-indexed speeds + time penalty)"
fi
ros2 run speed_optimization opt_exe > "$TMPLOG/speedopt.log" 2>&1 &
OPT_PID=$!
wait_for "$TMPLOG/speedopt.log" "Starting GA\|Voyage definition loaded" "Optimizer running"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  All nodes up. Simulation running."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Speed-optimization GA — live progress from its "GA running: gen X / Y" log
# line (v2's speed_optimization node now emits this in the same format
# path_planning's route-opti GA already does — see py_pymoo_config.py).
# "(GA complete)" disambiguates from the second, generic "/speed_ready"
# publish save_speeds_and_signal() does afterward.
progress_bar_wait_for "$TMPLOG/speedopt.log" \
    'GA running: gen ([0-9]+) / ([0-9]+)' "Published /speed_ready (GA complete)" \
    "Speed optimization GA"

# Ship simulation — no fixed ETA/total distance to measure progress against
# in v2 (see py_ship.py's class docstring), but the fixed waypoint count is
# known from the start; "Ship progress: waypoint X / Y" tracks against that.
progress_bar_wait_for "$TMPLOG/ship.log" \
    'Ship progress: waypoint ([0-9]+) / ([0-9]+)' "Saved ship_track.csv" \
    "Ship simulation"

echo ""

# Gracefully signal nodes by executable name so the signal reaches the actual
# Python process, not just the ros2 run wrapper.
echo "  Signaling nodes to save and exit..."
pkill -TERM -f noise_source_exe   2>/dev/null || true
pkill -INT  -f mammal_exe         2>/dev/null || true
pkill -INT  -f opt_exe            2>/dev/null || true
pkill -TERM -f mammals_launch_new 2>/dev/null || true
sleep 5   # give Python nodes time to flush CSVs in their finally/destroy_node

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
printf  "  Total elapsed: %ds\n" "$(elapsed)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Locate run directory ─────────────────────────────────────────────────────
if [ "$VERSION" == "v2" ]; then
    # $RUN_DIR was created upfront — logs and route maps were written
    # straight into it throughout, nothing to copy.
    echo "  Logs saved → $RUN_DIR/logs/"
else
    RUN_DIR=$(grep -o "Run directory: .*" "$TMPLOG/ship.log" | head -1 | sed 's/Run directory: //')
    if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
        mkdir -p "$RUN_DIR/logs"
        cp "$TMPLOG"/*.log "$RUN_DIR/logs/"
        echo "  Logs saved → $RUN_DIR/logs/"
    else
        echo "  Warning: could not find run directory. Logs in $TMPLOG/"
    fi
fi

# Note: when running in simulator mode, the simulator itself (simulator/sim.py's
# Simulation._watch()) discovers this run's Runs/ folder from the "Run complete.
# Directory: ..." line above (captured via its own copy of this script's stdout)
# and links it into its own RunningData/<session_id>/linked_runs.yaml — no
# copying needed here.

# ── Restart ───────────────────────────────────────────────────────────────────
echo ""
echo "Running restart..."
bash restart.sh
echo ""
echo "Run complete. Directory: ${RUN_DIR:-$TMPLOG}"

# ── Auto-generate visualisation ────────────────────────────────────────────────
# Only for manual/test runs — the run folder's name encodes its source
# (Run_<version>_test_..._<id> vs Run_<version>_sim_..._<id>). Simulator-triggered
# runs already have their own live map in the browser, so skip it there.
if [ -n "$RUN_DIR" ] && [[ "$(basename "$RUN_DIR")" == *_test_* ]]; then
    echo ""
    echo "Generating visualisation..."
    bash exec/Start_viz.sh "$RUN_DIR"
else
    echo "Start viz: ./exec/Start_viz.sh"
fi
