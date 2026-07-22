#!/bin/bash
# One-button MUTE launch — runs either pipeline version:
#   v1 — OMPL route optimization + fixed-schedule speed optimization
#   v2 — fixed waypoints, acceleration-limited waypoint speeds + time penalty
#
# Usage: bash Start_MUTE.sh [v1|v2] [test|simulator]
#
# Version selection (1st arg):
#   - Pass v1 or v2 to skip the prompt. This is how the simulator invokes it
#     (see simulator/sim.py), using config/voyage_config.yaml's
#     simulator.pipeline_version.
#   - Run with no argument for an interactive prompt (manual use).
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
cd /workspaces/MUTE

VERSION="$1"
if [ -z "$VERSION" ]; then
    echo ""
    echo "Which MUTE pipeline version do you want to run?"
    select choice in "v1 (OMPL path optimization)" "v2 (fixed waypoints)"; do
        case $REPLY in
            1) VERSION="v1"; break ;;
            2) VERSION="v2"; break ;;
            *) echo "Please enter 1 or 2." ;;
        esac
    done
fi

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
# (not a tty) — prints like GA generation progress would sit unflushed for
# a long time instead of showing up live in the tailed logs below.
export PYTHONUNBUFFERED=1

TMPLOG="/tmp/mute_${VERSION}_launch_logs"
rm -rf "$TMPLOG" && mkdir -p "$TMPLOG"

LAUNCH_START=$SECONDS
ENV_PID="" PP_PID="" MAMMAL_PID="" NS_PID="" SHIP_PID="" OPT_PID="" TAIL_PID=""

# ── Cleanup — kills all tracked PIDs then runs restart.sh ────────────────────
cleanup() {
    echo ""
    echo "Shutting down — killing all MUTE ($VERSION) nodes..."
    for pid in "$TAIL_PID" "$OPT_PID" "$SHIP_PID" "$NS_PID" "$MAMMAL_PID" "$PP_PID" "$ENV_PID"; do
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
    # GA is still using, mid-run. Wait for the GA to actually finish instead.
    wait_for "$TMPLOG/pathplan.log" "Optimized route (" "Route optimization complete"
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
echo "  Optimizer prints progress every 20 generations."
echo "  Tailing optimizer and ship logs (Ctrl+C to abort):"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Stream optimizer + ship output to terminal while waiting for completion
tail -n 0 -f "$TMPLOG/speedopt.log" "$TMPLOG/ship.log" &
TAIL_PID=$!

# Wait until ship saves ship_track.csv (marks end of simulation)
wait_for "$TMPLOG/ship.log" "Saved ship_track.csv" "Simulation complete"

kill "$TAIL_PID" 2>/dev/null || true
TAIL_PID=""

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

# ── Copy logs to run directory ────────────────────────────────────────────────
RUN_DIR=$(grep -o "Run directory: .*" "$TMPLOG/ship.log" | head -1 | sed 's/Run directory: //')
if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
    mkdir -p "$RUN_DIR/logs"
    cp "$TMPLOG"/*.log "$RUN_DIR/logs/"
    echo "  Logs saved → $RUN_DIR/logs/"
else
    echo "  Warning: could not find run directory. Logs in $TMPLOG/"
fi

# Note: when running in simulator mode, the simulator itself (simulator/sim.py's
# Simulation._watch()) discovers this run's Runs/ folder from ship.log and links
# it into its own RunningData/<session_id>/linked_runs.yaml — no copying needed here.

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
