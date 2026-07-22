#!/usr/bin/env bash
# Start_viz.sh — generate interactive HTML visualisation for a completed MUTE run.
# Usage:
#   bash exec/Start_viz.sh            # interactive — choose a run from Runs/
#   bash exec/Start_viz.sh <run_dir>  # non-interactive — visualise that run directly
#                                      # (this is how Start_MUTE.sh auto-invokes it
#                                      # after a test-mode run finishes)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
SCRIPT_DIR="$(pwd)"

# ---- Colour helpers ----
RED='\033[0;31m'; YELLOW='\033[1;33m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'

echo -e "${CYAN}MUTE Visualisation Builder${NC}"
echo "========================================"

# ---- Source ROS workspace (needed for RBF model imports) ----
# Either workspace's noise_propagation_model package works here — the RBF model
# files themselves are symlinked identically between v1/src/ and v2/src/, and the
# viz script's own RBF import always resolves against the (v1) v1/src/ tree
# regardless of which run (v1 or v2) is being visualised.
if [[ -f "$SCRIPT_DIR/v1/install/setup.bash" ]]; then
    set +u  # colcon setup.bash references COLCON_TRACE before it is set
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/v1/install/setup.bash"
    set -u
elif [[ -f "$SCRIPT_DIR/v2/install/setup.bash" ]]; then
    set +u
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/v2/install/setup.bash"
    set -u
else
    echo -e "${YELLOW}Warning: neither v1/install/setup.bash nor v2/install/setup.bash found — RBF/RL overlay will be disabled.${NC}"
fi

if [[ $# -ge 1 ]]; then
    # ---- Non-interactive mode: run directory given directly ----
    RUN_DIR="$1"
    if [[ ! -d "$RUN_DIR" ]]; then
        echo -e "${RED}Error: '$RUN_DIR' is not a directory.${NC}"
        exit 1
    fi
    RUN_NAME="$(basename "$RUN_DIR")"
    echo ""
    echo -e "Run: ${CYAN}${RUN_NAME}${NC}"
else
    # ---- List available runs (unified under Runs/ — version/source/ID are baked
    #      into each folder name, e.g. Run_v1_test_2026-07-13_14-32-07_483920) ----
    mapfile -t runs < <([[ -d "$SCRIPT_DIR/Runs" ]] && find "$SCRIPT_DIR/Runs" -maxdepth 1 -mindepth 1 -type d -name 'Run_*' | sort -r)

    if [[ ${#runs[@]} -eq 0 ]]; then
        echo -e "${RED}Error: No run directories found in Runs/.${NC}"
        exit 1
    fi

    echo ""
    echo "Available runs:"
    for i in "${!runs[@]}"; do
        run_name="$(basename "${runs[$i]}")"
        # Mark runs that have visualisation.html already
        if [[ -f "${runs[$i]}/visualisation.html" ]]; then
            marker="${GREEN}[html]${NC}"
        else
            marker="      "
        fi
        printf "  %2d) %b %s\n" $((i+1)) "$marker" "$run_name"
    done

    echo ""
    read -rp "Select run number [1-${#runs[@]}]: " choice

    # Validate choice
    if ! [[ "$choice" =~ ^[0-9]+$ ]] || (( choice < 1 || choice > ${#runs[@]} )); then
        echo -e "${RED}Error: invalid selection '${choice}'.${NC}"
        exit 1
    fi

    RUN_DIR="${runs[$((choice-1))]}"
    RUN_NAME="$(basename "$RUN_DIR")"

    echo ""
    echo -e "Selected: ${CYAN}${RUN_NAME}${NC}"
fi

OUT_HTML="$RUN_DIR/visualisation.html"

# ---- Check if output already exists ----
if [[ -f "$OUT_HTML" ]]; then
    size_kb=$(( $(stat -c%s "$OUT_HTML") / 1024 ))
    echo -e "${YELLOW}visualisation.html already exists (${size_kb} KB).${NC}"
    if [[ $# -ge 1 ]]; then
        echo "Non-interactive mode — overwriting."
    else
        read -rp "Overwrite? [y/N]: " overwrite
        if [[ ! "$overwrite" =~ ^[Yy]$ ]]; then
            echo "Keeping existing file. Open ${OUT_HTML} in a browser."
            exit 0
        fi
    fi
fi

# ---- Validate required files ----
echo ""
echo "Checking required files ..."
required_files=(
    "ship_track.csv"
    "source_noise_spl.csv"
    "info.yaml"
    "simulation_results.txt"
)
all_ok=true
for f in "${required_files[@]}"; do
    if [[ -f "$RUN_DIR/$f" ]]; then
        echo -e "  ${GREEN}✓${NC} $f"
    else
        echo -e "  ${RED}✗${NC} $f  (missing)"
        all_ok=false
    fi
done

# Check mammal data
mammal_csv_count=$(find "$RUN_DIR/mammal_data" -name "*_received_level.csv" 2>/dev/null | wc -l)
if (( mammal_csv_count > 0 )); then
    echo -e "  ${GREEN}✓${NC} mammal_data/ (${mammal_csv_count} mammal CSV(s))"
else
    echo -e "  ${RED}✗${NC} mammal_data/*_received_level.csv  (missing)"
    all_ok=false
fi

if [[ "$all_ok" != true ]]; then
    echo ""
    echo -e "${RED}Error: Required files are missing. Ensure the simulation completed fully before running this script.${NC}"
    exit 2
fi

# ---- Run generator ----
echo ""
echo "Generating visualisation ..."
python3 "$SCRIPT_DIR/v1/src/viz/generate_viz.py" "$RUN_DIR" "$OUT_HTML"

echo ""
echo -e "${GREEN}Done!${NC} Open the following file in your browser:"
echo "  $OUT_HTML"
