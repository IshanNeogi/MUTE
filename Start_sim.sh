#!/bin/bash
# Standalone browser-based route/sighting editor (serves http://localhost:8765).
# Run from anywhere: bash Start_sim.sh
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# Reset the simulator's source-of-truth folder for this run, then seed it
# with the baseline path/speed the ship starts following when sim starts.
rm -rf simulator/source
mkdir -p simulator/source
cp config/baselinePath.csv simulator/source/baselinePath.csv

python3 simulator/sim.py
