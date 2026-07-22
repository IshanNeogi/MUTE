#!/bin/bash
# Standalone browser-based route/sighting editor (serves http://localhost:8765).
# Run from anywhere: bash Start_sim.sh
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

python3 simulator/sim.py
