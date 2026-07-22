#!/bin/bash
# Manual single-node launcher — not called by Start_MUTE.sh (either version).
# Run from anywhere: bash exec/Start_mammals.sh [--interactive | --config PATH]
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

source v1/install/setup.bash
python3 v1/src/mammals/launch/mammals_launch_new.py "$@"
