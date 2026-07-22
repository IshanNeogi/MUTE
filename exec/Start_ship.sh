#!/bin/bash
# Manual single-node launcher — not called by Start_MUTE.sh (either version).
# Run from anywhere: bash exec/Start_ship.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

source v1/install/setup.bash
ros2 run ship ship_exe
