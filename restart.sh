#!/bin/bash
  # Step 1 — graceful ask first so nodes flush CSVs
  pkill -TERM -f "envi_exe|navig_exe|ship_exe|noise_source_exe|opt_exe|mammal_exe" 2>/dev/null || true
  pkill -TERM -f "mammals_launch_new" 2>/dev/null || true
  pkill -TERM -f "rosbag2_recorder|ros2 bag record" 2>/dev/null || true
  sleep 2

  # Step 2 — force-kill anything still alive
  pkill -9 -f "envi_exe|navig_exe|ship_exe|noise_source_exe|opt_exe|mammal_exe" 2>/dev/null || true
  pkill -9 -f "mammals_launch_new" 2>/dev/null || true
  pkill -9 -f "rosbag2_recorder|ros2 bag record" 2>/dev/null || true

  # Step 3 — kill the ROS2 daemon process directly (not just "stop")
  pkill -9 -f "_ros2_daemon" 2>/dev/null || true
  ros2 daemon stop 2>/dev/null || true
  sleep 1

  # Step 4 — clear all DDS shared state
  rm -f /dev/shm/fast_rtps_* 2>/dev/null || true
  rm -f /tmp/fast_rtps_* 2>/dev/null || true
  rm -rf /tmp/.ros 2>/dev/null || true

  # Step 5 — fresh daemon
  ros2 daemon start
  sleep 1

  # Step 6 — clear mammal state files
  rm -f /workspaces/MUTE/config/mammal_configs/mammals_config.yaml
  rm -f /workspaces/MUTE/config/mammal_configs/layer2_path_*.csv

  echo "Clean. Ready to run."
