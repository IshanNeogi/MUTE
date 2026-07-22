"""ROS 2 script to manage marine-mammal nodes for a case study.

Default mode  : reads mammals_config.yaml and schedules all mammals automatically.
Interactive mode: pass --interactive to use the menu-driven interface instead.
"""
import argparse
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from rclpy.executors import MultiThreadedExecutor

from custom_interfaces.srv import BoundsService
from mammals.launch_utils import (
    MammalManager, TimeWatcher,
    find_src_dir, prompt_for_new_case, prompt_float,
)


def get_bounds(node):
    client = node.create_client(BoundsService, 'bounds_service')
    node.get_logger().info('Waiting for BoundsService...')
    while not client.wait_for_service(timeout_sec=1.0):
        node.get_logger().info('  … still waiting for BoundsService')
    request = BoundsService.Request()
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future)
    if future.result() is not None:
        resp = future.result()
        node.get_logger().info(
            f"Received bounds: max_lat={resp.max_lat}, min_lat={resp.min_lat}, "
            f"max_lon={resp.max_lon}, min_lon={resp.min_lon}"
        )
        return resp
    else:
        node.get_logger().error(f"BoundsService call failed: {future.exception()}")
        return None


def load_from_config(config_path: Path, manager: MammalManager) -> int:
    """Load and schedule all mammals from a YAML config file. Returns count scheduled."""
    print(f"Loading mammal config: {config_path.resolve()}")
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        return 0

    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Failed to parse config file: {e}")
        return 0

    entries = config.get('mammals', [])
    if not entries:
        print("No mammals found in config file.")
        return 0

    print(f"Found {len(entries)} mammal entries in '{config_path.name}'.")
    scheduled = 0
    for i, entry in enumerate(entries):
        try:
            motion            = str(entry.get('motion', 'linear'))
            csv_path          = str(entry.get('csv_path') or '')
            sighting_waypoint = int(entry.get('sighting_waypoint', 0))
            manager.initialise_from_config(
                species           = int(entry.get('species', 0)),
                lat               = float(entry['latitude']),
                lon               = float(entry['longitude']),
                depth             = float(entry['depth']),
                heading           = float(entry['heading']),
                speed             = float(entry['speed']),
                start_clock       = int(entry.get('start_clock', 0)),
                motion            = motion,
                csv_path          = csv_path,
                sighting_waypoint = sighting_waypoint,
            )
            scheduled += 1
        except (KeyError, ValueError, TypeError) as e:
            print(f"  Skipping entry {i + 1}: {e}")

    print(f"Scheduled {scheduled}/{len(entries)} mammals.")
    return scheduled


def run_interactive(manager: MammalManager, watch: TimeWatcher):
    """Menu-driven mammal lifecycle loop."""
    while watch.behind_eta():
        species = int(prompt_float("Species    :"))
        manager.show_history(species=species)
        print("""
        1) Initialise mammal
        2) Terminate mammal
        q) Quit
        """)
        sel = input("> ").strip().lower()
        if sel == "1":
            manager.initialise(species=species)
        elif sel == "2":
            manager.terminate(species=species)
        elif sel == "q":
            break


def kill_all_mammal_nodes():
    subprocess.run('kill $(pgrep -f "mammal_exe")', shell=True)


def prompt_generate_mammal_states(workspace_root: Path) -> bool:
    """Ask the user whether to regenerate mammal states from sightings before spawning."""
    sighting_yaml = workspace_root / 'config' / 'sighting.yaml'
    generator     = workspace_root / 'mammalMotion' / 'generate_mammal_state.py'

    if not generator.exists():
        print(f"[mammal state generator not found at {generator}]")
        return False

    _env_gen = os.environ.get('MUTE_GENERATE_STATES', '').strip()
    if _env_gen:
        ans = 'y'
        print("\nGenerate mammal states from sightings before spawning? (y/n): y  [auto]")
    else:
        ans = input(
            "\nGenerate mammal states from sightings before spawning? (y/n): "
        ).strip().lower()
    if ans != 'y':
        return False

    if not sighting_yaml.exists():
        print(f"Sighting config not found: {sighting_yaml}")
        return False

    print(f"Running mammal state generator ...")
    source_mode = os.environ.get('MUTE_SOURCE', 'test').strip() or 'test'
    result = subprocess.run(
        ['python3', str(generator), '--export-type', source_mode],
        cwd=str(workspace_root / 'mammalMotion'),
    )
    if result.returncode != 0:
        print(f"Generator exited with code {result.returncode} — aborting launch.")
        sys.exit(1)

    print("Mammal state generation complete.")
    return True


def main():
    parser = argparse.ArgumentParser(description="MUTE mammal launcher")
    parser.add_argument(
        '--interactive', action='store_true',
        help='Use the interactive menu instead of the config file'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to mammals YAML config (default: mammals_config.yaml at workspace root)'
    )
    args = parser.parse_args()

    rclpy.init()
    watch = TimeWatcher()
    bounds_node = rclpy.create_node('bounds_service_client')

    executor = MultiThreadedExecutor()
    executor.add_node(watch)
    executor.add_node(bounds_node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()

    src  = find_src_dir(Path(__file__))
    base = src / "mammals"
    kde_dir  = base / "kde_models"
    workspace = src.parent.parent

    if not args.interactive:
        prompt_generate_mammal_states(workspace)

    if args.interactive:
        case_dir = prompt_for_new_case(base)
    else:
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        case_dir = base / "case_studies" / f"Run_{timestamp}"
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"Case directory: {case_dir}")

    try:
        if args.interactive:
            # Interactive menu runs during the simulation — need both /clock and /ETA
            print("Waiting for /clock & /ETA ...")
            while rclpy.ok() and not watch.ready():
                time.sleep(0.1)
        else:
            # Config mode: spawn start_clock=0 mammals before the ship starts so the
            # speed optimizer can discover their topics and run the GA.  Only /ETA is
            # needed at this point; /clock arrives later when the ship starts.
            print("Waiting for /ETA from path planning ...")
            while rclpy.ok() and watch.eta is None:
                time.sleep(0.1)
        if not rclpy.ok():
            return

        bounds = get_bounds(bounds_node)
        if bounds is None:
            print("Failed to get bounds, exiting.")
            return

        manager = MammalManager(case_dir, kde_dir, watch, bounds)

        if args.interactive:
            print("Interactive session begins.")
            while rclpy.ok() and watch.behind_eta():
                run_interactive(manager, watch)
                time.sleep(0.2)
        else:
            config_path = Path(args.config) if args.config else (src.parent.parent / 'config' / 'mammal_configs' / 'mammals_config.yaml')
            count = load_from_config(config_path, manager)
            if count == 0:
                print("No mammals scheduled — exiting.")
                return
            print("Mammals spawned. Waiting for simulation to complete ...", flush=True)
            # Guard: behind_eta() asserts ready(), so check ready() first to avoid
            # crashing while the clock hasn't started yet (GA still running).
            while rclpy.ok() and (not watch.ready() or watch.behind_eta()):
                time.sleep(0.5)

        print(f"Simulation complete. ETA={watch.eta}, final time={watch.simulation_time}")

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("\nShutting down ROS ...")
        try:
            executor.shutdown()
            watch.destroy_node()
            bounds_node.destroy_node()
            rclpy.shutdown()
        except Exception as e:
            print(f"Shutdown error (can be ignored): {e}")

        print("Cleaning up stray mammal_exe processes ...")
        kill_all_mammal_nodes()
        print("Done.")


if __name__ == "__main__":
    main()
