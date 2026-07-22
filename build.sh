#!/bin/bash
set -e

# Builds MUTE's two independent colcon workspaces — separate build/install dirs
# so they never collide on package names (both trees contain a package
# literally called "ship", "path_planning", etc.):
#   v1/src -> v1/build, v1/install
#   v2/src -> v2/build, v2/install
#
# Usage:
#   bash build.sh        # build both (default — what a fresh clone needs)
#   bash build.sh v1      # build only v1
#   bash build.sh v2      # build only v2

BUILD_TYPE=RelWithDebInfo

build_workspace() {
    local version="$1"
    echo ""
    echo "=== Building $version ($version/src -> $version/build, $version/install) ==="
    colcon build \
            --base-paths "$version/src" \
            --build-base "$version/build" \
            --install-base "$version/install" \
            --merge-install \
            --symlink-install \
            --cmake-args "-DCMAKE_BUILD_TYPE=$BUILD_TYPE" "-DCMAKE_EXPORT_COMPILE_COMMANDS=On" \
            -Wall -Wextra -Wpedantic
}

case "${1:-}" in
    v1) build_workspace v1 ;;
    v2) build_workspace v2 ;;
    "") build_workspace v1; build_workspace v2 ;;
    *)
        echo "Usage: bash build.sh [v1|v2]  (no argument builds both)"
        exit 1
        ;;
esac

echo ""
echo "Build complete."
