#!/usr/bin/env bash
# Runs region_nav (or better_nav + lidar_graph as the baseline) in the 2D sim and scores the run against the ground
# truth. Uses the go2_sim2d image (no ROS needed on the host); builds into WORK (default /tmp/region_nav_sim).
#
#   tools/sim/sim_eval.sh region narrow_doors 60          # MODE WORLD SECONDS [ROBOT_RADIUS] [ROBOT_WIDTH]
#   tools/sim/sim_eval.sh baseline warehouse 120
#   tools/sim/sim_eval.sh region warehouse 120 0.35 0.70  # MPC footprint matching the sim's 0.35 m circle
#   TAG=rect LIDAR_ARGS="-p regionMaxIterations:=0" tools/sim/sim_eval.sh region warehouse 120 0.35 0.70
#                                                         # extra lidar_region parameters; TAG names the output files
#
# Result: WORK/out/MODE-WORLD.json (collisions, path, leader distance and visibility, regions that hold a visible wall),
# WORK/out/MODE-WORLD-trace.json (regions over time) and the node logs. Picture of the region at time T:
#   tools/sim/sim_eval.sh plot WORLD T                   # -> WORK/out/region-WORLD-T.png
# The sim robot is a circle of ROBOT_RADIUS (sim default 0.35); the MPC plans with ROBOT_WIDTH x 0.70 (default 0.31,
# the Go2). Leaders start walking at 15 s.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
faw="$(cd "$here/../../.." && pwd)"          # follow_anywhere_ws/src
repo="$(cd "$faw/../.." && pwd)"              # holds 2dSim, Gazebo
work="${WORK:-/tmp/region_nav_sim}"
mkdir -p "$work/ws" "$work/out"
osqp_deps="$faw/../build/navigation_cpp/_deps"   # offline OSQP sources, if there are any
deps_mount=(); deps_args=""
if [ -d "$osqp_deps/osqp-src" ]; then
  deps_mount=(-v "$osqp_deps:/deps:ro")
  deps_args="-DFETCHCONTENT_SOURCE_DIR_OSQP=/deps/osqp-src -DFETCHCONTENT_SOURCE_DIR_QDLDL=/deps/qdldl-src"
fi
mode="$1" world="$2" third="${3:-60}" tag="${TAG:-$2}" lidar_args="${LIDAR_ARGS:-}"
docker run --rm -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-57}" -e ROBOT_RADIUS="${4:-0.35}" -e ROBOT_WIDTH="${5:-0.31}" \
  -v "$faw:/src/faw:ro" -v "$repo/Gazebo/src/go2_scenarios:/src/go2_scenarios:ro" \
  -v "$repo/2dSim/src/go2_sim2d:/src/go2_sim2d:ro" "${deps_mount[@]}" -v "$here:/tools:ro" \
  -v "$work/ws:/ws" -v "$work/out:/out" go2_sim2d:latest bash -c '
set -e
source /opt/ros/lyrical/setup.bash
mkdir -p /ws/src && cd /ws
for p in follow_anywhere_interfaces unitree_api unitree_go region_nav lidar_graph better_nav; do ln -sfn /src/faw/$p /ws/src/$p; done
ln -sfn /src/go2_scenarios /ws/src/go2_scenarios; ln -sfn /src/go2_sim2d /ws/src/go2_sim2d
colcon build --symlink-install --packages-up-to region_nav lidar_graph better_nav go2_sim2d \
  --cmake-args -DCMAKE_BUILD_TYPE=Release '"$deps_args"' > /ws/build.log 2>&1 || { tail -30 /ws/build.log; exit 1; }
source install/setup.bash
MODE='"$mode"' WORLD='"$world"' ARG='"$third"' TAG='"$tag"'
if [ $MODE = plot ]; then
  python3 /tools/plot_region.py /out/region-$TAG-trace.json $WORLD $ARG /out/region-$TAG-$ARG.png; exit
fi
cd /tmp
ros2 launch /tools/lidar_sim_r.launch.py world:=$WORLD seed:=1 viewer:=false \
  lidar_graph:=$([ $MODE = baseline ] && echo true || echo false) > /out/$MODE-$TAG-sim.log 2>&1 &
if [ $MODE = region ]; then
  ros2 run region_nav lidar_region_node --ros-args --params-file \
    /ws/install/region_nav/share/region_nav/config/lidar_region_params.yaml '"$lidar_args"' \
    --log-level lidar_region:=debug > /out/$MODE-$TAG-lidar.log 2>&1 &
  ros2 run region_nav follow_leader_region --ros-args -p robot_width:=$ROBOT_WIDTH > /out/$MODE-$TAG-mpc.log 2>&1 &
else
  ros2 run better_nav follow_leader_cpp > /out/$MODE-$TAG-mpc.log 2>&1 &
fi
python3 /tools/monitor.py $WORLD $ARG /out/$MODE-$TAG.json
kill $(jobs -p) 2>/dev/null; sleep 1
'
