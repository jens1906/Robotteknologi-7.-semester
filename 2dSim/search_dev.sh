#!/usr/bin/env bash
# Runs the lost-leader search in the 2D sim from the current sources, in the go2_sim2d image
# (no ROS needed on the host). Mounts follow_anywhere_ws/src, go2_scenarios and go2_sim2d
# read-only, builds sim + leader_search + navigation_cpp into a workspace on the host
# (SEARCH_WS, default /tmp/search_ws; kept between runs, rebuilt incrementally) and runs the
# given command in it, or opens a shell.
#
#   ./search_dev.sh ros2 launch go2_sim2d search_eval.launch.py world:=search_offices viewer:=true
#   ./search_dev.sh ros2 run go2_sim2d search_batch --hard --runs 10 --jobs 4
#   ./search_dev.sh ros2 launch go2_sim2d lidar_sim.launch.py world:=office   # lidar_graph on the fake cloud
#   ./search_dev.sh                       # shell, everything built and sourced
#
# Needs the image: (cd 2dSim && docker compose build). The viewer needs X11: xhost +local:docker
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname "$here")"
ws="${SEARCH_WS:-/tmp/search_ws}"
mkdir -p "$ws"

tty_flags=()
[ -t 0 ] && tty_flags=(-it)

# The command runs after the build, with everything sourced; no command: an interactive shell.
cmd="${*:-bash}"

exec docker run --rm "${tty_flags[@]}" \
  --net=host --ipc=host --security-opt label=disable \
  -e DISPLAY="${DISPLAY:-}" -e QT_X11_NO_MITSHM=1 \
  -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$repo/follow_anywhere_ws/src:/src/faw:ro" \
  -v "$repo/Gazebo/src/go2_scenarios:/src/go2_scenarios:ro" \
  -v "$repo/2dSim/src/go2_sim2d:/src/go2_sim2d:ro" \
  -v "$ws:/ws" \
  go2_sim2d:latest bash -c '
set -e
source /opt/ros/lyrical/setup.bash
mkdir -p /ws/src
for p in leader_search navigation_cpp lidar_graph follow_anywhere_interfaces unitree_go unitree_api; do
  ln -sfn /src/faw/$p /ws/src/$p
done
ln -sfn /src/go2_scenarios /ws/src/go2_scenarios
ln -sfn /src/go2_sim2d /ws/src/go2_sim2d
cd /ws
echo "building (first time ~1 min) ..."
colcon build --symlink-install --packages-up-to leader_search navigation_cpp lidar_graph go2_sim2d \
  --cmake-args -DCMAKE_BUILD_TYPE=Release > /ws/build.log 2>&1 || { tail -30 /ws/build.log; exit 1; }
source install/setup.bash
exec '"$cmd"'
'
