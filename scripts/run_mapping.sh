#!/usr/bin/env bash
# Makes a map from a recording, with everything in its usual place:
#
#   data/bags/<name>     recordings: directories of ROS 2 bags, or .db3 and .mcap files
#   data/config          your configuration, the files of GLIM
#   data/maps/<name>     the maps, with all points in points.ply
#
# usage: scripts/run_mapping.sh [bag] [--config <directory>] [--map <directory>] [options of glim-cli]
#
#   bag        name in data/bags, or a path. Without it: the newest one in data/bags
#   options    for example --duration 60, --view or --record map.rrd
#
# Needs no ROS. Builds glim-cli first if necessary, with the GPU if the configuration uses it.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
data=$root/data
config=$data/config
bag="" map="" options=() features=()

fail() { echo "error: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) sed -n '2,/^set/{/^#/s/^# \{0,1\}//p}' "$0"; exit ;;
    --config | --map | --duration | --record)
      [ $# -ge 2 ] || fail "$1 needs a value"
      case $1 in
        --config) config=$2 ;;
        --map) map=$2 ;;
        *) options+=("$1" "$2") ;;
      esac
      shift ;;
    -*) options+=("$1") ;;
    *) [ -z "$bag" ] || fail "more than one bag: $bag and $1"; bag=$1 ;;
  esac
  shift
done

if [ -z "$bag" ]; then
  bag=$(ls -dt "$data"/bags/* 2>/dev/null | head -n 1) || true
  [ -n "$bag" ] || fail "no bag in $data/bags"
elif [ ! -e "$bag" ]; then
  [ -e "$data/bags/$bag" ] || fail "there is no $bag, neither here nor in $data/bags"
  bag=$data/bags/$bag
fi
[ -f "$config/config.json" ] || fail "no config.json in $config"

name=$(basename "$bag")
name=${name%.db3}
map=${map:-$data/maps/${name%.mcap}}
# Before the build, which can take minutes
[ -z "$(ls -A "$map" 2>/dev/null)" ] || fail "$map is not empty. Delete it, or choose another place with --map"

echo "bag:    $bag"
echo "config: $config"
echo "map:    $map"

sed '/^ *\/\//d' "$config/config.json" | grep '_gpu' > /dev/null && features+=(gpu)
[[ " ${options[*]-} " =~ \ --(view|record)\  ]] && features+=(viewer)
glim_cli=(cargo run --release --quiet --manifest-path "$root/Cargo.toml" -p glim-cli --features "${features[*]-}" --)

"${glim_cli[@]}" "$bag" "$config" "$map" ${options[@]+"${options[@]}"}
"${glim_cli[@]}" export "$map" "$map/points.ply"
