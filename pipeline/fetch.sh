#!/usr/bin/env bash
# Downloads the raw geodata for the Mooswald tile (about 260 MB) into a folder.
# Usage: pipeline/fetch.sh <geo folder>     Needs: curl, unzip, python3 with pyarrow and pyproj
set -euo pipefail
geo=${1:?folder}; here=$(cd "$(dirname "$0")" && pwd); base=https://opengeodata.lgl-bw.de/data
mkdir -p "$geo"/{lod2,dgm,dom/x,dop/x}
get() { curl -fsS --retry 3 -o "$2" "$base/$1" && mkdir -p "$3" && unzip -qo "$2" -d "$3"; }
get lod2/LoD2_32_411_5318_2_bw.zip "$geo/lod2/t.zip" "$geo/lod2/LoD2_32_411_5318_2_bw" &
get dgm/dgm1_32_411_5318_2_bw.zip "$geo/dgm/t.zip" "$geo/dgm/dgm1_32_411_5318_2_bw" &
get dom1/dom1_32_411_5318_2_bw.zip "$geo/dom/t.zip" "$geo/dom/x" &
get dop20/dop20rgb_32_411_5318_2_bw.zip "$geo/dop/t.zip" "$geo/dop/x" &
for t in "transportation segment" "base land" "base land_use" "base water" "base infrastructure"; do
  set -- $t; python3 "$here/fetch_overture.py" "$1" "$2" "$geo/ov_$2.parquet"
done
wait; rm -f "$geo"/*/t.zip; echo "done: $geo"
