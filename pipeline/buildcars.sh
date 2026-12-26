#!/bin/bash
# Builds all parked cars, four at a time: ./buildcars.sh [first] [last]
cd "$(dirname "$0")"; python3 -c "from carspecs import CARS; print('\n'.join(c['n'] for c in CARS[${1:-0}:${2:-99}]))" | OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -d '\n' -P 4 -I{} python3 carbody.py ../public/world/cars {}
