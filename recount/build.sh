#!/bin/bash
# Build the recount.  Run once, inside the conda env (see README step 1).
set -e
CXX=${CXX:-g++}
$CXX -O3 -march=x86-64-v3 -mbmi2 -fopenmp -std=c++17 -o recount recount.cpp \
     -I"$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" -lglpk
./recount 2>&1 | head -1 || true
echo "built ./recount"
