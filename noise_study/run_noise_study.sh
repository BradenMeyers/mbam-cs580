#!/usr/bin/env bash
# Sensor-noise study: how the round-2 geodesic (Zw -> 0) on torpedo_cg_25 changes when one sensor group is noisier.
# Each run multiplies the listed channel sigmas (u v w = DVL, p q r = gyro, phi theta psi = AHRS, z = depth,
# n = prop rpm) and follows the sloppiest FIM direction to the boundary. About 4 minutes per run on a laptop CPU.
# Output: results/torpedo_cg_25__s0[__<tag>].npz, summarized at the end.
# Run from the repository root:  bash noise_study/run_noise_study.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
G="$PY scripts/geodesic.py --model torpedo_cg_25 --params parameters_25"

$G                                                                         # baseline: nominal sensor sigmas
$G --sigma-scale "u=3,v=3,w=3,p=3,q=3,r=3,phi=3,theta=3,psi=3,z=3,n=3" --tag uniform_x3
$G --sigma-scale "z=5"                                --tag depth_x5
$G --sigma-scale "u=5,v=5,w=5"                        --tag dvl_x5
$G --sigma-scale "p=5,q=5,r=5,phi=5,theta=5,psi=5"    --tag imu_ahrs_x5

$PY scripts/summarize_geodesics.py "results/torpedo_cg_25__s0*.npz"
