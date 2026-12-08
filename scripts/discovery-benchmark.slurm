#!/bin/bash
#SBATCH --job-name=rdf-benchmark
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=p100:1
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%j.out

set -eo pipefail

if (( $# > 2 )); then
    echo "Usage: sbatch scripts/discovery-benchmark.slurm [SNAPSHOT [SECOND_SNAPSHOT]]" >&2
    exit 1
fi
for snapshot in "$@"; do
    if [[ ! -r "$snapshot" ]]; then
        echo "Cannot read snapshot: $snapshot" >&2
        exit 1
    fi
done

module load "${CUDA_MODULE:-cuda}"
set -u
nvcc --version
srun nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
make check cuda

output="build/run-${SLURM_JOB_ID}"
mkdir -p "$output"

check_case() {
    local name="$1" snapshot="$2" cutoff="$3" bins="$4" repeats="$5"
    local method histogram timing reference="$output/$name-cpu.csv"

    ./build/rdf_cpu "$snapshot" "$cutoff" "$bins" > "$reference"
    for method in all grid; do
        histogram="$output/$name-$method.csv"
        timing="$output/$name-$method.timing.csv"
        if ! srun ./build/rdf_cuda "$method" "$snapshot" "$cutoff" "$bins" "$repeats" \
            > "$histogram" 2> "$timing"; then
            cat "$timing" >&2
            return 1
        fi
        diff -u "$reference" "$histogram"
    done
    echo "PASS: $name matches the CPU reference in every bin."
}

check_case periodic tests/periodic.pos 2 4 1
check_case two-cells tests/periodic.pos 5 4 1

label=snapshot
for snapshot in "$@"; do
    for cutoff in 2.5 5 10; do
        check_case "$label-$cutoff" "$snapshot" "$cutoff" 100 3
    done
    label=snapshot-2
done

if (( $# > 0 )); then
    awk 'FNR != 1 || NR == 1' "$output"/snapshot-*.timing.csv > "$output/timings.csv"
    echo "Benchmark timings: $output/timings.csv"
fi
