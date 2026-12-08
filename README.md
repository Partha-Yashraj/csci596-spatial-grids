# When Do Spatial Grids Speed Up GPU Pair Counting?

CSCI 596 final project · Partha Yashraj

## Problem

A pair-distance histogram shows which separations between atoms are common. For short-range structure, only pairs below a chosen cutoff contribute. The Assignment 6 all-pairs approach still visits roughly 134 million unique pairs for a 16,384-atom snapshot. This project asks when a spatial grid saves enough distance checks to make the entire calculation faster on one GPU.

## Methods

| CUDA method | How it finds qualifying pairs |
| --- | --- |
| All-pairs with cutoff | Visit every unique pair. Reject out-of-range pairs using squared distance before taking a square root or updating the histogram. |
| Spatial grid with the same cutoff | Group atoms into cells at least as wide as the cutoff. Visit the same and neighboring cells with periodic wraparound, then apply the same distance test. |

Both CUDA methods count each qualifying pair once and use the same distance and binning rules. A serial C implementation provides a correctness reference.

## Validation and results

Both CUDA methods matched the CPU histogram bin for bin on the four-atom wraparound test at both cutoffs. They also matched on the 16,384-atom Assignment 6 snapshot and a 131,072-atom periodic replication at all three benchmark cutoffs.

Discovery job `15892109` used one NVIDIA Tesla P100 (16 GB), CUDA 12.6, and 100 histogram bins. The table reports medians of three timed runs per method and cutoff, following one warm-up. All-pairs checked 134,209,536 candidate pairs at the smaller size and 8,589,869,056 at the larger size. Grid speedup is all-pairs total time divided by grid total time.

| Atoms | Cutoff | Grid candidate pairs | All-pairs kernel (ms) | Grid kernel (ms) | All-pairs total (ms) | Grid total (ms) | Grid speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 2.5 | 3,620,758 | 3.938 | 0.483 | 4.205 | 0.964 | 4.36× |
| 16,384 | 5 | 28,976,751 | 4.038 | 3.567 | 4.301 | 4.039 | 1.06× |
| 16,384 | 10 | 134,209,536 | 17.289 | 19.349 | 17.553 | 19.799 | 0.89× |
| 131,072 | 2.5 | 24,991,528 | 191.863 | 2.285 | 192.604 | 4.484 | 42.96× |
| 131,072 | 5 | 231,814,008 | 191.588 | 18.105 | 192.442 | 20.145 | 9.55× |
| 131,072 | 10 | 1,855,450,494 | 193.130 | 141.087 | 193.847 | 143.690 | 1.35× |

[Two-size raw timings](results/p100-two-sizes-timings.csv) · [Earlier single-size run](results/p100-timings.csv)

![End-to-end grid speedup at three cutoffs for the two input sizes on a Tesla P100](results/p100-speedup.png)

At cutoff 10, the smaller box had two cells along each axis. With periodic wraparound, every cell was a neighbor, and the grid checked every pair. It took about 13% longer than all-pairs. The larger box had five cells per axis. Each atom searched 27 of 125 cells, and the grid checked 21.6% of possible pairs. It ran 1.35× as fast at the same cutoff.

Cutoff 2.5 gave the largest gains at both sizes. At 16,384 atoms and cutoff 5, the median gain was modest, and one grid trial took longer than all three all-pairs trials. Both inputs came from one particle arrangement at the same density. The results describe these boxes on one GPU.

## Run the CPU reference

From the repository root:

```sh
make check
./build/rdf_cpu tests/periodic.pos 2 4
```

The arguments are an input path, a distance cutoff, and a bin count. The input starts with the three box lengths, followed by the particle count and one `x y z` row per particle. Use a positive cutoff no larger than half the shortest box side. The output is a CSV of raw counts over equal-width bins from zero up to, and excluding, the cutoff. Supply your own snapshot in this format for larger tests.

## Check Discovery GPU access

From the repository root on Discovery, use `myaccount` to identify the correct allocation and substitute it below:

```sh
sbatch --account=YOUR_ALLOCATION scripts/discovery-check.slurm
```

The job reports the CUDA compiler version and the assigned GPU model. See the [USC CARC GPU programming guide](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming).

## Validate and benchmark on Discovery

Run the job from the checkout root. It builds for a P100, then verifies both CUDA methods against the CPU on the four-particle test. It checks two cutoffs, including a case with two cells per axis that can expose duplicate searches across periodic boundaries.

```sh
sbatch scripts/discovery-benchmark.slurm
```

After the small checks pass, copy the Assignment 6 snapshot to `data/pos.d` on Discovery and submit the full comparison:

```sh
sbatch scripts/discovery-benchmark.slurm data/pos.d
```

Both CUDA methods run on the same GPU at cutoffs of 2.5, 5, and 10, with one warm-up and three timed repetitions per method. The job checks the histograms against the CPU for every cutoff. The Slurm log is `slurm-JOBID.out` and the combined results are in `build/run-JOBID/timings.csv`.

`kernel_ms` is GPU kernel time. `total_ms` starts with the snapshot in CPU memory and includes allocations, grid construction, transfers, kernel execution, and cleanup. File reading, output, and candidate counting are outside the timed region. Distance calculations use double precision, with floating-point contraction disabled on both CPU and GPU to help the bins agree at boundaries.

## Reproduce the two-size benchmark

Tile the Assignment 6 snapshot twice along each axis to get 131,072 atoms in a box with twice the original side lengths. This preserves the density and box proportions. The larger box repeats the original arrangement, so it is a controlled performance input derived from the same simulation.

```sh
python3 scripts/replicate_snapshot.py data/pos.d data/pos-131072.d
sbatch --time=00:30:00 scripts/discovery-benchmark.slurm data/pos.d data/pos-131072.d
```

The CUDA methods and CPU checks use the same cutoffs and bins for each input. The two-snapshot job uses one GPU for the entire comparison and identifies the input size in the `particles` column of the combined timing CSV. The extended wall-time request allows for the larger CPU all-pairs reference.
