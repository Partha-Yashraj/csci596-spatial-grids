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

Both CUDA methods matched the CPU histogram bin for bin on the four-atom wraparound test, including the two-cell-per-axis case. They also matched the CPU at all three cutoffs on the 16,384-atom Assignment 6 snapshot.

The benchmark used one NVIDIA Tesla P100 (16 GB) on USC Discovery with CUDA 12.6 and 100 histogram bins. Each measurement is the median of three runs after one warm-up per method and cutoff. The all-pairs method checked 134,209,536 candidate pairs at every cutoff.

| Cutoff | Grid candidate pairs | All-pairs kernel (ms) | Grid kernel (ms) | All-pairs total (ms) | Grid total (ms) | Grid speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5 | 3,620,758 | 3.892 | 0.479 | 4.161 | 1.017 | 4.09× |
| 5 | 28,976,751 | 4.049 | 3.521 | 4.311 | 3.958 | 1.09× |
| 10 | 134,209,536 | 17.475 | 19.584 | 17.745 | 20.084 | 0.88× |

Speedup is all-pairs total time divided by grid total time. Total time includes grid construction and transfers. [Raw timings](results/p100-timings.csv)

![End-to-end grid speedup at cutoffs 2.5, 5, and 10 on a Tesla P100](results/p100-speedup.png)

At cutoff 2.5, the grid checked about 2.7% as many candidates as all-pairs and finished 4.09× faster. At cutoff 5, the end-to-end gain narrowed to 1.09×. At cutoff 10, the box had only two cells per axis, so every cell was within the search neighborhood under wraparound. The grid still checked every pair and took about 13% longer than all-pairs. The faster method changed between cutoffs 5 and 10 for this snapshot and implementation. Tests on other particle counts or GPU models would show how far that result generalizes.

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

## Optional size comparison

Tile the Assignment 6 snapshot twice along each axis to get 131,072 atoms in a box with twice the original side lengths. This preserves the density and box proportions. The larger box repeats the original arrangement, so it is a controlled performance input derived from the same simulation.

```sh
python3 scripts/replicate_snapshot.py data/pos.d data/pos-131072.d
sbatch --time=00:30:00 scripts/discovery-benchmark.slurm data/pos.d data/pos-131072.d
```

The CUDA methods and CPU checks use the same cutoffs and bins for each input. The two-snapshot job uses one GPU for the entire comparison and identifies the input size in the `particles` column of the combined timing CSV. The extended wall-time request allows for the larger CPU all-pairs reference.
