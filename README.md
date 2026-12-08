# When Do Spatial Grids Speed Up GPU Pair Counting?

CSCI 596 final project · Partha Yashraj

## Problem

A pair-distance histogram shows which separations between atoms are common. For short-range structure, only pairs below a chosen cutoff contribute. The Assignment 6 all-pairs approach still visits roughly 134 million unique pairs for a 16,384-atom snapshot. This project asks when a spatial grid saves enough distance checks to make the entire calculation faster on one GPU.

## Methods

| CUDA method | How it finds qualifying pairs |
| --- | --- |
| All-pairs with cutoff | Visit every unique pair. Reject out-of-range pairs using squared distance before taking a square root or updating the histogram. |
| Spatial grid with the same cutoff | Group atoms into cells at least as wide as the cutoff. Visit the same and neighboring cells with periodic wraparound, then apply the same distance test. |

Both methods will count a qualifying pair once and produce the same integer histogram. A serial C implementation provides a correctness reference, including a small periodic-boundary test.

## Expected results

The grid should help most for larger snapshots and short cutoffs. For smaller inputs or wider cutoffs, grid construction, transfers, and uneven work across threads may offset the saved distance checks. The benchmark will vary particle count and cutoff on one Discovery GPU and report candidate pair counts, kernel time, and total runtime including setup and transfers.

## Project status

- **Implemented:** CPU reference, both CUDA methods, and a Discovery validation and benchmark job.
- **Pending:** run the CUDA checks and timing sweep on Discovery, then summarize the measured results.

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
