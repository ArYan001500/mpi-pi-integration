# Estimating π with MPI

This project was part of the **Parallel Processing** course taught by **Prof. Massoud Reza Hashemi** at **Isfahan University of Technology (IUT)**. All reported benchmarks ran on the university's computing cluster.

Eight ranks split a billion midpoint evaluations on a three-node cluster. The median wall time was **0.4422 s**. In that median trial, the ranks spent **3.4451 s** in total. The sum counts time on all eight ranks, including time spent waiting in the final reduction.

![Wall time for a billion intervals at one to twelve ranks](data/scaling.png)

## Run a small case

On Linux, use a C11 compiler, Open MPI, Make and Python 3.9 or later. Run the commands from the repository root as a regular user.

```sh
make check
python3 results.py
```

The test splits 101 intervals across three ranks. The first two ranks should get 34 intervals each and the last should get 33. It also checks the maximum and sum of rank times and compares both integration grids with a serial calculation. The second command reads [the recorded trials](data/trials.csv) and needs only Python.

## Three ways to do the integration

[pi_mpi.c](pi_mpi.c) integrates a quarter of the unit circle. Rank `r` starts with interval `r + 1` and advances by the number of ranks. The compensated build sums blocks of 256 terms, then combines the block sums with Kahan summation. Near the upper endpoint it evaluates `1 - x` from the interval index to avoid subtracting two nearly equal values.

[pi_smooth.c](pi_smooth.c) uses the substitution `x = 1 - u²`. This gives the smoother integrand `8u²√(2 - u²)`. Richardson extrapolation combines the midpoint estimates at `n` and `n/2` as `(4 M(n) - M(n/2)) / 3`.

| Run | Ranks | Fine intervals | Evaluations | Median wall time | Worst absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 8 | 1,000,000,000 | 1,000,000,000 | 0.4422 s | 1.28e-13 |
| Compensated | 12 | 8,000,000,000 | 8,000,000,000 | 2.3577 s | 7.66e-16 |
| Richardson | 8 | 8,192 | 12,288 | 2.0434 ms | 1.22e-16 |

![Time and error for compensated midpoint runs](data/accuracy-time.png)

## Repeat the measurements

For the three runs above, build once with `make`. The following examples assume a shared working directory and a hostfile called `hosts.txt` with three allocated nodes, four physical cores per node and four slots per line (for example, `node-a slots=4`). If storage is local to each node, put the binaries at the same absolute path on every node.

```sh
make
mpiexec --hostfile hosts.txt --map-by node --bind-to core -n 8 ./build/pi
mpiexec --hostfile hosts.txt --map-by node --bind-to core -n 12 ./build/compensated
mpiexec --hostfile hosts.txt --map-by node --bind-to core -n 8 ./build/richardson
```

For the full sweep on shared storage, run [benchmark.py](benchmark.py). It builds each fixed interval count separately and writes logs and a JSON summary under `runs/`.

```sh
python3 benchmark.py --output runs/main --ranks 1 2 4 8 12 --repeats 3 \
  --accuracy-n 1000000000 4000000000 8000000000 \
  --launcher-arg=--hostfile --launcher-arg="$PWD/hosts.txt" \
  --launcher-arg=--map-by --launcher-arg=node --launcher-arg=--bind-to --launcher-arg=core
python3 benchmark.py --output runs/extension --ranks 8 --extension --repeats 5 \
  --launcher-arg=--hostfile --launcher-arg="$PWD/hosts.txt" \
  --launcher-arg=--map-by --launcher-arg=node --launcher-arg=--bind-to --launcher-arg=core
```

Each rank starts its own timer after a barrier and stops after the numerical reduction. The wall time is the maximum of those elapsed times. The recorded data cover 33 main trials and 35 extension trials with GCC 11.4 and Open MPI 4.1.2. The two 101-interval checks are excluded.

The program prints `error64` against the nearest double to π. [results.py](results.py) instead converts the binary result exactly to a decimal number before comparing it with a longer reference. That distinction explains why a run can print zero for `error64` and still have a small error in the table.
