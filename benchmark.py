"""Build fixed-n MPI programs and preserve stdout plus validated measurements."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286")
ROOT = Path(__file__).resolve().parent


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def parse(stdout, n, k, mode):
    lines = stdout.splitlines()
    result, = [fields(line) for line in lines if line.startswith("RESULT ")]
    ranks = [fields(line) for line in lines if line.startswith("RANK ")]
    assert (int(result["n"]), int(result["k"]), result["mode"]) == (n, k, mode)
    assert [int(r["rank"]) for r in ranks] == list(range(k))
    assert [int(r["intervals"]) for r in ranks] == [n // k + (r < n % k) for r in range(k)]
    times = [float(r["seconds"]) for r in ranks]
    assert all(t >= 0 and math.isfinite(t) for t in times)
    for field, expected in [("max", max(times)), ("sum", math.fsum(times))]:
        assert math.isclose(float(result[field]), expected, rel_tol=1e-13, abs_tol=1e-15)
    value = float(result["pi"])
    assert math.isfinite(value)
    assert float(result["error64"]) == abs(value - float(PI))
    with localcontext() as ctx:
        ctx.prec = 90
        error = abs(Decimal.from_float(value) - PI)
    grids = [fields(line) for line in lines if line.startswith("GRIDS ")]
    if mode == "smooth":
        grid, = grids
        assert int(grid["evals"]) == n + n // 2
        coarse, fine = float(grid["coarse"]), float(grid["fine"])
        assert value == fine + (fine - coarse) / 3.0
        for m, actual in [(n // 2, coarse), (n, fine)]:
            points = [(i + 0.5) / m for i in range(m)]
            reference = math.fsum(8 * u * u * math.sqrt(2 - u * u) for u in points) / m
            assert abs(actual - reference) < 5e-15
    return dict(n=n, k=k, mode=mode, pi=result["pi"], error64=result["error64"], grids=grids,
                abs_error=str(error), max_seconds=max(times), sum_seconds=float(result["sum"]),
                timer_tick=float(result["tick"]), ranks=ranks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--compiler", default="mpicc")
    p.add_argument("--launcher", default="mpiexec")
    p.add_argument("--rank-flag", default="-n")
    p.add_argument("--launcher-arg", action="append", default=[])
    p.add_argument("--stage-command", help="Executable to place each built binary on the workers.")
    p.add_argument("--msmpi-sdk")
    p.add_argument("--msmpi-bin")
    p.add_argument("--ranks", nargs="+", type=int, required=True)
    p.add_argument("--accuracy-n", nargs="*", type=int, default=[1000000000, 4000000000])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--extension", action="store_true")
    a = p.parse_args()
    if any(k <= 0 for k in a.ranks) or any(n <= 0 for n in a.accuracy_n) or a.repeats < 1:
        p.error("Rank counts, interval counts and repetitions must be positive.")
    if 8 not in a.ranks:
        p.error("The project requires the fixed eight-rank baseline.")
    out = Path(a.output).resolve()
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    if a.msmpi_bin:
        env["PATH"] = a.msmpi_bin + os.pathsep + env["PATH"]
    source = ROOT / "pi_mpi.c"
    smooth_source = ROOT / "pi_smooth.c"
    # Relative build paths also work with Windows toolchains that use ANSI paths.
    build = out / "build"
    build.mkdir(exist_ok=True)
    (build / "pi_mpi.c").write_bytes(source.read_bytes())
    if a.extension:
        (build / "pi_smooth.c").write_bytes(smooth_source.read_bytes())
    if a.msmpi_sdk:
        shutil.copytree(a.msmpi_sdk, build / "sdk", dirs_exist_ok=True)
    runs = []
    build_cmds = {}
    configs = [(1000000000, k, "baseline") for k in sorted(set(a.ranks))]
    configs += [(n, k, "compensated") for n in sorted(set(a.accuracy_n))
                for k in sorted({8, max(a.ranks)})]
    configs = [(101, 3, "baseline"), (101, 3, "compensated")] + configs
    if a.extension:
        configs = [(n, 8, mode) for n in (512, 2048, 8192)
                   for mode in ("compensated", "smooth")]
        configs.append((12288, 8, "compensated"))
    for n, k, mode in configs:
        stem = f"{mode}_n{n}"
        exe = stem + (".exe" if os.name == "nt" else "")
        if stem not in build_cmds:
            cmd = [a.compiler, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                   "-fno-math-errno", "-ffp-contract=off",
                   f"-DPI_N={n}LL", f"-DCOMPENSATED={int(mode == 'compensated')}"]
            filename = "pi_smooth.c" if mode == "smooth" else "pi_mpi.c"
            if a.msmpi_sdk:
                cmd += ["-I", "sdk", filename, "sdk/msmpi64.lib"]
            else:
                cmd += [filename, "-lm"]
            cmd += ["-o", exe]
            compiled = subprocess.run(cmd, cwd=build, env=env, text=True, capture_output=True, timeout=60)
            (raw / f"{stem}_build.txt").write_text(compiled.stdout + compiled.stderr, encoding="utf-8")
            compiled.check_returncode()
            if a.stage_command:
                staged = subprocess.run([a.stage_command, str(build / exe)], cwd=build, env=env,
                                        text=True, capture_output=True, timeout=60)
                (raw / f"{stem}_stage.txt").write_text(staged.stdout + staged.stderr, encoding="utf-8")
                staged.check_returncode()
            build_cmds[stem] = cmd
        cmd = [a.launcher, *a.launcher_arg, a.rank_flag, str(k), str(build / exe)]
        for trial in range(1, (1 if n == 101 else a.repeats) + 1):
            proc = subprocess.run(cmd, cwd=build, env=env, text=True, capture_output=True, timeout=300)
            log = raw / f"{stem}_k{k}_{trial:02d}.txt"
            log.write_text(proc.stdout, encoding="utf-8")
            if proc.stderr:
                log.with_suffix(".stderr").write_text(proc.stderr, encoding="utf-8")
            proc.check_returncode()
            row = parse(proc.stdout, n, k, mode)
            if n == 101:
                ref = math.fsum(4 * math.sqrt(1 - ((i + 0.5) / n)**2) / n for i in range(n))
                assert abs(float(row["pi"]) - ref) < 5e-15
            runs.append(dict(row, trial=trial, command=cmd, log=str(log.relative_to(out))))
            print(mode, n, k, trial, row["pi"], row["max_seconds"], flush=True)
    groups = defaultdict(list)
    for row in runs:
        if row["n"] != 101:
            groups[row["mode"], row["n"], row["k"]].append(row)
    summary = []
    for (mode, n, k), rs in groups.items():
        times = [r["max_seconds"] for r in rs]
        summary.append(dict(mode=mode, n=n, k=k, median=statistics.median(times),
                            min=min(times), max=max(times),
                            median_sum=statistics.median(r["sum_seconds"] for r in rs),
                            worst_error=str(max(Decimal(r["abs_error"]) for r in rs))))
    (out / "measurements.json").write_text(json.dumps({
        "platform": platform.platform(), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "smooth_sha256": hashlib.sha256(smooth_source.read_bytes()).hexdigest() if a.extension else None,
        "builds": build_cmds, "runs": runs, "summary": summary,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
