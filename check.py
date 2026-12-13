"""Test cyclic assignment, both reductions and the two-grid estimate."""
import math
import subprocess

from benchmark import parse


def run(executable, mode, n):
    output = subprocess.check_output(
        ["mpiexec", "--oversubscribe", "-n", "3", "./build/" + executable],
        text=True, timeout=60,
    )
    result = parse(output, n, 3, mode)
    value = float(result["pi"])
    print(f"{mode}: n={n}, pi={value:.17g}")
    return value


if __name__ == "__main__":
    reference = math.fsum(
        4 * math.sqrt(1 - ((i + 0.5) / 101) ** 2) / 101 for i in range(101)
    )
    for binary, mode in [("small", "baseline"), ("small-compensated", "compensated")]:
        assert abs(run(binary, mode, 101) - reference) < 5e-15
    assert abs(run("richardson", "smooth", 8192) - math.pi) < 5e-15
