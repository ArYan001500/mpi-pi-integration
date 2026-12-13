#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef PI_N
#define PI_N 2048LL
#endif
_Static_assert(PI_N >= 2 && PI_N % 2 == 0 && PI_N <= 4503599627370496LL,
               "PI_N must be even and midpoint indices must fit binary64");

static double midpoint(long long n, int rank, int size)
{
    const double h = 1.0 / (double)n;
    double sum = 0.0, correction = 0.0;
    for (long long i = rank + 1LL; i <= n; i += size) {
        const double u = h * ((double)i - 0.5);
        const double term = 8.0 * u * u * sqrt(2.0 - u * u);
        const double adjusted = term - correction;
        const double updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
    return h * sum;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double *times = rank == 0 ? malloc((size_t)size * sizeof(*times)) : NULL;
    char *hosts = rank == 0 ? calloc((size_t)size, MPI_MAX_PROCESSOR_NAME) : NULL;
    if (rank == 0 && (!times || !hosts)) MPI_Abort(MPI_COMM_WORLD, 1);
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int length;
    MPI_Get_processor_name(host, &length);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts,
               MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const double partial[2] = {midpoint(PI_N / 2, rank, size),
                               midpoint(PI_N, rank, size)};
    double totals[2] = {0.0, 0.0};
    MPI_Reduce(partial, totals, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double pi = 0.0;
    if (rank == 0) pi = totals[1] + (totals[1] - totals[0]) / 3.0;
    const double elapsed = MPI_Wtime() - start;

    double max_time = 0.0, sum_time = 0.0;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed, &sum_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Gather(&elapsed, 1, MPI_DOUBLE, times, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double reference = 3.14159265358979323846264338327950288;
        printf("RESULT mode=smooth n=%lld k=%d pi=%.17g error64=%.17g max=%.17g sum=%.17g tick=%.17g\n",
               (long long)PI_N, size, pi, fabs(pi - reference),
               max_time, sum_time, MPI_Wtick());
        printf("GRIDS coarse=%.17g fine=%.17g evals=%lld\n",
               totals[0], totals[1], (long long)(PI_N + PI_N / 2));
        for (int r = 0; r < size; ++r)
            printf("RANK rank=%d intervals=%lld seconds=%.17g host=%s\n",
                   r, PI_N / size + (r < PI_N % size), times[r],
                   hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME);
        free(times);
        free(hosts);
    }
    MPI_Finalize();
    return 0;
}
