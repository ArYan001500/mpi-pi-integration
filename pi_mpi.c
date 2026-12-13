#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef PI_N
#define PI_N 1000000000LL
#endif
#ifndef COMPENSATED
#define COMPENSATED 0
#endif
_Static_assert(PI_N > 0 && PI_N <= 4503599627370496LL,
               "PI_N must be positive and midpoint indices must fit binary64");

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const long long n = PI_N;
    double *times = rank == 0 ? malloc((size_t)size * sizeof(*times)) : NULL;
    char *hosts = rank == 0 ? calloc((size_t)size, MPI_MAX_PROCESSOR_NAME) : NULL;
    if (rank == 0 && (!times || !hosts)) MPI_Abort(MPI_COMM_WORLD, 1);
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int host_length;
    MPI_Get_processor_name(host, &host_length);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts,
               MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    const double h = 1.0 / (double)n;
    double sum = 0.0;
#if COMPENSATED
    const long long count = n / size + (rank < n % size);
    const long long block_size = 256;
    double correction = 0.0;
    for (long long offset = 0; offset < count; offset += block_size) {
        long long end = offset + block_size;
        if (end > count) end = count;
        double block = 0.0;
        for (long long j = offset; j < end; ++j) {
            const long long i = rank + 1LL + j * size;
            const double x = h * ((double)i - 0.5);
            const double one_minus_x = h * ((double)(n - i) + 0.5);
            block += 4.0 * sqrt(one_minus_x * (1.0 + x));
        }
        const double adjusted = block - correction;
        const double updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
    }
#else
    for (long long i = rank + 1LL; i <= n; i += size) {
        const double x = h * ((double)i - 0.5);
        sum += 4.0 * sqrt(1.0 - x * x);
    }
#endif
    const double local_pi = h * sum;
    double pi = 0.0;
    MPI_Reduce(&local_pi, &pi, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - t1;

    double max_time = 0.0, sum_time = 0.0;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed, &sum_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Gather(&elapsed, 1, MPI_DOUBLE, times, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double pi_ref = 3.14159265358979323846264338327950288;
        printf("RESULT mode=%s n=%lld k=%d pi=%.17g error64=%.17g max=%.17g sum=%.17g tick=%.17g\n",
               COMPENSATED ? "compensated" : "baseline", n, size, pi,
               fabs(pi - pi_ref), max_time, sum_time, MPI_Wtick());
        for (int r = 0; r < size; ++r)
            printf("RANK rank=%d intervals=%lld seconds=%.17g host=%s\n",
                   r, n / size + (r < n % size), times[r],
                   hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME);
        free(times);
        free(hosts);
    }
    MPI_Finalize();
    return 0;
}
