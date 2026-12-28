// Host backend: one OpenMP loop over the trajectories.
#include "core.h"

extern "C" void qa_run_f32(const qa::Problem<float>* pr, int batch, int threads) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < batch; ++i) qa::run_one(*pr, i);
}

extern "C" void qa_run_f64(const qa::Problem<double>* pr, int batch, int threads) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < batch; ++i) qa::run_one(*pr, i);
}
