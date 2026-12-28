// CUDA backend: one thread for each trajectory. The problem pointers are host pointers; this file
// copies the inputs to the device, runs the kernel in slices and copies the results back.
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "core.h"

namespace {

template <class T>
__global__ void run_kernel(qa::Problem<T> pr, int first, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) qa::run_one(pr, first + i);
}

struct Device {
    std::vector<void*> blocks;
    cudaError_t status = cudaSuccess;

    template <class U>
    U* copy(const U* host, size_t n) {
        U* p = make<U>(n);
        if (p && n) check(cudaMemcpy(p, host, n * sizeof(U), cudaMemcpyHostToDevice));
        return p;
    }
    template <class U>
    U* make(size_t n) {
        if (status != cudaSuccess || n == 0) return nullptr;
        void* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(U)));
        if (p) blocks.push_back(p);
        return static_cast<U*>(p);
    }
    template <class U>
    void back(U* host, const U* dev, size_t n) {
        if (status == cudaSuccess && n)
            check(cudaMemcpy(host, dev, n * sizeof(U), cudaMemcpyDeviceToHost));
    }
    void check(cudaError_t e) {
        if (status == cudaSuccess) status = e;
    }
    ~Device() {
        for (void* p : blocks) cudaFree(p);
    }
};

template <class T>
int run(const qa::Problem<T>* host, int batch, int n_refs, int n_winds, int slice) {
    const qa::Config& c = host->cfg;
    const size_t stride = host->stride, b = batch;
    const size_t gain_size = c.method == qa::kMethodPd    ? 4
                             : c.method == qa::kMethodLqr ? 48
                                                          : 48 * static_cast<size_t>(c.horizon);
    const size_t mpc = c.method == qa::kMethodMpc;
    Device dev;
    qa::Problem<T> pr = *host;
    pr.refs = dev.copy(host->refs, n_refs * stride * qa::kRef);
    pr.steps = dev.copy(host->steps, n_refs);
    pr.winds = dev.copy(host->winds, n_winds * (stride - 1) * 3);
    pr.ref_index = dev.copy(host->ref_index, b);
    pr.wind_index = dev.copy(host->wind_index, b);
    pr.gains = dev.copy(host->gains, b * gain_size);
    pr.inverses = mpc ? dev.copy(host->inverses, b * c.horizon * 16) : nullptr;
    pr.rho = mpc ? dev.copy(host->rho, b) : nullptr;
    pr.a = dev.copy(host->a, 144);
    pr.b = dev.copy(host->b, 48);
    pr.rms = dev.make<T>(b);
    pr.max_err = dev.make<T>(b);
    pr.fail_step = dev.make<int>(b);
    pr.saturation = dev.make<T>(b);
    pr.states = c.trace ? dev.make<T>(b * stride * qa::kState) : nullptr;
    pr.commands = c.trace ? dev.make<T>(b * (stride - 1) * 4) : nullptr;

    const int block = 128;
    for (int first = 0; first < batch && dev.status == cudaSuccess; first += slice) {
        const int count = batch - first < slice ? batch - first : slice;
        run_kernel<T><<<(count + block - 1) / block, block>>>(pr, first, count);
        dev.check(cudaGetLastError());
        dev.check(cudaDeviceSynchronize());
    }
    dev.back(host->rms, pr.rms, b);
    dev.back(host->max_err, pr.max_err, b);
    dev.back(host->fail_step, pr.fail_step, b);
    dev.back(host->saturation, pr.saturation, b);
    if (c.trace) {
        dev.back(host->states, pr.states, b * stride * qa::kState);
        dev.back(host->commands, pr.commands, b * (stride - 1) * 4);
    }
    if (dev.status != cudaSuccess)
        std::fprintf(stderr, "quadarena CUDA: %s\n", cudaGetErrorString(dev.status));
    return static_cast<int>(dev.status);
}

}  // namespace

extern "C" int qa_run_f32(const qa::Problem<float>* pr, int batch, int refs, int winds, int slice) {
    return run(pr, batch, refs, winds, slice);
}

extern "C" int qa_run_f64(const qa::Problem<double>* pr, int batch, int refs, int winds, int slice) {
    return run(pr, batch, refs, winds, slice);
}

extern "C" const char* qa_device_name() {
    static cudaDeviceProp prop;
    return cudaGetDeviceProperties(&prop, 0) == cudaSuccess ? prop.name : "";
}
