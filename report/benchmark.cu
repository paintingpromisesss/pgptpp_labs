#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define CSC(call)                                                           \
do {                                                                        \
    cudaError_t res = call;                                                 \
    if (res != cudaSuccess) {                                               \
        std::fprintf(stderr, "ERROR: %s:%d: %s\n",                          \
                     __FILE__, __LINE__, cudaGetErrorString(res));          \
        std::exit(0);                                                       \
    }                                                                       \
} while (0)

struct AbsLess {
    __host__ __device__ bool operator()(double a, double b) const {
        return fabs(a) < fabs(b);
    }
};

__global__ void swap_rows(double* a, int n, int k, int pivot) {
    for (int j = k + blockIdx.x * blockDim.x + threadIdx.x;
         j <= n; j += gridDim.x * blockDim.x) {
        double* col = a + j * n;
        const double tmp = col[k];
        col[k] = col[pivot];
        col[pivot] = tmp;
    }
}

__global__ void make_factors(double* col, int n, int k) {
    const double pivot = col[k];
    for (int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x) {
        col[i] /= pivot;
    }
}

__global__ void eliminate(double* a, int n, int k) {
    const int first_row = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    const int first_col = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
    for (int j = first_col; j <= n; j += gridDim.y * blockDim.y) {
        double* col = a + j * n;
        const double top = col[k];
        for (int i = first_row; i < n; i += gridDim.x * blockDim.x) {
            col[i] = fma(-a[k * n + i], top, col[i]);
        }
    }
}

struct Event {
    cudaEvent_t id;
    Event() { CSC(cudaEventCreate(&id)); }
    ~Event() { cudaEventDestroy(id); }
};

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        int blocks = 256, threads = 256;
        bool bench = argc > 1;
        if (bench) {
            if (argc != 4 || std::string(argv[1]) != "--bench") {
                throw std::runtime_error("usage: main [--bench blocks threads]");
            }
            size_t end;
            blocks = std::stoi(argv[2], &end);
            if (argv[2][end] || blocks < 1 || blocks > 1024) {
                throw std::runtime_error("blocks must be in [1, 1024]");
            }
            threads = std::stoi(argv[3], &end);
            if (argv[3][end] || threads < 32 || threads > 1024 || threads % 32) {
                throw std::runtime_error("threads must be a multiple of 32 in [32, 1024]");
            }
        }
        int gx = std::min(blocks, 16);
        while (blocks % gx) --gx;
        const dim3 grid(gx, blocks / gx), block(32, threads / 32);

        int n;
        if (!(std::cin >> n) || n < 1 || n > 10000) {
            throw std::runtime_error("matrix size must be in [1, 10000]");
        }
        std::vector<double> a(size_t(n) * (n + 1));
        auto read = [](double& value) {
            if (!(std::cin >> value) || !std::isfinite(value)) {
                throw std::runtime_error("invalid matrix or right-hand side");
            }
        };
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) read(a[j * n + i]);
        }
        for (int i = 0; i < n; ++i) read(a[n * n + i]);

        double* d;
        const size_t bytes = a.size() * sizeof(double);
        CSC(cudaMalloc(&d, bytes));
        std::unique_ptr<double, decltype(&cudaFree)> device(d, cudaFree);
        std::unique_ptr<Event> start, stop;
        if (bench) {
            start.reset(new Event);
            stop.reset(new Event);
        }
#ifdef TIME_ELIMINATE
        std::vector<Event> kernel_start(n - 1), kernel_stop(n - 1);
#endif
        const auto begin = Clock::now();
        CSC(cudaMemcpy(d, a.data(), bytes, cudaMemcpyHostToDevice));
        if (bench) CSC(cudaEventRecord(start->id));

        for (int k = 0; k + 1 < n; ++k) {
            const auto col = thrust::device_pointer_cast(d + k * n);
            const auto it = thrust::max_element(col + k, col + n, AbsLess{});
            const int pivot = int(it - col);
            const double value = *it;
            if (value == 0.0 || !std::isfinite(value)) {
                throw std::runtime_error("zero or non-finite pivot");
            }
            if (pivot != k) {
                swap_rows<<<blocks, threads>>>(d, n, k, pivot);
                CSC(cudaGetLastError());
            }
            make_factors<<<blocks, threads>>>(d + k * n, n, k);
            CSC(cudaGetLastError());
#ifdef TIME_ELIMINATE
            CSC(cudaEventRecord(kernel_start[k].id));
#endif
            eliminate<<<grid, block>>>(d, n, k);
            CSC(cudaGetLastError());
#ifdef TIME_ELIMINATE
            CSC(cudaEventRecord(kernel_stop[k].id));
#endif
        }
        if (bench) CSC(cudaEventRecord(stop->id));
        CSC(cudaMemcpy(a.data(), d, bytes, cudaMemcpyDeviceToHost));
#ifdef TIME_ELIMINATE
        double kernel_ms = 0;
        for (int k = 0; k + 1 < n; ++k) {
            float ms;
            CSC(cudaEventElapsedTime(&ms, kernel_start[k].id, kernel_stop[k].id));
            kernel_ms += ms;
        }
        std::cerr << std::fixed << std::setprecision(6) << "eliminate_ms=" << kernel_ms << '\n';
#endif

        std::vector<double> x(a.begin() + n * n, a.end());
        for (int j = n - 1; j >= 0; --j) {
            const double* col = a.data() + j * n;
            const double pivot = col[j];
            if (pivot == 0.0 || !std::isfinite(pivot)) {
                throw std::runtime_error("zero or non-finite pivot");
            }
            x[j] /= pivot;
            if (!std::isfinite(x[j])) throw std::runtime_error("non-finite solution");
            for (int i = 0; i < j; ++i) x[i] -= col[i] * x[j];
        }
        if (bench) {
            const double total = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            float forward;
            CSC(cudaEventElapsedTime(&forward, start->id, stop->id));
            std::cerr << std::fixed << std::setprecision(6)
                      << "forward_ms=" << forward << " total_ms=" << total << '\n';
        }
        std::cout << std::scientific << std::setprecision(10);
        for (int i = 0; i < n; ++i) std::cout << (i ? " " : "") << x[i];
        std::cout << '\n';
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
    }
}
