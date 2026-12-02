#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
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

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        const dim3 grid(16, 16), block(32, 8);
        constexpr int blocks = 256, threads = 256;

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
        CSC(cudaMemcpy(d, a.data(), bytes, cudaMemcpyHostToDevice));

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
            eliminate<<<grid, block>>>(d, n, k);
            CSC(cudaGetLastError());
        }
        CSC(cudaMemcpy(a.data(), d, bytes, cudaMemcpyDeviceToHost));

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
        std::cout << std::scientific << std::setprecision(10);
        for (int i = 0; i < n; ++i) std::cout << (i ? " " : "") << x[i];
        std::cout << '\n';
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
    }
}
