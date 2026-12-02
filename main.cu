#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>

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
    const dim3 grid(16, 16), block(32, 8);
    constexpr int blocks = 256, threads = 256;

    int n;
    if (!(std::cin >> n) || n < 1 || n > 10000) {
        std::fprintf(stderr, "ERROR: matrix size must be in [1, 10000]\n");
        return 0;
    }
    const size_t bytes = size_t(n) * (n + 1) * sizeof(double);
    auto* a = static_cast<double*>(std::malloc(bytes));
    if (!a) {
        std::fprintf(stderr, "ERROR: host allocation failed\n");
        return 0;
    }
    auto read = [](double& value) {
        if (!(std::cin >> value) || !std::isfinite(value)) {
            std::fprintf(stderr, "ERROR: invalid matrix or right-hand side\n");
            std::exit(0);
        }
    };
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) read(a[j * n + i]);
    }
    double* x = a + n * n;
    for (int i = 0; i < n; ++i) read(x[i]);

    double* d;
    CSC(cudaMalloc(&d, bytes));
    CSC(cudaMemcpy(d, a, bytes, cudaMemcpyHostToDevice));

    for (int k = 0; k + 1 < n; ++k) {
        const auto col = thrust::device_pointer_cast(d + k * n);
        int pivot;
        try {
            pivot = int(thrust::max_element(col + k, col + n, AbsLess{}) - col);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 0;
        }
        double value;
        CSC(cudaMemcpy(&value, d + k * n + pivot, sizeof(value), cudaMemcpyDeviceToHost));
        if (value == 0.0 || !std::isfinite(value)) {
            std::fprintf(stderr, "ERROR: zero or non-finite pivot\n");
            return 0;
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
    CSC(cudaMemcpy(a, d, bytes, cudaMemcpyDeviceToHost));
    CSC(cudaFree(d));

    for (int j = n - 1; j >= 0; --j) {
        const double* col = a + j * n;
        const double pivot = col[j];
        if (pivot == 0.0 || !std::isfinite(pivot)) {
            std::fprintf(stderr, "ERROR: zero or non-finite pivot\n");
            return 0;
        }
        x[j] /= pivot;
        if (!std::isfinite(x[j])) {
            std::fprintf(stderr, "ERROR: non-finite solution\n");
            return 0;
        }
        for (int i = 0; i < j; ++i) x[i] -= col[i] * x[j];
    }
    std::cout << std::scientific << std::setprecision(10);
    for (int i = 0; i < n; ++i) std::cout << (i ? " " : "") << x[i];
    std::cout << '\n';
    std::free(a);
}
