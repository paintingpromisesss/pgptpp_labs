#include <cuda_runtime.h>

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#define CSC(call)                                                           \
do {                                                                        \
    cudaError_t res = call;                                                 \
    if (res != cudaSuccess) {                                               \
        std::cerr << "ERROR: " << __FILE__ << ':' << __LINE__ << ": "       \
                  << cudaGetErrorString(res) << '\n';                       \
        std::exit(0);                                                       \
    }                                                                       \
} while (0)

namespace {
constexpr unsigned keys = 256;
constexpr unsigned max_size = 537000000;
constexpr unsigned replicas = 8;
constexpr int blocks = 256;
constexpr int threads = 256;

__global__ void histogram(const unsigned char* data, unsigned n, unsigned* counts) {
    __shared__ unsigned local[replicas * (keys + 1)];
    for (unsigned i = threadIdx.x; i < replicas * (keys + 1); i += blockDim.x)
        local[i] = 0;
    __syncthreads();

    unsigned base = (threadIdx.x % replicas) * (keys + 1);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[base + data[i]], 1u);
    __syncthreads();

    unsigned key = threadIdx.x;
    unsigned count = 0;
    for (unsigned r = 0; r < replicas; ++r) count += local[r * (keys + 1) + key];
    if (count) atomicAdd(&counts[key], count);
}

__device__ unsigned padded(unsigned i) { return i + i / 32; }

__global__ void scan_counts(const unsigned* counts, unsigned* offsets) {
    __shared__ unsigned tree[keys + keys / 32];
    unsigned t = threadIdx.x;
    tree[padded(t)] = counts[t];
    tree[padded(t + keys / 2)] = counts[t + keys / 2];
    __syncthreads();

    for (unsigned step = 1; step < keys; step *= 2) {
        if (t < keys / (2 * step)) {
            unsigned right = (t + 1) * 2 * step - 1;
            tree[padded(right)] += tree[padded(right - step)];
        }
        __syncthreads();
    }

    if (t == 0) {
        offsets[keys] = tree[padded(keys - 1)];
        tree[padded(keys - 1)] = 0;
    }
    __syncthreads();
    for (unsigned step = keys / 2; step != 0; step /= 2) {
        if (t < keys / (2 * step)) {
            unsigned right = (t + 1) * 2 * step - 1;
            unsigned left = right - step;
            unsigned saved = tree[padded(left)];
            tree[padded(left)] = tree[padded(right)];
            tree[padded(right)] += saved;
        }
        __syncthreads();
    }
    offsets[t] = tree[padded(t)];
    offsets[t + keys / 2] = tree[padded(t + keys / 2)];
}

__global__ void emit_sorted(unsigned char* data, unsigned n, const unsigned* offsets) {
    unsigned begin = uint64_t(n) * blockIdx.x / gridDim.x;
    unsigned end = uint64_t(n) * (blockIdx.x + 1) / gridDim.x;
    if (begin == end) return;

    unsigned lo = 0, hi = keys;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (offsets[mid + 1] <= begin) lo = mid + 1;
        else hi = mid;
    }
    for (unsigned key = lo; begin < end; ++key) {
        unsigned limit = min(offsets[key + 1], end);
        for (unsigned i = begin + threadIdx.x; i < limit; i += blockDim.x)
            data[i] = static_cast<unsigned char>(key);
        begin = limit;
    }
}

void sort_gpu(unsigned char* host, unsigned n, unsigned char* data, unsigned* workspace) {
    auto* offsets = workspace + keys;
    CSC(cudaMemcpy(data, host, n, cudaMemcpyHostToDevice));
    CSC(cudaMemset(workspace, 0, keys * sizeof(unsigned)));
    histogram<<<blocks, keys>>>(data, n, workspace);
    CSC(cudaGetLastError());
    scan_counts<<<1, keys / 2>>>(workspace, offsets);
    CSC(cudaGetLastError());
    emit_sorted<<<blocks, threads>>>(data, n, offsets);
    CSC(cudaGetLastError());
    CSC(cudaMemcpy(host, data, n, cudaMemcpyDeviceToHost));
}
}

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    unsigned char header[4];
    if (!std::cin.read(reinterpret_cast<char*>(header), sizeof(header))) {
        std::cerr << "ERROR: missing 4-byte length\n";
        return 0;
    }
    unsigned n = unsigned(header[0]) | (unsigned(header[1]) << 8) |
                 (unsigned(header[2]) << 16) | (unsigned(header[3]) << 24);
    if (n > max_size) {
        std::cerr << "ERROR: length out of range\n";
        return 0;
    }
    if (n == 0) return 0;

    auto* host = static_cast<unsigned char*>(std::malloc(n));
    if (!host) {
        std::cerr << "ERROR: host allocation failed\n";
        return 0;
    }
    if (!std::cin.read(reinterpret_cast<char*>(host), n)) {
        std::cerr << "ERROR: truncated byte array\n";
        std::free(host);
        return 0;
    }
    unsigned char* data;
    unsigned* workspace;
    CSC(cudaMalloc(&data, n));
    CSC(cudaMalloc(&workspace, (2 * keys + 1) * sizeof(unsigned)));
    sort_gpu(host, n, data, workspace);
    CSC(cudaFree(workspace));
    CSC(cudaFree(data));

    if (!std::cout.write(reinterpret_cast<const char*>(host), n).flush())
        std::cerr << "ERROR: could not write sorted bytes\n";
    std::free(host);
    return 0;
}
