#include <cuda_runtime.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#define CSC(call)                                                           \
do {                                                                        \
    cudaError_t res = call;                                                 \
    if (res != cudaSuccess) {                                               \
        std::fprintf(stderr, "ERROR: %s:%d: %s\n",                          \
                     __FILE__, __LINE__, cudaGetErrorString(res));          \
        std::exit(0);                                                       \
    }                                                                       \
} while (0)

namespace {
constexpr unsigned keys = 256;
constexpr unsigned max_size = 537000000;
constexpr unsigned replicas = 8;
constexpr int blocks = 256;
constexpr int threads = 256;

struct DeviceFree {
    void operator()(void* ptr) const { cudaFree(ptr); }
};

template <typename T>
std::unique_ptr<T, DeviceFree> device_buffer(size_t count) {
    T* ptr = nullptr;
    CSC(cudaMalloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, DeviceFree>(ptr);
}

auto host_buffer(size_t size) {
    auto* ptr = static_cast<unsigned char*>(std::malloc(size));
    if (!ptr) throw std::runtime_error("host allocation failed");
    return std::unique_ptr<unsigned char, decltype(&std::free)>(ptr, &std::free);
}

__global__ void histogram(const unsigned char* data, unsigned n, unsigned* counts) {
    __shared__ unsigned local[replicas * (keys + 1)];
    for (unsigned i = threadIdx.x; i < replicas * (keys + 1); i += blockDim.x)
        local[i] = 0;
    __syncthreads();

    unsigned base = (threadIdx.x % replicas) * (keys + 1);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[base + data[i]], 1u);
    __syncthreads();

    for (unsigned key = threadIdx.x; key < keys; key += blockDim.x) {
        unsigned count = 0;
        for (unsigned r = 0; r < replicas; ++r) count += local[r * (keys + 1) + key];
        if (count) atomicAdd(&counts[key], count);
    }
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
    histogram<<<blocks, threads>>>(data, n, workspace);
    CSC(cudaGetLastError());
    scan_counts<<<1, keys / 2>>>(workspace, offsets);
    CSC(cudaGetLastError());
    emit_sorted<<<blocks, threads>>>(data, n, offsets);
    CSC(cudaGetLastError());
    CSC(cudaMemcpy(host, data, n, cudaMemcpyDeviceToHost));
}
}

int main() {
    try {
        std::signal(SIGPIPE, SIG_IGN);
        unsigned char header[4];
        if (std::fread(header, 1, sizeof(header), stdin) != sizeof(header))
            throw std::runtime_error("missing 4-byte length");
        unsigned n = unsigned(header[0]) | (unsigned(header[1]) << 8) |
                     (unsigned(header[2]) << 16) | (unsigned(header[3]) << 24);
        if (n > max_size) throw std::runtime_error("length out of range");
        if (n == 0) return 0;

        auto host = host_buffer(n);
        if (std::fread(host.get(), 1, n, stdin) != n)
            throw std::runtime_error("truncated byte array");
        auto data = device_buffer<unsigned char>(n);
        auto workspace = device_buffer<unsigned>(2 * keys + 1);

        sort_gpu(host.get(), n, data.get(), workspace.get());
        if (std::fwrite(host.get(), 1, n, stdout) != n || std::fflush(stdout) != 0)
            throw std::runtime_error("could not write sorted bytes");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
    }
    return 0;
}
