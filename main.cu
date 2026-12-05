#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <cuda_runtime.h>

#define CSC(call)                                                           \
do {                                                                        \
    cudaError_t res = call;                                                 \
    if (res != cudaSuccess) {                                               \
        std::cerr << "ERROR: " << __FILE__ << ':' << __LINE__ << ": "       \
                  << cudaGetErrorString(res) << '\n';                       \
        std::exit(0);                                                       \
    }                                                                       \
} while (0)

struct Center { uint32_t r, g, b, count; };
__constant__ Center centers[32];

__global__ void classify(uchar4* pixels, size_t count, int classes) {
    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    for (size_t i = index; i < count; i += stride) {
        uchar4 pixel = pixels[i];
        uint64_t best = ~uint64_t{0}, best_denominator = 1;
        int label = 0;
        for (int j = 0; j < classes; ++j) {
            Center c = centers[j];
            int64_t dr = (int64_t)pixel.x * c.count - c.r;
            int64_t dg = (int64_t)pixel.y * c.count - c.g;
            int64_t db = (int64_t)pixel.z * c.count - c.b;
            uint64_t distance = dr * dr + dg * dg + db * db;
            uint64_t denominator = (uint64_t)c.count * c.count;
            uint64_t left_hi = __umul64hi(distance, best_denominator);
            uint64_t right_hi = __umul64hi(best, denominator);
            if (left_hi < right_hi ||
                (left_hi == right_hi && distance * best_denominator < best * denominator)) {
                best = distance;
                best_denominator = denominator;
                label = j;
            }
        }
        pixel.w = (unsigned char)label;
        pixels[i] = pixel;
    }
}

void read_image(const std::string& path, int& w, int& h, uchar4*& data) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        std::cerr << "ERROR: cannot open " << path << '\n';
        std::exit(0);
    }
    if (!input.read(reinterpret_cast<char*>(&w), sizeof(w)) ||
        !input.read(reinterpret_cast<char*>(&h), sizeof(h))) {
        std::cerr << "ERROR: broken image file " << path << '\n';
        std::exit(0);
    }
    if (w <= 0 || h <= 0 || (size_t)w * h > 400000000) {
        std::cerr << "ERROR: invalid image dimensions\n";
        std::exit(0);
    }
    const size_t bytes = sizeof(uchar4) * (size_t)w * h;
    data = (uchar4*)std::malloc(bytes);
    if (!data) {
        std::cerr << "ERROR: cannot allocate image\n";
        std::exit(0);
    }
    if (!input.read(reinterpret_cast<char*>(data), bytes)) {
        std::cerr << "ERROR: broken image file " << path << '\n';
        std::exit(0);
    }
}

void write_image(const std::string& path, int w, int h, const uchar4* data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        std::cerr << "ERROR: cannot open " << path << " for writing\n";
        std::exit(0);
    }
    output.write(reinterpret_cast<const char*>(&w), sizeof(w));
    output.write(reinterpret_cast<const char*>(&h), sizeof(h));
    output.write(reinterpret_cast<const char*>(data), (size_t)w * h * sizeof(uchar4));
    output.close();
    if (!output) {
        std::cerr << "ERROR: cannot write " << path << '\n';
        std::exit(0);
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string path_in, path_out;
    if (!std::getline(std::cin, path_in) || !std::getline(std::cin, path_out)) {
        std::cerr << "ERROR: expected input and output paths\n";
        return 0;
    }
    if (!path_in.empty() && path_in.back() == '\r') path_in.pop_back();
    if (!path_out.empty() && path_out.back() == '\r') path_out.pop_back();
    int w, h;
    uchar4* img = nullptr;
    read_image(path_in, w, h, img);
    int classes;
    if (!(std::cin >> classes) || classes < 1 || classes > 32) {
        std::cerr << "ERROR: invalid class count\n";
        return 0;
    }
    Center means[32];
    for (int j = 0; j < classes; ++j) {
        int n;
        if (!(std::cin >> n) || n < 1 || n > (1 << 19)) {
            std::cerr << "ERROR: invalid sample count\n";
            return 0;
        }
        uint64_t r = 0, g = 0, b = 0;
        for (int i = 0; i < n; ++i) {
            int x, y;
            if (!(std::cin >> x >> y) || x < 0 || x >= w || y < 0 || y >= h) {
                std::cerr << "ERROR: invalid sample coordinate\n";
                return 0;
            }
            uchar4 p = img[(size_t)y * w + x];
            r += p.x; g += p.y; b += p.z;
        }
        means[j] = {(uint32_t)r, (uint32_t)g, (uint32_t)b, (uint32_t)n};
    }
    size_t bytes = sizeof(uchar4) * (size_t)w * h;
    uchar4* dev = nullptr;
    CSC(cudaMalloc(&dev, bytes));
    CSC(cudaMemcpy(dev, img, bytes, cudaMemcpyHostToDevice));
    CSC(cudaMemcpyToSymbol(centers, means, sizeof(Center) * classes));
    classify<<<256, 256>>>(dev, (size_t)w * h, classes);
    CSC(cudaGetLastError());
    CSC(cudaMemcpy(img, dev, bytes, cudaMemcpyDeviceToHost));
    write_image(path_out, w, h, img);
    CSC(cudaFree(dev));
    std::free(img);
    return 0;
}
