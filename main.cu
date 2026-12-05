#include <cmath>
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


__device__ float brightness(cudaTextureObject_t tex, int x, int y) {
    uchar4 p = tex2D<uchar4>(tex, x + 0.5f, y + 0.5f);
    return 0.299f * p.x + 0.587f * p.y + 0.114f * p.z;
}

__global__ void sobel(cudaTextureObject_t tex, uchar4* dst, int w, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int offx = blockDim.x * gridDim.x;
    int offy = blockDim.y * gridDim.y;
    for (int y = idy; y < h; y += offy) {
        for (int x = idx; x < w; x += offx) {
            float p00 = brightness(tex, x - 1, y - 1);
            float p01 = brightness(tex, x, y - 1);
            float p02 = brightness(tex, x + 1, y - 1);
            float p10 = brightness(tex, x - 1, y);
            float p12 = brightness(tex, x + 1, y);
            float p20 = brightness(tex, x - 1, y + 1);
            float p21 = brightness(tex, x, y + 1);
            float p22 = brightness(tex, x + 1, y + 1);
            float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
            float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);
            unsigned char value = (unsigned char)fminf(255.0f, sqrtf(gx * gx + gy * gy));
            dst[y * w + x] = make_uchar4(value, value, value, 0);
        }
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
    if (w <= 0 || h <= 0 || w >= 65536 || h >= 65536 || (size_t)w * h > 100000000) {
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

void make_object_uchar4(uchar4* host, size_t w, size_t h,
                        cudaArray_t& arr, cudaTextureObject_t& tex) {
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
    CSC(cudaMallocArray(&arr, &desc, w, h));
    CSC(cudaMemcpy2DToArray(arr, 0, 0, host, sizeof(uchar4) * w,
                            sizeof(uchar4) * w, h, cudaMemcpyHostToDevice));

    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;

    cudaTextureDesc td = {};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.normalizedCoords = false;

    CSC(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
}

int main() {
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
    cudaArray_t arr = nullptr;
    cudaTextureObject_t tex;
    make_object_uchar4(img, w, h, arr, tex);
    uchar4* out = nullptr;
    CSC(cudaMalloc(&out, sizeof(uchar4) * w * h));
    sobel<<<dim3(32, 32), dim3(16, 16)>>>(tex, out, w, h);
    CSC(cudaGetLastError());
    CSC(cudaMemcpy(img, out, sizeof(uchar4) * w * h, cudaMemcpyDeviceToHost));
    write_image(path_out, w, h, img);
    CSC(cudaDestroyTextureObject(tex));
    CSC(cudaFreeArray(arr));
    CSC(cudaFree(out));
    std::free(img);
    return 0;
}
