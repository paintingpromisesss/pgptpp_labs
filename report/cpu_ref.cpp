#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

void sort_cpu(const unsigned char* input, unsigned char* output, unsigned n) {
    unsigned counts[256]{};
    for (unsigned i = 0; i < n; ++i) ++counts[input[i]];
    for (unsigned key = 0; key < 256; ++key) {
        std::memset(output, key, counts[key]);
        output += counts[key];
    }
}

int main() {
    unsigned char header[4];
    if (std::fread(header, 1, sizeof(header), stdin) != sizeof(header)) return 1;
    unsigned n = unsigned(header[0]) | (unsigned(header[1]) << 8) |
                 (unsigned(header[2]) << 16) | (unsigned(header[3]) << 24);
    if (n > 537000000) return 1;
    if (n == 0) return 0;
    std::vector<unsigned char> input(n), output(n);
    if (std::fread(input.data(), 1, n, stdin) != n) return 1;

    sort_cpu(input.data(), output.data(), n);
    for (int r = 0; r < 7; ++r) {
        auto start = std::chrono::steady_clock::now();
        sort_cpu(input.data(), output.data(), n);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "%.6f\n", ms);
    }
    return std::fwrite(output.data(), 1, n, stdout) == n && std::fflush(stdout) == 0 ? 0 : 1;
}
