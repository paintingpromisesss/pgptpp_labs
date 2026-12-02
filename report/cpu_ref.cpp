#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n;
    if (!(std::cin >> n) || n < 1 || n > 10000) return 1;
    std::vector<double> a(size_t(n) * n), b(n);
    for (double& x : a) if (!(std::cin >> x)) return 1;
    for (double& x : b) if (!(std::cin >> x)) return 1;

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(a[i * n + k]) > std::abs(a[pivot * n + k])) pivot = i;
        }
        if (a[pivot * n + k] == 0.0) return 1;
        double* top = a.data() + k * n;
        if (pivot != k) {
            std::swap_ranges(top + k, top + n, a.data() + pivot * n + k);
            std::swap(b[k], b[pivot]);
        }
        for (int i = k + 1; i < n; ++i) {
            double* row = a.data() + i * n;
            const double factor = row[k] / top[k];
            for (int j = k + 1; j < n; ++j) row[j] -= factor * top[j];
            b[i] -= factor * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j) b[i] -= a[i * n + j] * b[j];
        b[i] /= a[i * n + i];
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::cerr << std::fixed << std::setprecision(6) << ms << '\n';
    std::cout << std::scientific << std::setprecision(10);
    for (int i = 0; i < n; ++i) std::cout << (i ? " " : "") << b[i];
    std::cout << '\n';
}
