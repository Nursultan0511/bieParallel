// Sequential HeapSort: нэг CPU thread дээр бүх массивыг шууд эрэмбэлдэг хувилбар.
#include <chrono>
#include <iostream>
#include <vector>

#include "sort_utils.h"

// Гурван хэмжээний оролт дээр sequential HeapSort ажиллуулж хугацаа болон зөв эсэхийг хэвлэнэ.
int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     SEQUENTIAL HEAP SORT             ║\n";
    std::cout << "╚══════════════════════════════════════╝\n\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);
        auto start = std::chrono::high_resolution_clock::now();

        heapSort(arr);

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";
    }

    return 0;
}
