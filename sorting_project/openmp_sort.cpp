// OpenMP хувилбар: parallel for directive ашиглан хэсгүүдийг CPU thread-үүд дээр ажиллуулна.
#include <algorithm>
#include <iostream>
#include <omp.h>
#include <vector>

#include "sort_utils.h"

// Гурван хэмжээний оролт дээр OpenMP HeapSort ажиллуулж хугацаа болон зөв эсэхийг хэвлэнэ.
int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};
    int numThreads = omp_get_max_threads();

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     OPENMP HEAP SORT                 ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "Thread тоо: " << numThreads << "\n\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);
        int chunkSize = (n + numThreads - 1) / numThreads;
        double start = omp_get_wtime();

        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (int t = 0; t < numThreads; t++) {
            int left = t * chunkSize;
            int right = std::min(left + chunkSize - 1, n - 1);

            if (left >= n) {
                continue;
            }

            std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
            heapSort(sub);
            std::copy(sub.begin(), sub.end(), arr.begin() + left);
        }

        int width = chunkSize;
        while (width < n) {
            #pragma omp parallel for schedule(static) num_threads(numThreads)
            for (int left = 0; left < n; left += 2 * width) {
                int mid = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right) {
                    mergeSorted(arr, left, mid, right);
                }
            }
            width *= 2;
        }

        double end = omp_get_wtime();
        double ms = (end - start) * 1000.0;

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";
    }

    return 0;
}
