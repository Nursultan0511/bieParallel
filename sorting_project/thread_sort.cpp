// std::thread хувилбар: массивыг CPU thread-үүдэд хувааж sort хийгээд дараа нь merge хийнэ.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

#include "sort_utils.h"

// Нэг thread-д оноогдсон [left, right] хэсгийг тусдаа buffer дээр HeapSort хийнэ.
void threadWorker(std::vector<int>& arr, int left, int right) {
    std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
    heapSort(sub);
    std::copy(sub.begin(), sub.end(), arr.begin() + left);
}

// Гурван хэмжээний оролт дээр std::thread HeapSort ажиллуулж хугацаа болон зөв эсэхийг хэвлэнэ.
int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};

    int numThreads = static_cast<int>(std::thread::hardware_concurrency());
    if (numThreads == 0) {
        numThreads = 4;
    }

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     STD::THREAD HEAP SORT            ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "Thread тоо: " << numThreads << "\n\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);
        std::vector<std::thread> threads;
        threads.reserve(numThreads);

        int chunkSize = (n + numThreads - 1) / numThreads;
        auto start = std::chrono::high_resolution_clock::now();

        for (int t = 0; t < numThreads; t++) {
            int left = t * chunkSize;
            int right = std::min(left + chunkSize - 1, n - 1);

            if (left >= n) {
                break;
            }

            threads.emplace_back(threadWorker, std::ref(arr), left, right);
        }

        for (auto& th : threads) {
            th.join();
        }

        int width = chunkSize;
        while (width < n) {
            std::vector<std::thread> mergeThreads;

            for (int left = 0; left < n; left += 2 * width) {
                int mid = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);

                if (mid < right) {
                    mergeThreads.emplace_back(mergeSorted, std::ref(arr), left, mid, right);
                }
            }

            for (auto& th : mergeThreads) {
                th.join();
            }

            width *= 2;
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";
    }

    return 0;
}
