// ═══════════════════════════════════════════════════════════
//  OPENMP PARALLEL HEAP SORT
//  Compiler директив ашиглан CPU-ийн олон цөм дээр
//  параллелчлах хувилбар
//
//  Стратеги:
//   1. Массивыг thread тоогоор хуваах
//   2. Хэсэг тус бүрийг параллелаар HeapSort хийх
//   3. Эрэмдсэн хэсгүүдийг дараалан нийлүүлэх (merge)
// ═══════════════════════════════════════════════════════════
#include <iostream>
#include <omp.h>
#include <algorithm>
#include "sort_utils.h"

int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};

    // Системийн боломжит thread тоог авах
    int numThreads = omp_get_max_threads();

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     OPENMP HEAP SORT                 ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "Thread тоо: " << numThreads << "\n\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);

        // Хэсэг тус бүрийн хэмжээ
        int chunkSize = (n + numThreads - 1) / numThreads;

        double start = omp_get_wtime(); // OpenMP-ийн өндөр нарийвчлалт цаг

        // ── 1-р үе: Параллел эрэмдэлт ──────────────────
        // Хэсэг тус бүрийг тусдаа thread-ээр HeapSort хийнэ
        // schedule(static) → thread бүрт тэнцүү хэсэг хуваана
        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (int t = 0; t < numThreads; t++) {
            int left  = t * chunkSize;
            int right = std::min(left + chunkSize - 1, n - 1);

            if (left >= n) continue; // Хэтэрсэн thread-ийг алгасах

            // Хэсгийг тусдаа буфер рүү хуулж эрэмдэнэ
            std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
            heapSort(sub);
            // Эрэмдсэн хэсгийг буцааж хуулах
            std::copy(sub.begin(), sub.end(), arr.begin() + left);
        }
        // Энд бүх thread-үүд синхрончлогдсон байна (#pragma дууссаны дараа)

        // ── 2-р үе: Дараалсан нийлүүлэлт (merge) ──────
        // Эрэмдсэн хэсгүүдийг аажмаар нийлүүлнэ
        // Жишээ: [A|B|C|D] → [AB|CD] → [ABCD]
        int width = chunkSize;
        while (width < n) {
            // Зэргэлдээ хэсгүүдийг параллелаар нийлүүлнэ
            #pragma omp parallel for schedule(static)
            for (int left = 0; left < n; left += 2 * width) {
                int mid   = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right)
                    mergeSorted(arr, left, mid, right);
            }
            width *= 2; // Дараагийн давталтад хоёр дахин том хэсэг
        }

        double end = omp_get_wtime();
        double ms  = (end - start) * 1000.0;

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";
    }
    return 0;
}