// ═══════════════════════════════════════════════════════════
//  STD::THREAD PARALLEL HEAP SORT
//  C++ стандарт сангийн thread-үүдээр параллелчлах хувилбар
//
//  Thread удирдлага:
//   - std::thread  → thread үүсгэх
//   - join()       → thread дуусахыг хүлээх (синхрончлол)
//   - hardware_concurrency() → CPU цөмийн тоо авах
//
//  Стратеги:
//   1. Thread тус бүрт тэнцүү хэмжээний хэсэг хуваах
//   2. Хэсэг тус бүрийг thread-ээр HeapSort хийх
//   3. join() ашиглан синхрончилж нийлүүлэх
// ═══════════════════════════════════════════════════════════
#include <iostream>
#include <thread>
#include <vector>
#include <algorithm>
#include <chrono>
#include "sort_utils.h"

// ── Thread-ийн ажлын функц ───────────────────────────────
// arr   : нийт массив (reference)
// left  : энэ thread-ийн эхлэл индекс
// right : энэ thread-ийн төгсгөл индекс
void threadWorker(std::vector<int>& arr, int left, int right) {
    // Хэсгийг тусдаа буфер рүү хуулах (thread-safe байхын тулд)
    std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);

    // Хэсгийг HeapSort-оор эрэмдэх
    heapSort(sub);

    // Эрэмдсэн хэсгийг буцааж үндсэн массивт хуулах
    std::copy(sub.begin(), sub.end(), arr.begin() + left);
}

int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};

    // Физик CPU цөмийн тоог авах
    int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4; // Тодорхойгүй бол 4 ашигла

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     STD::THREAD HEAP SORT            ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "Thread тоо: " << numThreads << "\n\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);

        // Thread-үүдийг хадгалах контейнер
        std::vector<std::thread> threads;
        threads.reserve(numThreads);

        int chunkSize = (n + numThreads - 1) / numThreads;

        auto start = std::chrono::high_resolution_clock::now();

        // ── 1-р үе: Thread-үүд үүсгэж параллел ажиллуулах ─
        for (int t = 0; t < numThreads; t++) {
            int left  = t * chunkSize;
            int right = std::min(left + chunkSize - 1, n - 1);

            if (left >= n) break; // Хэтэрсэн thread үүсгэхгүй

            // Thread үүсгэх: threadWorker функцийг ажиллуулна
            // std::ref → массивыг reference-ээр дамжуулах
            threads.emplace_back(threadWorker, std::ref(arr), left, right);
        }

        // ── Синхрончлол: Бүх thread дуусахыг хүлээх ────────
        // join() дуусах хүртэл үндсэн thread зогсоно
        for (auto& th : threads) th.join();

        // ── 2-р үе: Эрэмдсэн хэсгүүдийг нийлүүлэх ─────────
        int width = chunkSize;
        while (width < n) {
            std::vector<std::thread> mergeThreads;

            for (int left = 0; left < n; left += 2 * width) {
                int mid   = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);

                if (mid < right) {
                    // Нийлүүлэлтийг мөн thread-ээр хийх
                    mergeThreads.emplace_back(
                        mergeSorted, std::ref(arr), left, mid, right);
                }
            }

            // Нийлүүлэлтийн thread-үүд дуусахыг хүлээх
            for (auto& th : mergeThreads) th.join();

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