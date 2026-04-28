// ═══════════════════════════════════════════════════════════
//  SEQUENTIAL HEAP SORT
//  Дараалсан (цэвэр нэг урсгалт) хувилбар
//  Гүйцэтгэл: O(n log n) - бүх тохиолдолд
// ═══════════════════════════════════════════════════════════
#include <iostream>
#include <chrono>
#include "sort_utils.h"

int main() {
    std::vector<int> sizes = {10000, 100000, 1000000};

    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     SEQUENTIAL HEAP SORT             ║\n";
    std::cout << "╚══════════════════════════════════════╝\n\n";

    for (int n : sizes) {
        // Тест өгөгдөл үүсгэх (seed=42 → бүх хувилбарт адил өгөгдөл)
        auto arr = generateRandom(n);

        // Цаг хэмжилт эхлэх
        auto start = std::chrono::high_resolution_clock::now();

        heapSort(arr); // Эрэмдэх

        // Цаг хэмжилт дуусах
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        // Зөв эрэмдэгдсэн эсэхийг шалгах
        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";
    }
    return 0;
}