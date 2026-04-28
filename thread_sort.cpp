#include <iostream>
#include <thread>
#include <chrono>
#include <algorithm>
#include "sort_utils.h"

// Массивыг хэсгүүдэд хувааж thread-ээр эрэмдэнэ, дараа нь нийлүүлнэ
void mergeTwo(std::vector<int>& arr, int left, int mid, int right) {
    std::vector<int> temp(right - left + 1);
    int i = left, j = mid + 1, k = 0;

    while (i <= mid && j <= right)
        temp[k++] = (arr[i] <= arr[j]) ? arr[i++] : arr[j++];
    while (i <= mid)   temp[k++] = arr[i++];
    while (j <= right) temp[k++] = arr[j++];

    for (int x = 0; x < k; x++)
        arr[left + x] = temp[x];
}

void threadHeapSort(std::vector<int>& arr, int left, int right) {
    // Хэсгийг тусдаа vector-т хуулж HeapSort хийнэ
    std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
    heapSort(sub);
    std::copy(sub.begin(), sub.end(), arr.begin() + left);
}

int main() {
    srand(42);
    std::vector<int> sizes = {10000, 100000, 1000000};
    int numThreads = std::thread::hardware_concurrency();
    std::cout << "CPU thread тоо: " << numThreads << "\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);
        int chunkSize = n / numThreads;
        std::vector<std::thread> threads;

        auto start = std::chrono::high_resolution_clock::now();

        // 1. Хэсэг тус бүрийг thread-ээр эрэмдэнэ
        for (int t = 0; t < numThreads; t++) {
            int left  = t * chunkSize;
            int right = (t == numThreads - 1) ? n - 1 : left + chunkSize - 1;
            threads.emplace_back(threadHeapSort, std::ref(arr), left, right);
        }
        for (auto& th : threads) th.join();

        // 2. Эрэмдсэн хэсгүүдийг нийлүүлнэ
        int width = chunkSize;
        while (width < n) {
            for (int left = 0; left < n; left += 2 * width) {
                int mid   = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right) mergeTwo(arr, left, mid, right);
            }
            width *= 2;
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "std::thread HeapSort [n=" << n << "]: " << ms << " ms\n";
    }
    return 0;
}