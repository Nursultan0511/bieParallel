#include <iostream>
#include <omp.h>
#include <algorithm>
#include "sort_utils.h"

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

int main() {
    srand(42);
    std::vector<int> sizes = {10000, 100000, 1000000};
    int numThreads = omp_get_max_threads();
    std::cout << "OpenMP thread тоо: " << numThreads << "\n";

    for (int n : sizes) {
        auto arr = generateRandom(n);
        int chunkSize = n / numThreads;

        double start = omp_get_wtime();

        // 1. Хэсэг тус бүрийг параллелаар эрэмдэнэ
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < numThreads; t++) {
            int left  = t * chunkSize;
            int right = (t == numThreads - 1) ? n - 1 : left + chunkSize - 1;
            std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
            heapSort(sub);
            std::copy(sub.begin(), sub.end(), arr.begin() + left);
        }

        // 2. Нийлүүлэх үе шат
        int width = chunkSize;
        while (width < n) {
            #pragma omp parallel for schedule(static)
            for (int left = 0; left < n; left += 2 * width) {
                int mid   = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right) mergeTwo(arr, left, mid, right);
            }
            width *= 2;
        }

        double end = omp_get_wtime();
        std::cout << "OpenMP HeapSort [n=" << n << "]: "
                  << (end - start) * 1000 << " ms\n";
    }
    return 0;
}