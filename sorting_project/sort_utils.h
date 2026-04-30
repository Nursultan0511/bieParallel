#pragma once

#include <algorithm>
#include <cstdlib>
#include <vector>

// Heap дотор i индексээс эхэлсэн дэд модыг max-heap шинжтэй болгоно.
inline void heapify(std::vector<int>& arr, int n, int i) {
    while (true) {
        int largest = i;
        int left = 2 * i + 1;
        int right = 2 * i + 2;

        if (left < n && arr[left] > arr[largest]) {
            largest = left;
        }
        if (right < n && arr[right] > arr[largest]) {
            largest = right;
        }
        if (largest == i) {
            break;
        }

        std::swap(arr[i], arr[largest]);
        i = largest;
    }
}

// HeapSort алгоритмаар vector-ийг өсөх дарааллаар эрэмбэлнэ.
inline void heapSort(std::vector<int>& arr) {
    int n = static_cast<int>(arr.size());
    if (n <= 1) {
        return;
    }

    for (int i = n / 2 - 1; i >= 0; i--) {
        heapify(arr, n, i);
    }

    for (int i = n - 1; i > 0; i--) {
        std::swap(arr[0], arr[i]);
        heapify(arr, i, 0);
    }
}

// Хоёр дараалсан эрэмбэлэгдсэн хэсгийг нэг эрэмбэлэгдсэн хэсэг болгон нийлүүлнэ.
inline void mergeSorted(std::vector<int>& arr, int left, int mid, int right) {
    if (left >= right || mid >= right) {
        return;
    }

    std::vector<int> temp(right - left + 1);
    int i = left;
    int j = mid + 1;
    int k = 0;

    while (i <= mid && j <= right) {
        temp[k++] = (arr[i] <= arr[j]) ? arr[i++] : arr[j++];
    }
    while (i <= mid) {
        temp[k++] = arr[i++];
    }
    while (j <= right) {
        temp[k++] = arr[j++];
    }

    for (int x = 0; x < k; x++) {
        arr[left + x] = temp[x];
    }
}

// Бүх хувилбар ижил оролт дээр ажиллахын тулд тогтмол seed-тэй random өгөгдөл үүсгэнэ.
inline std::vector<int> generateRandom(int n, unsigned seed = 42) {
    std::vector<int> arr(n);
    srand(seed);
    for (int i = 0; i < n; i++) {
        arr[i] = rand() % 1000000;
    }
    return arr;
}

// Эрэмбэлэлтийн үр дүн өсөх дараалалтай эсэхийг шалгана.
inline bool isSorted(const std::vector<int>& arr) {
    for (size_t i = 1; i < arr.size(); i++) {
        if (arr[i] < arr[i - 1]) {
            return false;
        }
    }
    return true;
}
