#pragma once
#include <vector>
#include <cstdlib>

// ═══════════════════════════════════════════════════════════
//  НИЙТЛЭГ ХЭРЭГСЛҮҮД
//  Бүх хувилбарт ашиглагдах үндсэн функцүүд
// ═══════════════════════════════════════════════════════════

// ── Max-Heap шинжийг хангах (дахин зохицуулах) ──────────
// arr  : эрэмдэх массив
// n    : авч үзэх дэд массивын хэмжээ
// i    : эхлэх зангилааны индекс
inline void heapify(std::vector<int>& arr, int n, int i) {
    int largest = i;          // Эцэг зангилааг хамгийн том гэж үзнэ
    int left    = 2 * i + 1;  // Зүүн хүүхэд
    int right   = 2 * i + 2;  // Баруун хүүхэд

    // Зүүн хүүхэд хамгийн том уу?
    if (left < n && arr[left] > arr[largest])
        largest = left;

    // Баруун хүүхэд хамгийн том уу?
    if (right < n && arr[right] > arr[largest])
        largest = right;

    // Эцэг нь хамгийн том биш бол солиод рекурс хий
    if (largest != i) {
        std::swap(arr[i], arr[largest]);
        heapify(arr, n, largest);
    }
}

inline void heapSort(std::vector<int>& arr) {
    int n = arr.size();

    // 1-р үе: Max-heap байгуулах (доороос дээш)
    for (int i = n / 2 - 1; i >= 0; i--)
        heapify(arr, n, i);

    // 2-р үе: Heap-ээс элементийг нэг нэгээр авч хадгалах
    for (int i = n - 1; i > 0; i--) {
        std::swap(arr[0], arr[i]); // Хамгийн том элементийг эцэст нь тавих
        heapify(arr, i, 0);        // Үлдсэн хэсгийг дахин heap болгох
    }
}

// ── Эрэмдсэн хэсгүүдийг нийлүүлэх ──────────────────────
inline void mergeSorted(std::vector<int>& arr, int left, int mid, int right) {
    std::vector<int> temp(right - left + 1);
    int i = left, j = mid + 1, k = 0;

    while (i <= mid && j <= right)
        temp[k++] = (arr[i] <= arr[j]) ? arr[i++] : arr[j++];
    while (i <= mid)   temp[k++] = arr[i++];
    while (j <= right) temp[k++] = arr[j++];

    for (int x = 0; x < k; x++)
        arr[left + x] = temp[x];
}

// ── Тест өгөгдөл үүсгэх ─────────────────────────────────
inline std::vector<int> generateRandom(int n, unsigned seed = 42) {
    srand(seed);
    std::vector<int> arr(n);
    for (int i = 0; i < n; i++) arr[i] = rand() % 1000000;
    return arr;
}

// ── Эрэмдэлт зөв эсэхийг шалгах ────────────────────────
inline bool isSorted(const std::vector<int>& arr) {
    for (size_t i = 1; i < arr.size(); i++)
        if (arr[i] < arr[i - 1]) return false;
    return true;
}