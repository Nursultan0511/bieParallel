// CUDA-гүй compiler шалгалтад зориулсан жижиг C++ entry point.
// Бүрэн 4 хувилбарын benchmark нь CUDA kernel агуулдаг тул benchmark_all.cu файлд байна.
#include "sort_utils.h"

// Нийтлэг helper-үүд standalone C++ compiler дээр зөв ажиллаж байгаа эсэхийг шалгана.
int main() {
    auto arr = generateRandom(10000);
    heapSort(arr);
    return isSorted(arr) ? 0 : 1;
}
