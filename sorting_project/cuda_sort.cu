// ═══════════════════════════════════════════════════════════
//  CUDA HEAP SORT
//  GPU-ийн олон цөм ашиглан параллелчлах хувилбар
//
//  CUDA Архитектур:
//   Grid  → Kernel-ийн бүх блокуудын цуглуулга
//   Block → Thread-үүдийн бүлэг (хамтран shared memory ашиглана)
//   Thread → GPU-ийн хамгийн жижиг гүйцэтгэх нэгж
//
//  Санах ойн загвар:
//   Host (CPU) RAM → cudaMemcpy → Device (GPU) VRAM
//   Device (GPU) VRAM → cudaMemcpy → Host (CPU) RAM
//
//  Стратеги:
//   1. Өгөгдлийг CPU→GPU рүү хуулах
//   2. GPU thread бүр өөрийн хэсгийг HeapSort хийх
//   3. Үр дүнг GPU→CPU рүү хуулах
//   4. CPU дээр нийлүүлэх
// ═══════════════════════════════════════════════════════════
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "sort_utils.h"

// ── CUDA алдаа шалгах макро ──────────────────────────────
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Алдаа: " << cudaGetErrorString(err) \
                      << " | Мөр: " << __LINE__ << "\n"; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ════════════════════════════════════════════════════════════
//  DEVICE ФУНКЦҮҮД (GPU дээр ажиллана)
// ════════════════════════════════════════════════════════════

// ── GPU дээрх heapify ────────────────────────────────────
// __device__ → зөвхөн GPU дотроос дуудагдана
// Рекурсийн оронд давталт ашигласан (GPU stack хязгаарлагдмал)
__device__ void d_heapify(int* arr, int n, int i) {
    while (true) {
        int largest = i;
        int left    = 2 * i + 1;
        int right   = 2 * i + 2;

        if (left  < n && arr[left]  > arr[largest]) largest = left;
        if (right < n && arr[right] > arr[largest]) largest = right;

        if (largest == i) break; // Heap шинж хангагдсан

        // Солих
        int tmp       = arr[i];
        arr[i]        = arr[largest];
        arr[largest]  = tmp;
        i             = largest;
    }
}

// ── GPU дээрх HeapSort ───────────────────────────────────
__device__ void d_heapSort(int* arr, int n) {
    // 1-р үе: Max-heap байгуулах
    for (int i = n / 2 - 1; i >= 0; i--)
        d_heapify(arr, n, i);

    // 2-р үе: Хамгийн том элементийг задлан авах
    for (int i = n - 1; i > 0; i--) {
        int tmp  = arr[0];
        arr[0]   = arr[i];
        arr[i]   = tmp;
        d_heapify(arr, i, 0);
    }
}

// ════════════════════════════════════════════════════════════
//  CUDA KERNEL
//  __global__ → CPU-аас дуудагдаж GPU дээр ажиллана
//
//  Grid бүтэц:
//   gridDim.x  → блокийн тоо
//   blockDim.x → блок доторх thread тоо
//   blockIdx.x → энэ блокийн дугаар
//   threadIdx.x → блок дотор энэ thread-ийн дугаар
// ════════════════════════════════════════════════════════════
__global__ void heapSortKernel(int* d_arr, int n, int chunkSize) {
    // Энэ thread-ийн глобал дугаарыг тооцох
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Энэ thread-т харгалзах хэсгийн эхлэл ба төгсгөл
    int left  = tid * chunkSize;
    int right = min(left + chunkSize - 1, n - 1);

    // Хязгаараас гарсан thread-ийг зогсоох
    if (left >= n) return;

    int size = right - left + 1;

    // Хэсгийн эхлэл хаягаас HeapSort хийх
    d_heapSort(d_arr + left, size);
}

// ════════════════════════════════════════════════════════════
//  MAIN
// ════════════════════════════════════════════════════════════
int main() {
    // GPU байгаа эсэхийг шалгах
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "CUDA GPU олдсонгүй!\n";
        return 1;
    }

    // GPU-ийн мэдээлэл харуулах
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     CUDA HEAP SORT                   ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "GPU: "         << prop.name              << "\n";
    std::cout << "SM тоо: "      << prop.multiProcessorCount << "\n";
    std::cout << "Max thread/block: " << prop.maxThreadsPerBlock << "\n\n";

    std::vector<int> sizes = {10000, 100000, 1000000};

    // ── CUDA Grid/Block тохируулга ───────────────────────
    // Block доторх thread тоо (32-ийн үржвэр байх нь оновчтой)
    const int THREADS_PER_BLOCK = 256;

    for (int n : sizes) {
        auto arr = generateRandom(n);

        // ── Санах ой хуваарилах (GPU) ─────────────────────
        int* d_arr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_arr, n * sizeof(int)));

        // ── Өгөгдөл CPU → GPU рүү хуулах ─────────────────
        CUDA_CHECK(cudaMemcpy(d_arr, arr.data(),
                              n * sizeof(int),
                              cudaMemcpyHostToDevice));

        auto start = std::chrono::high_resolution_clock::now();

        // ── Kernel ажиллуулах тохируулга ──────────────────
        // Thread тус бүр нэг хэсгийг эрэмдэнэ
        int chunkSize   = THREADS_PER_BLOCK;    // Нэг thread-т 256 элемент
        int numChunks   = (n + chunkSize - 1) / chunkSize;
        int numBlocks   = (numChunks + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

        // ┌─────────────────────────────────────────────┐
        // │  Kernel дуудлага: <<<Grid, Block>>>         │
        // │  numBlocks      → Grid-ийн блок тоо         │
        // │  THREADS_PER_BLOCK → Блок доторх thread тоо │
        // └─────────────────────────────────────────────┘
        heapSortKernel<<<numBlocks, THREADS_PER_BLOCK>>>(d_arr, n, chunkSize);

        // Бүх GPU thread дуусахыг хүлээх
        CUDA_CHECK(cudaDeviceSynchronize());

        // ── Үр дүн GPU → CPU рүү хуулах ──────────────────
        CUDA_CHECK(cudaMemcpy(arr.data(), d_arr,
                              n * sizeof(int),
                              cudaMemcpyDeviceToHost));

        // ── CPU дээр нийлүүлэх (merge) ───────────────────
        int width = chunkSize;
        while (width < n) {
            for (int left = 0; left < n; left += 2 * width) {
                int mid   = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right)
                    mergeSorted(arr, left, mid, right);
            }
            width *= 2;
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";

        // ── GPU санах ойг чөлөөлөх ───────────────────────
        CUDA_CHECK(cudaFree(d_arr));
    }
    return 0;
}