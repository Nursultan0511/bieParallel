// CUDA хувилбар: GPU thread бүр нэг chunk эрэмбэлээд CPU дээр chunk-үүдийг merge хийнэ.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "sort_utils.h"

// CUDA API алдаа гарвал яг аль мөр дээр ямар алдаа гарсныг хэвлээд програмыг зогсооно.
static void checkCuda(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Алдаа: " << cudaGetErrorString(err)
                  << " | Мөр: " << line << "\n";
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkCuda((call), __LINE__)

// GPU дээр ажиллах heapify helper.
__device__ void d_heapify(int* arr, int n, int i) {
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

        int tmp = arr[i];
        arr[i] = arr[largest];
        arr[largest] = tmp;
        i = largest;
    }
}

// GPU дээр нэг chunk-ийг HeapSort алгоритмаар эрэмбэлнэ.
__device__ void d_heapSort(int* arr, int n) {
    for (int i = n / 2 - 1; i >= 0; i--) {
        d_heapify(arr, n, i);
    }

    for (int i = n - 1; i > 0; i--) {
        int tmp = arr[0];
        arr[0] = arr[i];
        arr[i] = tmp;
        d_heapify(arr, i, 0);
    }
}

// CUDA kernel: global thread id-ээр өөрийн chunk-ийг сонгож device дээр эрэмбэлнэ.
__global__ void heapSortKernel(int* d_arr, int n, int chunkSize) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int left = tid * chunkSize;
    int right = min(left + chunkSize - 1, n - 1);

    if (left >= n) {
        return;
    }

    d_heapSort(d_arr + left, right - left + 1);
}

// Гурван хэмжээний оролт дээр CUDA HeapSort ажиллуулж хугацаа болон зөв эсэхийг хэвлэнэ.
int main() {
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "CUDA GPU олдсонгүй!\n";
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "╔══════════════════════════════════════╗\n";
    std::cout << "║     CUDA HEAP SORT                   ║\n";
    std::cout << "╚══════════════════════════════════════╝\n";
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "SM тоо: " << prop.multiProcessorCount << "\n";
    std::cout << "Max thread/block: " << prop.maxThreadsPerBlock << "\n\n";

    std::vector<int> sizes = {10000, 100000, 1000000};
    const int threadsPerBlock = 256;

    for (int n : sizes) {
        auto arr = generateRandom(n);
        int* d_arr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_arr, n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_arr, arr.data(), n * sizeof(int), cudaMemcpyHostToDevice));

        auto start = std::chrono::high_resolution_clock::now();
        int chunkSize = threadsPerBlock;
        int numChunks = (n + chunkSize - 1) / chunkSize;
        int numBlocks = (numChunks + threadsPerBlock - 1) / threadsPerBlock;

        heapSortKernel<<<numBlocks, threadsPerBlock>>>(d_arr, n, chunkSize);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(arr.data(), d_arr, n * sizeof(int), cudaMemcpyDeviceToHost));

        int width = chunkSize;
        while (width < n) {
            for (int left = 0; left < n; left += 2 * width) {
                int mid = std::min(left + width - 1, n - 1);
                int right = std::min(left + 2 * width - 1, n - 1);
                if (mid < right) {
                    mergeSorted(arr, left, mid, right);
                }
            }
            width *= 2;
        }

        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << "[n=" << n << "] "
                  << ms << " ms | "
                  << (isSorted(arr) ? "✓ Зөв" : "✗ Алдаа") << "\n";

        CUDA_CHECK(cudaFree(d_arr));
    }

    return 0;
}
