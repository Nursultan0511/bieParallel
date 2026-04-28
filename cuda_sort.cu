#include <iostream>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <chrono>
#include "sort_utils.h"

// ── GPU дээр heapify ──────────────────────────────────
__device__ void d_heapify(int* arr, int n, int i) {
    while (true) {
        int largest = i;
        int left    = 2 * i + 1;
        int right   = 2 * i + 2;

        if (left  < n && arr[left]  > arr[largest]) largest = left;
        if (right < n && arr[right] > arr[largest]) largest = right;

        if (largest == i) break;

        int tmp = arr[i]; arr[i] = arr[largest]; arr[largest] = tmp;
        i = largest;
    }
}

// ── Kernel: хэсэг тус бүрт HeapSort ──────────────────
__global__ void heapSortKernel(int* arr, int n, int chunkSize) {
    int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    int left  = tid * chunkSize;
    int right = min(left + chunkSize - 1, n - 1);

    if (left >= n) return;

    int size = right - left + 1;

    // Max-heap байгуулах
    for (int i = size / 2 - 1; i >= 0; i--)
        d_heapify(arr + left, size, i);

    // Задлах
    for (int i = size - 1; i > 0; i--) {
        int tmp = arr[left]; arr[left] = arr[left + i]; arr[left + i] = tmp;
        d_heapify(arr + left, i, 0);
    }
}

// ── CPU дээр нийлүүлэх (merge) ────────────────────────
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
    // GPU шалгах
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        std::cerr << "CUDA GPU олдсонгүй!\n";
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "GPU: " << prop.name << "\n";

    srand(42);
    std::vector<int> sizes = {10000, 100000, 1000000};

    int threadsPerBlock = 256;

    for (int n : sizes) {
        auto arr = generateRandom(n);

        int* d_arr;
        cudaMalloc(&d_arr, n * sizeof(int));
        cudaMemcpy(d_arr, arr.data(), n * sizeof(int), cudaMemcpyHostToDevice);

        auto start = std::chrono::high_resolution_clock::now();

        // 1. Хэсэг тус бүрт GPU HeapSort
        int chunkSize = max(1, n / (threadsPerBlock));
        int numChunks = (n + chunkSize - 1) / chunkSize;
        int blocks    = (numChunks + threadsPerBlock - 1) / threadsPerBlock;

        heapSortKernel<<<blocks, threadsPerBlock>>>(d_arr, n, chunkSize);
        cudaDeviceSynchronize();

        // 2. GPU → CPU хуулж, нийлүүлнэ
        cudaMemcpy(arr.data(), d_arr, n * sizeof(int), cudaMemcpyDeviceToHost);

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
        std::cout << "CUDA HeapSort [n=" << n << "]: " << ms << " ms\n";

        cudaFree(d_arr);
    }
    return 0;
}