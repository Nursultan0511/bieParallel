#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <omp.h>

#include "sort_utils.h"

struct Result {
    std::string method;
    int n = 0;
    double execution_ms = 0.0;
    double transfer_to_ms = 0.0;
    double transfer_from_ms = 0.0;
    double total_ms = 0.0;
    double speedup = 0.0;
    bool correct = false;
};

static double nowMs() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(
        clock::now().time_since_epoch()).count();
}

static void mergePasses(std::vector<int>& arr, int width) {
    int n = (int)arr.size();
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
}

static void sequentialSort(std::vector<int>& arr) {
    heapSort(arr);
}

static void openmpSort(std::vector<int>& arr, int numThreads) {
    int n = (int)arr.size();
    int chunkSize = (n + numThreads - 1) / numThreads;

    #pragma omp parallel for schedule(static) num_threads(numThreads)
    for (int t = 0; t < numThreads; t++) {
        int left = t * chunkSize;
        int right = std::min(left + chunkSize - 1, n - 1);
        if (left >= n) {
            continue;
        }

        std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
        heapSort(sub);
        std::copy(sub.begin(), sub.end(), arr.begin() + left);
    }

    int width = chunkSize;
    while (width < n) {
        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (int left = 0; left < n; left += 2 * width) {
            int mid = std::min(left + width - 1, n - 1);
            int right = std::min(left + 2 * width - 1, n - 1);
            if (mid < right) {
                mergeSorted(arr, left, mid, right);
            }
        }
        width *= 2;
    }
}

static void threadWorker(std::vector<int>& arr, int left, int right) {
    std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
    heapSort(sub);
    std::copy(sub.begin(), sub.end(), arr.begin() + left);
}

static void stdThreadSort(std::vector<int>& arr, int numThreads) {
    int n = (int)arr.size();
    int chunkSize = (n + numThreads - 1) / numThreads;
    std::vector<std::thread> threads;
    threads.reserve(numThreads);

    for (int t = 0; t < numThreads; t++) {
        int left = t * chunkSize;
        int right = std::min(left + chunkSize - 1, n - 1);
        if (left >= n) {
            break;
        }
        threads.emplace_back(threadWorker, std::ref(arr), left, right);
    }
    for (auto& th : threads) {
        th.join();
    }

    int width = chunkSize;
    while (width < n) {
        std::vector<std::thread> mergeThreads;
        for (int left = 0; left < n; left += 2 * width) {
            int mid = std::min(left + width - 1, n - 1);
            int right = std::min(left + 2 * width - 1, n - 1);
            if (mid < right) {
                mergeThreads.emplace_back(mergeSorted, std::ref(arr), left, mid, right);
            }
        }
        for (auto& th : mergeThreads) {
            th.join();
        }
        width *= 2;
    }
}

__device__ void d_heapify(int* arr, int n, int i) {
    while (true) {
        int largest = i;
        int left = 2 * i + 1;
        int right = 2 * i + 2;

        if (left < n && arr[left] > arr[largest]) largest = left;
        if (right < n && arr[right] > arr[largest]) largest = right;
        if (largest == i) break;

        int tmp = arr[i];
        arr[i] = arr[largest];
        arr[largest] = tmp;
        i = largest;
    }
}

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

__global__ void heapSortKernel(int* d_arr, int n, int chunkSize) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int left = tid * chunkSize;
    int right = min(left + chunkSize - 1, n - 1);
    if (left >= n) {
        return;
    }
    d_heapSort(d_arr + left, right - left + 1);
}

static bool hasCudaDevice() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
}

static Result runCuda(const std::vector<int>& input) {
    const int threadsPerBlock = 256;
    const int chunkSize = 256;

    Result result;
    result.method = "CUDA";
    result.n = (int)input.size();

    std::vector<int> arr = input;
    int* d_arr = nullptr;
    size_t bytes = arr.size() * sizeof(int);

    cudaMalloc(&d_arr, bytes);

    cudaEvent_t t0, t1, k0, k1, f0, f1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventCreate(&k0);
    cudaEventCreate(&k1);
    cudaEventCreate(&f0);
    cudaEventCreate(&f1);

    cudaEventRecord(t0);
    cudaMemcpy(d_arr, arr.data(), bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    int numChunks = (result.n + chunkSize - 1) / chunkSize;
    int numBlocks = (numChunks + threadsPerBlock - 1) / threadsPerBlock;

    cudaEventRecord(k0);
    heapSortKernel<<<numBlocks, threadsPerBlock>>>(d_arr, result.n, chunkSize);
    cudaEventRecord(k1);
    cudaEventSynchronize(k1);

    cudaEventRecord(f0);
    cudaMemcpy(arr.data(), d_arr, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(f1);
    cudaEventSynchronize(f1);

    float toMs = 0.0f;
    float kernelMs = 0.0f;
    float fromMs = 0.0f;
    cudaEventElapsedTime(&toMs, t0, t1);
    cudaEventElapsedTime(&kernelMs, k0, k1);
    cudaEventElapsedTime(&fromMs, f0, f1);

    double mergeStart = nowMs();
    mergePasses(arr, chunkSize);
    double mergeMs = nowMs() - mergeStart;

    result.transfer_to_ms = toMs;
    result.transfer_from_ms = fromMs;
    result.execution_ms = kernelMs + mergeMs;
    result.total_ms = result.transfer_to_ms + result.execution_ms + result.transfer_from_ms;
    result.correct = isSorted(arr);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaEventDestroy(k0);
    cudaEventDestroy(k1);
    cudaEventDestroy(f0);
    cudaEventDestroy(f1);
    cudaFree(d_arr);

    return result;
}

template <typename SortFn>
static Result runCpu(const std::string& method, const std::vector<int>& input, SortFn sortFn) {
    std::vector<int> arr = input;
    double start = nowMs();
    sortFn(arr);
    double elapsed = nowMs() - start;

    Result result;
    result.method = method;
    result.n = (int)input.size();
    result.execution_ms = elapsed;
    result.total_ms = elapsed;
    result.correct = isSorted(arr);
    return result;
}

static void writeCsv(const std::vector<Result>& results, const std::string& path) {
    std::ofstream out(path);
    out << "method,n,execution_ms,transfer_to_ms,transfer_from_ms,total_ms,speedup,correct\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& r : results) {
        out << r.method << ','
            << r.n << ','
            << r.execution_ms << ','
            << r.transfer_to_ms << ','
            << r.transfer_from_ms << ','
            << r.total_ms << ','
            << r.speedup << ','
            << (r.correct ? 1 : 0) << '\n';
    }
}

int main() {
    std::vector<int> sizes = {10000, 50000, 100000, 500000, 1000000};
    int cpuThreads = std::max(1u, std::thread::hardware_concurrency());
    int ompThreads = std::max(1, omp_get_max_threads());
    bool cudaAvailable = hasCudaDevice();

    std::cout << "Threads(std::thread): " << cpuThreads << "\n";
    std::cout << "Threads(OpenMP): " << ompThreads << "\n";
    std::cout << "CUDA: " << (cudaAvailable ? "available" : "not available") << "\n\n";

    std::vector<Result> results;

    for (int n : sizes) {
        std::vector<int> input = generateRandom(n);
        std::cout << "n=" << n << "\n";

        Result seq = runCpu("Sequential", input, sequentialSort);
        results.push_back(seq);
        std::cout << "  Sequential: " << seq.total_ms << " ms\n";

        Result th = runCpu("StdThread", input, [cpuThreads](std::vector<int>& arr) {
            stdThreadSort(arr, cpuThreads);
        });
        th.speedup = seq.total_ms / th.total_ms;
        results.push_back(th);
        std::cout << "  StdThread:  " << th.total_ms << " ms, speedup=" << th.speedup << "\n";

        Result omp = runCpu("OpenMP", input, [ompThreads](std::vector<int>& arr) {
            openmpSort(arr, ompThreads);
        });
        omp.speedup = seq.total_ms / omp.total_ms;
        results.push_back(omp);
        std::cout << "  OpenMP:     " << omp.total_ms << " ms, speedup=" << omp.speedup << "\n";

        if (cudaAvailable) {
            Result cuda = runCuda(input);
            cuda.speedup = seq.total_ms / cuda.total_ms;
            results.push_back(cuda);
            std::cout << "  CUDA:       " << cuda.total_ms << " ms, speedup=" << cuda.speedup
                      << " (H2D=" << cuda.transfer_to_ms
                      << ", exec=" << cuda.execution_ms
                      << ", D2H=" << cuda.transfer_from_ms << ")\n";
        }

        results[results.size() - (cudaAvailable ? 4 : 3)].speedup = 1.0;
        std::cout << "\n";
    }

    writeCsv(results, "results.csv");
    std::cout << "Saved results.csv\n";
    return 0;
}
