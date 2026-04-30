#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <omp.h>

#include "sort_utils.h"

/*
 * benchmark_all.cu
 *
 * Энэ файл нь 4 хувилбарын HeapSort benchmark-ийг нэг дор ажиллуулна:
 *   1. Sequential  - нэг CPU thread
 *   2. StdThread   - C++ std::thread
 *   3. OpenMP      - OpenMP parallel for
 *   4. CUDA        - GPU kernel + CPU merge
 *
 * Үр дүн:
 *   - Terminal дээр 10,000 / 100,000 / 1,000,000 хэмжээний харьцуулсан хүснэгт хэвлэнэ.
 *   - results.csv файлд хэмжилтийн үр дүнг хадгална.
 */

/*
 * Нэг method, нэг input size дээр хийсэн benchmark-ийн үр дүнг хадгална.
 *
 * execution_ms:
 *   CPU хувилбар дээр нийт sort хугацаа.
 *   CUDA хувилбар дээр kernel + CPU merge хугацаа.
 *
 * transfer_to_ms / transfer_from_ms:
 *   Зөвхөн CUDA дээр CPU <-> GPU хуулалтын хугацаа.
 *
 * total_ms:
 *   Хүснэгтэд харуулах нийт хугацаа.
 */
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

/*
 * CUDA runtime/device ашиглах боломжтой эсэхийг хадгална.
 * available=false бол CUDA benchmark ажиллуулахгүй, message дээр шалтгааныг хэвлэнэ.
 */
struct CudaAvailability {
    bool available = false;
    std::string message;
};

// Benchmark хийх input size-ууд болон terminal хүснэгтэд харуулах method дараалал.
static const std::vector<int> kBenchmarkSizes = {10000, 100000, 1000000};
static const std::vector<std::string> kDisplayMethods = {"Sequential", "StdThread", "OpenMP", "CUDA"};

/*
 * CUDA API дуудлага бүрийн алдааг шалгана.
 * Алдаа гарвал CUDA runtime-ийн message болон source line-ийг хэвлээд програмыг зогсооно.
 */
static void checkCuda(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Алдаа: " << cudaGetErrorString(err)
                  << " | Мөр: " << line << "\n";
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkCuda((call), __LINE__)

/*
 * CPU талын хугацаа хэмжих helper.
 * high_resolution_clock-ийн одоогийн timestamp-ийг millisecond нэгжээр буцаана.
 */
static double nowMs() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

/*
 * CUDA driver болон CUDA-capable GPU байгаа эсэхийг шалгана.
 *
 * Хэрвээ GPU/driver байхгүй бол program crash хийхгүй.
 * Харин CUDA мөрийг "No GPU" гэж харуулахын тулд шалтгаантай status буцаана.
 */
static CudaAvailability getCudaAvailability() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    if (err != cudaSuccess) {
        std::string message = cudaGetErrorString(err);
        cudaGetLastError();
        return {false, message};
    }

    if (count == 0) {
        return {false, "no CUDA device found"};
    }

    return {true, "available"};
}

/*
 * results vector дотроос method нэр болон input size-аар тохирох Result-ийг хайна.
 * CUDA ажиллаагүй үед тухайн Result байхгүй тул nullptr буцаана.
 */
static const Result* findResult(const std::vector<Result>& results, const std::string& method, int n) {
    for (const auto& result : results) {
        if (result.method == method && result.n == n) {
            return &result;
        }
    }
    return nullptr;
}

/*
 * Terminal хүснэгтийн нэг хугацааны cell-ийг string болгож форматлана.
 * Result байхгүй бол CUDA хэмжилт хийгдээгүй гэж үзээд "No GPU" буцаана.
 */
static std::string formatTimeCell(const Result* result) {
    if (result == nullptr) {
        return "No GPU";
    }

    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << result->total_ms;
    return out.str();
}

/*
 * Тухайн method-ийн бүх input size дээр sort зөв болсон эсэхийг нэгтгэнэ.
 * Бүх хэмжилт correct=true бол "OK", аль нэг нь буруу бол "FAIL" буцаана.
 */
static std::string formatCorrectCell(const std::vector<Result>& results, const std::string& method) {
    bool found = false;
    bool allCorrect = true;

    for (const auto& result : results) {
        if (result.method == method) {
            found = true;
            allCorrect = allCorrect && result.correct;
        }
    }

    if (!found) {
        return "No GPU";
    }

    return allCorrect ? "OK" : "FAIL";
}

/*
 * 4 хувилбарын benchmark үр дүнг нэг terminal хүснэгт болгон хэвлэнэ.
 *
 * Баганууд:
 *   Method     - хувилбарын нэр
 *   10,000     - n=10000 нийт хугацаа
 *   100,000    - n=100000 нийт хугацаа
 *   1,000,000  - n=1000000 нийт хугацаа
 *   Correct    - validation status
 */
static void printComparisonTable(const std::vector<Result>& results) {
    const int methodWidth = 14;
    const int timeWidth = 16;
    const int statusWidth = 10;

    auto printBorder = [&]() {
        std::cout << '+'
                  << std::string(methodWidth, '-')
                  << '+'
                  << std::string(timeWidth, '-')
                  << '+'
                  << std::string(timeWidth, '-')
                  << '+'
                  << std::string(timeWidth, '-')
                  << '+'
                  << std::string(statusWidth, '-')
                  << "+\n";
    };

    std::cout << "\nBenchmark comparison table (total time, ms)\n";
    printBorder();
    std::cout << '|'
              << std::left << std::setw(methodWidth) << "Method"
              << '|'
              << std::right << std::setw(timeWidth) << "10,000"
              << '|'
              << std::right << std::setw(timeWidth) << "100,000"
              << '|'
              << std::right << std::setw(timeWidth) << "1,000,000"
              << '|'
              << std::left << std::setw(statusWidth) << "Correct"
              << "|\n";
    printBorder();

    for (const auto& method : kDisplayMethods) {
        std::cout << '|'
                  << std::left << std::setw(methodWidth) << method
                  << '|';

        for (int n : kBenchmarkSizes) {
            std::cout << std::right << std::setw(timeWidth)
                      << formatTimeCell(findResult(results, method, n))
                      << '|';
        }

        std::cout << std::left << std::setw(statusWidth)
                  << formatCorrectCell(results, method)
                  << "|\n";
    }

    printBorder();
}

/*
 * Өмнө нь тус тусдаа эрэмбэлэгдсэн chunk-үүдийг бүрэн sorted array болтол merge хийнэ.
 *
 * Жишээ:
 *   [A][B][C][D] -> [AB][CD] -> [ABCD]
 *
 * width нь эхний chunk-ийн хэмжээ бөгөөд pass бүрт 2 дахин томорно.
 */
static void mergePasses(std::vector<int>& arr, int width) {
    int n = static_cast<int>(arr.size());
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

/*
 * Sequential хувилбарын wrapper.
 * Нийт массивыг нэг CPU thread дээр heapSort функцээр эрэмбэлнэ.
 */
static void sequentialSort(std::vector<int>& arr) {
    heapSort(arr);
}

/*
 * OpenMP хувилбар.
 *
 * 1. Массивыг numThreads ширхэг chunk болгон хуваана.
 * 2. Chunk бүрийг OpenMP parallel for ашиглан HeapSort хийнэ.
 * 3. Дараа нь merge pass-уудаар chunk-үүдийг нэг sorted array болгоно.
 */
static void openmpSort(std::vector<int>& arr, int numThreads) {
    int n = static_cast<int>(arr.size());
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

/*
 * std::thread worker функц.
 * Нэг thread-д оноогдсон [left, right] хэсгийг local buffer дээр HeapSort хийгээд буцааж хуулна.
 */
static void threadWorker(std::vector<int>& arr, int left, int right) {
    std::vector<int> sub(arr.begin() + left, arr.begin() + right + 1);
    heapSort(sub);
    std::copy(sub.begin(), sub.end(), arr.begin() + left);
}

/*
 * std::thread хувилбар.
 *
 * 1. hardware_concurrency-аар авсан thread тоогоор массивыг chunk болгон хуваана.
 * 2. Thread бүр өөрийн chunk-ийг sort хийнэ.
 * 3. Дараагийн pass-ууд дээр mergeSorted-ийг thread-үүдээр ажиллуулж нэгтгэнэ.
 */
static void stdThreadSort(std::vector<int>& arr, int numThreads) {
    int n = static_cast<int>(arr.size());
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

/*
 * CUDA device heapify helper.
 * CPU дээрх heapify-тэй ижил логиктой боловч GPU thread дотор ажиллана.
 */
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

/*
 * CUDA device HeapSort.
 * GPU thread бүр өөрт ногдсон жижиг chunk дээр энэ функцыг ажиллуулна.
 */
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

/*
 * CUDA kernel.
 *
 * Global thread id ашиглан thread бүр өөрийн chunk-ийн эхлэл/төгсгөлийг олно.
 * Дараа нь тухайн chunk дээр d_heapSort ажиллуулна.
 */
__global__ void heapSortKernel(int* d_arr, int n, int chunkSize) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int left = tid * chunkSize;
    int right = min(left + chunkSize - 1, n - 1);
    if (left >= n) {
        return;
    }
    d_heapSort(d_arr + left, right - left + 1);
}

/*
 * CUDA benchmark ажиллуулна.
 *
 * Алхам:
 *   1. Host array-г device memory рүү хуулна.                  (H2D)
 *   2. heapSortKernel ажиллуулж GPU дээр chunk бүрийг sort хийнэ.
 *   3. Device array-г host memory рүү буцааж хуулна.            (D2H)
 *   4. Host дээр chunk-үүдийг mergePasses функцээр нэгтгэнэ.
 *
 * CUDA event ашиглан H2D, kernel, D2H хугацааг тусад нь хэмжинэ.
 * CPU merge хугацааг nowMs() ашиглан тусад нь хэмжээд total_ms-д нэмнэ.
 */
static Result runCuda(const std::vector<int>& input) {
    const int threadsPerBlock = 256;
    const int chunkSize = 256;

    Result result;
    result.method = "CUDA";
    result.n = static_cast<int>(input.size());

    std::vector<int> arr = input;
    int* d_arr = nullptr;
    size_t bytes = arr.size() * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_arr, bytes));

    cudaEvent_t t0, t1, k0, k1, f0, f1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventCreate(&k0));
    CUDA_CHECK(cudaEventCreate(&k1));
    CUDA_CHECK(cudaEventCreate(&f0));
    CUDA_CHECK(cudaEventCreate(&f1));

    CUDA_CHECK(cudaEventRecord(t0));
    CUDA_CHECK(cudaMemcpy(d_arr, arr.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    int numChunks = (result.n + chunkSize - 1) / chunkSize;
    int numBlocks = (numChunks + threadsPerBlock - 1) / threadsPerBlock;

    CUDA_CHECK(cudaEventRecord(k0));
    heapSortKernel<<<numBlocks, threadsPerBlock>>>(d_arr, result.n, chunkSize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k1));
    CUDA_CHECK(cudaEventSynchronize(k1));

    CUDA_CHECK(cudaEventRecord(f0));
    CUDA_CHECK(cudaMemcpy(arr.data(), d_arr, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(f1));
    CUDA_CHECK(cudaEventSynchronize(f1));

    float toMs = 0.0f;
    float kernelMs = 0.0f;
    float fromMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&toMs, t0, t1));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, k0, k1));
    CUDA_CHECK(cudaEventElapsedTime(&fromMs, f0, f1));

    double mergeStart = nowMs();
    mergePasses(arr, chunkSize);
    double mergeMs = nowMs() - mergeStart;

    result.transfer_to_ms = toMs;
    result.transfer_from_ms = fromMs;
    result.execution_ms = kernelMs + mergeMs;
    result.total_ms = result.transfer_to_ms + result.execution_ms + result.transfer_from_ms;
    result.correct = isSorted(arr);

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaEventDestroy(k0));
    CUDA_CHECK(cudaEventDestroy(k1));
    CUDA_CHECK(cudaEventDestroy(f0));
    CUDA_CHECK(cudaEventDestroy(f1));
    CUDA_CHECK(cudaFree(d_arr));

    return result;
}

/*
 * CPU benchmark wrapper.
 *
 * Sequential, std::thread, OpenMP хувилбаруудыг ижил байдлаар хэмжихийн тулд
 * sortFn callback авч ажиллуулна.
 */
template <typename SortFn>
static Result runCpu(const std::string& method, const std::vector<int>& input, SortFn sortFn) {
    std::vector<int> arr = input;
    double start = nowMs();
    sortFn(arr);
    double elapsed = nowMs() - start;

    Result result;
    result.method = method;
    result.n = static_cast<int>(input.size());
    result.execution_ms = elapsed;
    result.total_ms = elapsed;
    result.correct = isSorted(arr);
    return result;
}

/*
 * results.csv файл бичнэ.
 * Энэ CSV-г plot_results.py уншиж графикуудыг үүсгэдэг.
 */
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

/*
 * Program entry point.
 *
 * 1. CPU thread тоо, OpenMP thread тоо, CUDA availability шалгана.
 * 2. 10,000 / 100,000 / 1,000,000 хэмжээ бүр дээр 4 хувилбарыг ажиллуулна.
 * 3. Sequential-ийг baseline болгон speedup бодно.
 * 4. Terminal хүснэгт хэвлэнэ.
 * 5. results.csv файл бичнэ.
 */
int main() {
    int cpuThreads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int ompThreads = std::max(1, omp_get_max_threads());
    CudaAvailability cuda = getCudaAvailability();

    std::cout << "Threads(std::thread): " << cpuThreads << "\n";
    std::cout << "Threads(OpenMP): " << ompThreads << "\n";
    std::cout << "CUDA: " << cuda.message << "\n\n";

    std::vector<Result> results;

    for (int n : kBenchmarkSizes) {
        std::vector<int> input = generateRandom(n);
        std::cout << "n=" << n << "\n";

        Result seq = runCpu("Sequential", input, sequentialSort);
        seq.speedup = 1.0;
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

        if (cuda.available) {
            Result cudaResult = runCuda(input);
            cudaResult.speedup = seq.total_ms / cudaResult.total_ms;
            results.push_back(cudaResult);
            std::cout << "  CUDA:       " << cudaResult.total_ms << " ms, speedup=" << cudaResult.speedup
                      << " (H2D=" << cudaResult.transfer_to_ms
                      << ", exec=" << cudaResult.execution_ms
                      << ", D2H=" << cudaResult.transfer_from_ms << ")\n";
        } else {
            std::cout << "  CUDA:       No GPU/driver, CUDA time cannot be measured on this machine\n";
        }

        std::cout << "\n";
    }

    printComparisonTable(results);
    writeCsv(results, "results.csv");
    std::cout << "Saved results.csv\n";
    return 0;
}
