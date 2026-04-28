# Heap Sort parallel benchmark тайлан

## Зорилго

Өгөгдлийн өөр өөр хэмжээ дээр Heap Sort алгоритмын дараах хувилбаруудыг харьцуулж хэмжив.

- `Sequential`: нэг урсгалтай суурь хувилбар
- `StdThread`: C++ `std::thread` ашигласан CPU parallel хувилбар
- `OpenMP`: OpenMP directive ашигласан CPU parallel хувилбар
- `CUDA`: GPU дээр хэсэгчилж эрэмдээд CPU дээр merge хийх хувилбар
- `sort_utils.h`: нийтлэг өгөгдөл үүсгэх, heap sort, merge, validation функцууд

## Хэмжсэн үзүүлэлтүүд

- `execution_ms`: бодит эрэмдэх хугацаа. CUDA дээр kernel + CPU merge хугацаа.
- `transfer_to_ms`: CUDA Host -> Device өгөгдөл дамжуулах хугацаа.
- `transfer_from_ms`: CUDA Device -> Host өгөгдөл буцаах хугацаа.
- `total_ms`: нийт хугацаа. CPU дээр `execution_ms`, CUDA дээр transfer + execution нийлбэр.
- `speedup`: `Sequential total_ms / тухайн аргачлалын total_ms`.
- `correct`: эрэмбэлэлт зөв эсэх validation.

## Ажиллуулах команд

```bash
make benchmark
make plots
```

Эсвэл шууд:

```bash
nvcc -std=c++17 -Xcompiler -fopenmp benchmark_all.cu -o benchmark_all
./benchmark_all
python3 plot_results.py
```

## Одоогийн орчны үр дүн

Энэ workspace дээр CUDA compiler (`nvcc`) байгаа боловч CUDA device илрээгүй тул одоогийн хэмжилтэд CUDA мөр гараагүй. GPU-тэй машин дээр `./benchmark_all` ажиллуулахад `CUDA` мөрүүд болон `figures/cuda_transfer_times.png` автоматаар үүснэ.

| Method | n | Total ms | SpeedUp | Correct |
|---|---:|---:|---:|---:|
| Sequential | 10,000 | 4.114990 | 1.000000 | 1 |
| StdThread | 10,000 | 1.718506 | 2.394517 | 1 |
| OpenMP | 10,000 | 1.691650 | 2.432530 | 1 |
| Sequential | 50,000 | 21.452148 | 1.000000 | 1 |
| StdThread | 50,000 | 3.916992 | 5.476689 | 1 |
| OpenMP | 50,000 | 3.078613 | 6.968120 | 1 |
| Sequential | 100,000 | 27.341309 | 1.000000 | 1 |
| StdThread | 100,000 | 6.016113 | 4.544680 | 1 |
| OpenMP | 100,000 | 4.932373 | 5.543236 | 1 |
| Sequential | 500,000 | 167.885254 | 1.000000 | 1 |
| StdThread | 500,000 | 25.638672 | 6.548126 | 1 |
| OpenMP | 500,000 | 33.094238 | 5.072945 | 1 |
| Sequential | 1,000,000 | 336.202393 | 1.000000 | 1 |
| StdThread | 1,000,000 | 52.535645 | 6.399510 | 1 |
| OpenMP | 1,000,000 | 60.845703 | 5.525491 | 1 |

## Үүссэн графикууд

- `figures/execution_times.png`: нийт хугацааны харьцуулалт
- `figures/speedup_results.png`: Sequential-тай харьцуулсан SpeedUp
- `figures/execution_only.png`: transfer-ийг хассан execution-only хугацаа
- `figures/cuda_transfer_times.png`: CUDA device байгаа үед data transfer + execution breakdown

## Дүгнэлт

Одоогийн CPU дээр жижиг өгөгдөлд thread үүсгэх болон merge хийх overhead мэдэгдэхүйц боловч 50,000-аас дээш хэмжээтэй өгөгдөл дээр `StdThread` болон `OpenMP` хувилбарууд Sequential-аас хурдан байна. Энэ хэмжилтэд хамгийн сайн speedup нь `OpenMP` дээр 50,000 элементийн үед ойролцоогоор `6.97x`, `StdThread` дээр 500,000 элементийн үед ойролцоогоор `6.55x` гарсан.

CUDA-ийн хувьд GPU device байхгүй орчинд гүйцэтгэлийн мөр гаргах боломжгүй. GPU-тэй орчинд `transfer_to_ms`, `execution_ms`, `transfer_from_ms`, `total_ms` тус бүр гарч, CPU аргачлалуудтай ижил `speedup` томъёогоор харьцуулагдана.
