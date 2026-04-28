NVCC ?= nvcc
CXXFLAGS ?= -std=c++17

.PHONY: all benchmark plots clean

all: benchmark_all

benchmark_all: benchmark_all.cu sort_utils.h
	$(NVCC) $(CXXFLAGS) -Xcompiler -fopenmp benchmark_all.cu -o benchmark_all

benchmark: benchmark_all
	./benchmark_all

plots:
	python3 plot_results.py

clean:
	rm -f benchmark_all
	rm -rf figures
