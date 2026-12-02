NVCC = /usr/bin/nvcc
CUDAFLAGS = -O3 -Werror cross-execution-space-call -lm
ARCH = -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75
BIN = lab5

all: $(BIN)

$(BIN): main.cu
	$(NVCC) $(CUDAFLAGS) $(ARCH) -o $@ $<

lab5_bench.exe: report/benchmark.cu
	$(NVCC) $(CUDAFLAGS) $(ARCH) -DLAB5_BENCH -o $@ $<

lab5_cpu.exe: report/cpu_ref.cpp
	$(CXX) -O3 -std=c++17 -Wall -Wextra -o $@ $<

test: $(BIN)
	python3 tests/test_lab5.py

benchmark: lab5_bench.exe lab5_cpu.exe
	python3 report/benchmark.py

report/Отчет_ЛР5_Фокин.pdf: report/report.tex report/benchmark_results.csv main.cu report/cpu_ref.cpp
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build report/report.tex
	cp .build/report.pdf $@

report: report/Отчет_ЛР5_Фокин.pdf

sign:
	gpg -ab main.cu

clean:
	rm -f $(BIN) lab5_bench.exe lab5_cpu.exe

.PHONY: all test benchmark report clean sign
