NVCC = /usr/bin/nvcc
NVCCFLAGS = -O3 -Werror cross-execution-space-call
CUDA_ARCH = -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75
BIN = main
REPORT_NAME = Отчет_ЛР4_Фокин

all: $(BIN)

$(BIN): main.cu Makefile
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -o $@ $< -lm

report/benchmark.exe report/eliminate.exe: report/benchmark.cu Makefile
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(if $(filter report/eliminate.exe,$@),-DTIME_ELIMINATE) -o $@ $< -lm

report/cpu_ref: report/cpu_ref.cpp Makefile
	$(CXX) -O3 -march=native -o $@ $<

test: $(BIN)
	python3 tests/test_lab4.py ./$(BIN)

benchmark: report/benchmark.exe report/cpu_ref
	CUDA_MODULE_LOADING=EAGER python3 report/benchmark.py

run: $(BIN)
	./$(BIN)

sign:
	gpg -ab $(or $(FILE),main.cu)

report: report/report.tex
	pdflatex -halt-on-error -jobname="$(REPORT_NAME)" -interaction=nonstopmode -output-directory report $<
	pdflatex -halt-on-error -jobname="$(REPORT_NAME)" -interaction=nonstopmode -output-directory report $<
	rm -f report/*.aux report/*.log report/*.out report/*.toc

clean:
	rm -f $(BIN) report/benchmark.exe report/eliminate.exe report/cpu_ref report/*.aux report/*.log report/*.out report/*.toc

.PHONY: all test benchmark run sign report clean
