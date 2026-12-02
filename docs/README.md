# Материалы ЛР4

Источник: [папка курса на Google Drive](https://drive.google.com/drive/folders/1XqbrmRt70LJOwScFF4dptp5WR2sQnO-8).

- Из корня: `lab_4.pdf` (условие), общая информация, вопросы к защите (раздел «4–5 ЛР»), шаблон отчёта и `Sample CUDA.ipynb`.
- Из папки «Материалы»: лекции 1–3 по CUDA, лекции об эффективном доступе к памяти, оптимизации, редукции и стандартных библиотеках GPU.
- Из папки «Книги»: «Основы работы с технологией CUDA» и «Технология CUDA в примерах».

У варианта 3 в ЛР4 текстовый ввод. Архив бинарных данных для ЛР2, ЛР3 и ЛР5 не нужен. Общая информация, шаблон, `Sample CUDA.ipynb` и лекции 1–3 по CUDA побайтно совпали с файлами в ветке `lab3`.

Сборка программы: `make`; проверка: `make test`; замеры: `make benchmark`; сборка PDF: `make report` (XeLaTeX, Polyglossia и шрифты DejaVu). Все команды запускаются из корня ветки. На общей GPU запускайте замеры под `flock /tmp/opencode/pgptpp-gpu.lock make benchmark`.

Код для сдачи находится в `main.cu`, код для воспроизведения замеров в `report/benchmark.cu`. Чтобы измерить ядро `eliminate` отдельно, выполните `make report/eliminate.exe`, затем `./report/eliminate.exe --bench БЛОКИ ПОТОКИ` с тем же входом. В stderr появится строка `eliminate_ms`.

Профилирование в отчёте воспроизводится на обычной сборке:

```sh
python3 report/benchmark.py --sizes 1024 --input profile.in
make report/benchmark.exe
CUDA_MODULE_LOADING=EAGER flock /tmp/opencode/pgptpp-gpu.lock \
  nsys profile --trace=cuda --sample=none --cpuctxsw=none -o profile \
  ./report/benchmark.exe --bench 256 256 < profile.in
nsys stats --report cuda_api_sum --format csv profile.nsys-rep
```
