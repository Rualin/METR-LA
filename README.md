# Прогноз скорости движения по данным дорожных датчиков

Фатеев Юрий

## Постановка задачи

По последнему часу измерений прогнозируем скорости на следующие 30 минут для 207 дорожных датчиков округа Лос-Анджелес. Сравнение двух нейросетей с одинаковыми обучаемыми слоями показывает, помогает ли учитывать связи между участками дороги. [Исследование DCRNN](https://arxiv.org/abs/1707.01926)

### Формат входных и выходных данных

На входе CSV в UTF-8. Заголовок содержит `timestamp` и столбцы `sensor_000` … `sensor_206` в порядке датчиков архива. В файле 12 строк с последовательными отметками ISO 8601 через пять минут и скоростями в милях в час. Пропущенные измерения обозначаются пустой ячейкой или нулём. Внутренний тензор имеет форму `[1, 12, 207, 2]`. Два признака — нормализованная скорость и признак наличия измерения.

Выходной CSV сохраняет те же столбцы и содержит шесть будущих отметок времени. Если последнее измерение датировано 08:00, прогнозы относятся к отметкам 08:05–08:30. Скорости записываются в милях в час. Тензор на выходе модели имеет форму `[1, 6, 207]`. [Формат METR-LA](https://torch-spatiotemporal.readthedocs.io/en/latest/_modules/tsl/datasets/metr_la.html)

### Метрики

Основная метрика — MAE в милях в час по всем доступным целевым значениям и шести горизонтам. Отдельно считаются RMSE и MAE по каждому горизонту, в том числе через 15 и 30 минут. Ориентир из описания проекта — до 4,2 мили в час на горизонте 30 минут. В опубликованных экспериментах историческое среднее даёт 4,16, а DCRNN — 3,15. [Таблица экспериментов DCRNN](https://arxiv.org/html/1707.01926#S4.T1)

### Валидация

Ряд делится по времени в пропорции 70% / 10% / 20%. Все 12 входных и шесть выходных отсчётов окна лежат внутри одной части. Среднее, стандартное отклонение и медианы датчиков вычисляются по доступным наблюдениям обучающей части. Контрольная точка выбирается по MAE на валидации. Все три метода оцениваются на одинаковых окнах и известных целевых значениях. [Схема разбиения METR-LA](https://arxiv.org/html/1707.01926#S4)

### Данные

Архив содержит 34 272 пятиминутных отсчёта за март–июнь 2012 года и матрицу смежности дорожных датчиков. Около 8,1% скоростей отсутствуют. Пропуски исключаются из статистик, целевых функций и метрик. На входе они получают нулевое нормализованное значение и нулевой признак наличия измерения. [Архив METR-LA](https://anl.app.box.com/shared/static/plgsv3te0akmqluiuqva34su60nn93c2) · [Описание файлов архива](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/blob/master/torch_geometric_temporal/dataset/metr_la.py)

## Моделирование

### Бейзлайн

`persistence` повторяет последнее доступное измерение данного датчика на все шесть шагов. Если за входной час нет показаний, используется медиана скорости этого датчика на обучении.

`temporal` использует ту же архитектуру, что и основная модель, с единичной матрицей смежности. Свёртки и линейные слои обрабатывают каждый датчик по его собственному ряду. [Анализ пространственных связей в DCRNN](https://arxiv.org/html/1707.01926#S4.SS3)

### Основная модель

`graph` извлекает 16 признаков для каждого датчика двумя общими по датчикам временными свёртками. Затем нормализованная по строкам матрица смежности агрегирует признаки соседей. Линейный слой преобразует результат агрегации, который добавляется к признакам самого датчика. Последний слой предсказывает все шесть горизонтов за один проход. [Пространственно-временные свёртки](https://www.ijcai.org/proceedings/2018/505) · [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/common/trainer.html)

## Внедрение

Команды пакета подготавливают данные, обучают модели, экспортируют основную модель и прогнозируют скорости из CSV. В ONNX встроены матрица смежности и обратное преобразование выходных скоростей. ONNX можно запустить в CLI, в Triton или через MLflow Serving. Из того же ONNX строится TensorRT engine. [PyTorch ONNX](https://docs.pytorch.org/docs/stable/onnx.html) · [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/) · [Triton ONNX Runtime](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/onnxruntime_backend/README.html)

## Setup

Целевое окружение — Ubuntu 24.04 LTS (x86-64), Python 3.12 и Bash. Установите Git и [uv](https://docs.astral.sh/uv/getting-started/installation/) версии 0.14.0, с которой создан и проверен lock-файл, затем получите исходный код.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
hash -r
uv --version
uv python install 3.12
git clone https://github.com/Rualin/METR-LA.git
cd METR-LA
```

Остальные команды выполняются из корня клона. uv создаст виртуальное окружение `.venv` и установит зависимости из `uv.lock`. Выберите один вариант установки. Для обучения на CPU выполните следующую команду.

```bash
uv sync --locked --extra train --extra cpu
```

Для обучения на NVIDIA установите драйвер, совместимый с CUDA 12.6, и выберите соответствующую сборку PyTorch. Hydra позволяет явно задать `train.accelerator=cpu` или `train.accelerator=gpu`. По умолчанию Lightning выбирает устройство автоматически. [PyTorch в uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

```bash
nvidia-smi
uv sync --locked --extra train --extra cuda
```

Продолжайте после успешного завершения `uv sync`. Extra `train` устанавливает MLflow, Lightning и библиотеки экспорта модели. Активируйте `.venv` в каждом новом терминале, где выполняете Python-команды проекта, и проверьте доступность команд.

```bash
source .venv/bin/activate
traffic-forecast --help
dvc --version
mlflow --version
pre-commit install
pre-commit run --all-files
```

Если `mlflow` отсутствует, проверьте вывод `uv --version` и успешность установки. Для CPU команда `uv sync --locked --extra train --extra cpu && source .venv/bin/activate` устанавливает и активирует всё окружение обучения. Для NVIDIA замените `cpu` на `cuda`. При ошибке `--locked` проверьте версию uv и наличие актуальных `pyproject.toml` и `uv.lock` из Git. Используйте команды напрямую из активированного окружения.

Для отдельного окружения локального ONNX-инференса достаточно `uv sync --locked --no-dev`, активации `.venv` и файлов `model.onnx` и `metadata.json` в папке экспортированной модели. В `uv.lock` закреплены прямые и транзитивные зависимости.

### Загрузка данных

Архив версионируется через DVC. В Git хранится указатель `data/metr-la.zip.dvc`, а хранилище `.dvc-storage/` локально для каждого клона. При первом запуске оно пустое, поэтому начните с `prepare`. Команда пытается восстановить архив через DVC, при необходимости скачивает его из открытого источника, проверяет SHA-256 и заполняет локальное DVC-хранилище.

```bash
traffic-forecast prepare
dvc status -c
dvc pull
```

После первого заполнения хранилища `dvc pull` восстанавливает версионируемый архив.

Если при скачивании возникает ошибка `Network is unreachable`, проверьте доступ к источнику. Можно попробовать загрузить архив по IPv4 и проверить его контрольную сумму перед размещением в проекте.

```bash
tmp_archive=$(mktemp)
curl -4 -fL 'https://anl.app.box.com/shared/static/plgsv3te0akmqluiuqva34su60nn93c2' -o "$tmp_archive" &&
  echo "82319afd4a2ef3327c0551bf0e1f2adb14395a8ecf65cd393d4fe24cf574d34e  $tmp_archive" | sha256sum -c - &&
  cp "$tmp_archive" data/metr-la.zip
rm -f "$tmp_archive"
```

Если источник недоступен с этой машины, скачайте архив на другой машине и перенесите его в `data/metr-la.zip` внутри клона. После ручной загрузки или переноса выполните проверку архива и заполните локальное DVC-хранилище следующими командами. Эти же шаги подходят, если архив уже присутствует, но DVC сообщает об отсутствующих объектах.

```bash
traffic-forecast prepare &&
  dvc commit data/metr-la.zip.dvc &&
  dvc push data/metr-la.zip.dvc &&
  dvc status -c &&
  dvc pull
```

Команды `train` и `infer` также автоматически восстанавливают и проверяют архив при необходимости. [Команда DVC pull](https://dvc.org/doc/command-reference/pull)

## Train

Если MLflow Tracking ещё не запущен, поднимите его в отдельном терминале из корня репозитория. Адрес `http://127.0.0.1:8080` уже задан в конфигурации.

```bash
source .venv/bin/activate
mkdir -p mlartifacts
mlflow server --host 127.0.0.1 --port 8080 \
  --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Затем в другом терминале проверьте связь с MLflow, подготовьте данные и запустите весь эксперимент.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8080/health
traffic-forecast prepare
traffic-forecast train
```

Команда `prepare` восстанавливает архив и проверяет хронологические разбиения. Предобработка (маска пропусков, нормализация и формирование окон) выполняется в коде обучения автоматически. `train` без флагов оценивает persistence, обучает временную и графовую модели и сравнивает их на валидации и тесте.

Отдельные методы и переопределения Hydra можно запускать следующими командами.

```bash
traffic-forecast train --model persistence
traffic-forecast train --model temporal train.max_epochs=10
traffic-forecast train --model graph train.accelerator=cpu
```

В окружении с extra `cuda` можно запустить графовую модель с `train.accelerator=gpu`. Конфиги данных, модели, обучения и инференса входят в устанавливаемый пакет. Переопределения Hydra передаются как `группа.параметр=значение`. [Hydra](https://hydra.cc/docs/intro/)

Лучшие контрольные точки сохраняются в `artifacts/temporal.ckpt` и `artifacts/graph.ckpt`. Каждый общий запуск пишет отдельную папку `plots/<время запуска>/` с итоговым CSV, журналами эпох, конфигурацией, версией кода и тремя графиками. Графики показывают тренировочную потерю, валидационную потерю и валидационную MAE в милях в час. MLflow получает метрики, параметры, Git commit ID и графики. [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)

### Результаты контрольного запуска

Сравнение времени суток, направлений графа, батчей и снижения шага обучения приведено в [отчёте об экспериментах](EXPERIMENTS.md).

Обе нейросети обучены на RTX 3060 Laptop с начальными настройками проекта и `seed=42`. Ниже тестовые ошибки в милях в час.

| Модель                         |   MAE |  RMSE | MAE через 15 мин | MAE через 30 мин |
| ------------------------------ | ----: | ----: | ---------------: | ---------------: |
| Последнее измерение            | 3,567 | 6,639 |            3,491 |            4,190 |
| Временная CNN                  | 3,183 | 6,353 |            3,099 |            3,810 |
| Временная CNN с графовым слоем | 3,150 | 6,221 |            3,070 |            3,774 |

## Production preparation

После обучения графовой модели экспортируйте ONNX. Если параметры данных менялись при обучении, передайте те же переопределения при экспорте.

```bash
traffic-forecast export-onnx
```

Команда сохраняет `model.onnx` и `metadata.json` в `artifacts/forecast/` и создаёт структуру репозитория моделей в `artifacts/triton/`. ONNX содержит веса, граф и преобразование выхода в мили в час. Препроцессинг CSV использует сохранённые в `metadata.json` статистики нормализации и размерности. Проверка сравнивает прогнозы PyTorch и ONNX Runtime на окне из версионируемого DVC-архива.

Чтобы собрать TensorRT engine на подходящей NVIDIA GPU, установите дополнительную группу и запустите экспорт. Сборка использует фиксированный размер входа из ONNX. Затем команда проверяет прогноз движка через CUDA и сохраняет `artifacts/forecast/model.plan`. Собирайте движок в окружении, где он будет использоваться. [Матрица совместимости TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)

```bash
uv sync --locked --extra train --extra cuda --extra tensorrt
source .venv/bin/activate
traffic-forecast export-tensorrt
```

## Infer

`prepare` может извлечь окно реальных скоростей из тестовой части DVC-архива. Архив NumPy хранит порядок отсчётов, поэтому CSV-пример снабжается демонстрационной шкалой времени. Для своих данных укажите последовательные отметки измерений.

```bash
traffic-forecast prepare --example artifacts/example.csv
traffic-forecast infer --input artifacts/example.csv --output artifacts/predictions.csv
```

### Triton Inference Server

После экспорта ONNX установите [Docker Engine для Ubuntu](https://docs.docker.com/engine/install/ubuntu/) и выполните команду из корня проекта. ONNX-модель в Triton выполняется на CPU.

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/artifacts/triton,target=/models,readonly" \
  nvcr.io/nvidia/tritonserver:25.04-py3 tritonserver --model-repository=/models
```

В другом терминале проверьте готовность модели и запустите клиент, который выполняет тот же препроцессинг и записывает прогноз в том же формате.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/v2/models/traffic_forecast/ready
traffic-forecast infer --input artifacts/example.csv --output artifacts/triton-predictions.csv --triton-url http://127.0.0.1:8000
```

В контрольном прогоне проверены конфигурация и HTTP-клиент Triton с имитацией серверного ответа.

### MLflow Serving

Этот вариант запускается непосредственно в Python-окружении с `--extra train`. После успешного экспорта ONNX сохраните путь к MLflow-модели из вывода команды в переменную и запустите сервер.

```bash
source .venv/bin/activate
model_dir=$(traffic-forecast export-mlflow | sed -n 's/^MLflow bundle: //p')
mlflow models serve -m "$model_dir" --env-manager local --host 127.0.0.1 --port 5001
```

В отдельном терминале выполните HTTP-инференс.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:5001/ping
traffic-forecast infer --input artifacts/example.csv --output artifacts/mlflow-predictions.csv --mlflow-url http://127.0.0.1:5001
```

В контрольном прогоне ответ MLflow Serving совпал с локальным ONNX-инференсом.
