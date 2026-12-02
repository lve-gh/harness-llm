# Harness для оценки LLM

Harness сравнивает готовые языковые модели на одинаковых примерах с разными промптами. CLI оценивает ответы, сохраняет их и формирует отчёты. В Streamlit можно сравнить модели и посмотреть, где они ошиблись. Обучение моделей не требуется. [Спецификация проекта](PROJECT_SPEC.md).

## Демонстрация

```sh
docker compose up --build
```

Откройте [лидерборд](http://127.0.0.1:8501). Compose запускает короткую оценку трёх синтетических примеров через мок HTTP API, сохраняет ответы и поднимает дашборд. Для запуска нужны Docker и Compose v2. Веса и токены для демонстрации не требуются.

Для проверки CLI без Docker используйте `uv run evalh demo`. Первая установка зависимостей потребует доступа к PyPI.

## Реальная оценка через Ollama

Установите Python 3.12 и uv. Запустите Ollama и скачайте компактную модель.

```sh
ollama pull qwen2.5:1.5b
uv run evalh run --task boolq --model qwen2.5:1.5b
```

По умолчанию клиент обращается к `http://127.0.0.1:11434/v1`. При использовании другого провайдера задайте переменные окружения.

| Переменная | Назначение |
| --- | --- |
| `EVALH_BASE_URL` | Базовый URL OpenAI-совместимого API с суффиксом `/v1`. |
| `EVALH_MODEL` | Идентификатор модели для `run`, когда не передан `--model`. |
| `EVALH_API_KEY` | Токен API. Локальный Ollama допускает запросы без него. |
| `EVALH_CACHE_NAMESPACE` | Идентификатор версии сервера, весов или развёртывания. Измените его при обновлении модели под прежним тегом. |
| `EVALH_RUNS_DIR` | Каталог артефактов в дашборде. Значение по умолчанию `.evalh/runs`. |

Все вызовы модели проходят через `POST /v1/chat/completions`. Того же клиента можно использовать с llama.cpp, vLLM или облачным API, если сервер принимает использованные параметры. [Совместимость Ollama с OpenAI API](https://docs.ollama.com/api/openai-compatibility).

Для матрицы скачайте пять моделей из [конфигурации](examples/matrix.yaml), затем запустите её.

```sh
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
ollama pull gemma3:1b
ollama pull smollm2:1.7b
uv run evalh matrix examples/matrix.yaml
uv run --extra dashboard streamlit run src/evalh/report/dashboard.py
```

Каждая комбинация в матрице использует 20 примеров, seed 42, температуру 0 и до 8 токенов ответа для классификации или 20 для GSM8K. Вариант 3-shot использует три примера из обучающей части. Для сравнения дополнительных моделей добавьте `qwen2.5:3b` и `llama3.2:3b` в список `models` и скачайте их. Повторите исходную команду после сбоя, чтобы использовать сохранённые ответы.

Для контейнерного прогона сервис `runner` из профиля `benchmark` обращается к `ollama:11434`. Запустите `docker compose --profile benchmark up -d ollama`, скачайте каждый нужный тег через `docker compose exec ollama ollama pull <тег>` и выполните `docker compose --profile benchmark run --rm runner`. Чтобы открыть реальные результаты, задайте `EVALH_RUNS_DIR=/data/runs` перед перезапуском сервиса `dashboard`.

## Архитектура

```mermaid
flowchart LR
    YAML["YAML + Jinja2"] --> Tasks["Реестр задач"]
    HF["Hugging Face Parquet"] --> Tasks
    Tasks --> Runner["CLI / асинхронный runner"]
    Runner <--> LLM["OpenAI-совместимый HTTP API"]
    Runner <--> SQLite["SQLite-кэш ответов"]
    Runner --> Extract["Regex, TeX, нормализация"]
    Extract --> Files["summary.json · predictions.jsonl"]
    Files --> ST["Streamlit"]
    Files --> Track["MLflow / W&B"]
```

- `tasks/` валидирует YAML, загружает открытые Parquet-экспорты Hugging Face и сохраняет локальный снимок сплита. Детерминированная выборка даёт одинаковые тестовые примеры для всех моделей и вариантов промпта с одним seed. [Hugging Face Dataset Viewer](https://huggingface.co/docs/dataset-viewer/en/parquet).
- `runner/` ограничивает число одновременных запросов. После успешного ответа SQLite сразу сохраняет его по хешу URL, пространства кэша, модели, промпта и параметров генерации. Поэтому повторный запуск после сбоя отправляет запросы только для недостающих ответов. Финальные артефакты пишутся атомарно.
- `extract.py` извлекает варианты, булевы и числовые ответы, включая десятичные числа и распространённые TeX-дроби. Свободные ответы сравниваются после нормализации регистра и пробелов. Ошибка извлечения считается ошибкой ответа и отдельно снижает `extraction_rate`.
- `report/` считает percentile bootstrap с 2000 повторными выборками на NumPy и показывает 95% интервалы по отдельной модели, задаче и промпту. JSONL содержит точный отправленный промпт, эталон, исходный ответ, извлечённое значение и результат сравнения.
- `track.py` передаёт параметры, метрики, интервалы и оба артефакта на выбранный сервер. Хеши данных и конфигурации в сводке позволяют проверить, совпадает ли повторный эксперимент с опубликованным.

### Задачи и конфигурация

| CLI ID | Датасет | Проверяемая часть | Примеров по умолчанию |
| --- | --- | --- | ---: |
| `boolq` | [BoolQ](https://huggingface.co/datasets/google/boolq) | validation | 30 |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | main/test | 30 |
| `arc_easy` | [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) | ARC-Easy/test | 30 |
| `tiny_mmlu` | [tinyMMLU](https://huggingface.co/datasets/tinyBenchmarks/tinyMMLU) | all/test | 100 |
| `tiny_gsm8k` | [tinyGSM8k](https://huggingface.co/datasets/tinyBenchmarks/tinyGSM8k) | main/test | 100 |
| `tiny_arc` | [tinyAI2_arc](https://huggingface.co/datasets/tinyBenchmarks/tinyAI2_arc) | ARC-Challenge/test | 100 |
| `danetqa` | [RussianSuperGLUE в Parquet](https://huggingface.co/datasets/OVHaiLLM/russian_super_glue) | danetqa/validation | 30 |
| `parus` | [RussianSuperGLUE в Parquet](https://huggingface.co/datasets/OVHaiLLM/russian_super_glue) | parus/validation | 30 |

`uv run evalh tasks` перечисляет задачи. Чтобы добавить свою, положите YAML в каталог, переданный через `--tasks-dir`. Используйте [BoolQ](src/evalh/tasks/builtin/boolq.yaml) как пример. В конфиге задаются тип задачи (`bool`, `numeric`, `multiple_choice` или `generation`), Jinja2-шаблон, выражение для эталона, regex с группой захвата, метрики, параметры генерации и варианты промптов. Вариант может заменить шаблон и задать число демонстраций. При `beam_search: true` клиент передаёт расширение `use_beam_search`; включайте его только для сервера, который документирует поддержку этого поля.

### Трекинг

По умолчанию артефакты остаются в `.evalh/runs/`. Для MLflow задайте `MLFLOW_TRACKING_URI` с адресом сервера и выполните `uv run --extra mlflow evalh run --task boolq --track mlflow`. Параметр `MLFLOW_EXPERIMENT_NAME` задаёт имя эксперимента. Для локальной записи без сервера используйте URI `file:///` с абсолютным путём и `MLFLOW_ALLOW_FILE_STORE=true`. [Хранилища MLflow](https://mlflow.org/docs/latest/tracking/backend-stores/).

Для Weights & Biases выполните `uv run --extra wandb evalh run --task boolq --track wandb`. Перед запуском задайте `WANDB_PROJECT` и авторизуйтесь в W&B либо установите `WANDB_MODE=offline` для локального режима. Оба примера используют `EVALH_MODEL` из окружения.

### LLM как судья

Подготовьте JSONL с человеческими оценками. Для сопоставления по спецификации разметьте 50 примеров и укажите уникальный `id` для каждого.

```json
{"id":"example-01","question":"Столица Франции?","reference":"Париж","response":"Столица — Париж.","human_correct":true}
```

`uv run evalh judge annotations.jsonl --model qwen2.5:1.5b` выдаёт долю совпадений, 95% bootstrap-интервал, Cohen’s κ и число нераспознанных вердиктов. Нераспознанный вердикт снижает долю совпадений. В таком прогоне κ не рассчитывается. Вердикты сохраняются в `.evalh/judge/`.

Для воспроизведения проверки с опубликованной человеческой разметкой выполните `uv run python examples/prepare_judge.py .evalh/judge-ae.jsonl`, затем передайте полученный файл в `evalh judge`. Скрипт выбирает 50 разных вопросов из Answer Equivalence Test с seed 42, по 25 на класс. В выборку входят непустые ответы, отличающиеся от эталона после нормализации. [Датасет и человеческая разметка](https://github.com/google-research-datasets/answer-equivalence-dataset), [статья](https://aclanthology.org/2022.emnlp-main.20/).

## Измеренные результаты

В первом CPU-прогоне Qwen2.5 0.5B правильно ответила на 10 из 20 вопросов BoolQ в режиме zero-shot. Accuracy составила 50% с 95% bootstrap-интервалом 30–70%, доля извлечённых ответов — 100%. Условия прогона — Windows, Intel Core i7‑8700, 16 ГБ RAM, Ollama 0.40.19 с отключённым GPU, seed 42 и temperature 0.

## Проверки

```sh
uv sync --locked --all-extras
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync mypy
uv run --no-sync pytest
uv run --no-sync pre-commit install
```

CI выполняет проверки, собирает Docker-образ и запускает в нём офлайн-демо. Тесты по умолчанию подменяют модель и HTTP-источники. Для отдельной проверки с реальной моделью задайте `EVALH_MODEL=qwen2.5:0.5b` и выполните `uv run --no-sync pytest -m slow --no-cov` при работающем Ollama.

## Ограничения

- Короткие подмножества подходят для инженерной проверки и разведочного сравнения. Интервалы показывают неопределённость на использованных примерах. Они не учитывают изменение весов, параметров сервера и состава промпта. Для tinyBenchmarks используется простая доля правильных ответов по выборке, без весов и оценивателя авторов работы.
- Числовые ответы сравниваются точно после нормализации. Синонимы для свободного текста нужно описать в YAML либо проверять отдельно.
- При первом запуске нужны интернет-доступ к Hugging Face и модели или заранее заполненные локальные кэши. Доступность API, поддержка seed и совпадение результатов между движками зависят от провайдера.
- CPU-прогон загружает модели последовательно. Время зависит от длины промпта и квантизации. Полная матрица требует больше времени, чем одна задача. Для этой рабочей станции веса и исполняемые файлы Ollama размещены на диске E: из-за ограничения свободного места на C:.
