# GReSym ML

ML-сервис дипломного проекта **GReSym (Game Recommendation System)** — рекомендательной системы видеоигр.

Сервис превращает текст игр (название, описание и отобранные отзывы) в **embedding-векторы**, хранит их в векторной базе данных **Milvus**, строит на их основе персональные рекомендации, ищет похожие игры и выполняет офлайн-оценку качества рекомендаций.

> Этот репозиторий содержит только ML-часть GReSym. Пользователи, игры, оценки, HTTP API для клиентов и парсинг Steam находятся в репозитории `backend` (ASP.NET). Веб- и Android-клиенты — в `web-frontend` и `mobile`, Docker-окружение — в `deploy`.

## Возможности

- построение векторов игр моделью [EmbeddingGemma 300M](https://huggingface.co/google/embeddinggemma-300m) (по умолчанию ONNX Runtime на CPU, torch/Sentence Transformers — для GPU);
- хранение векторов в Milvus (HNSW, косинусное сходство) и BM25-индекса для поиска игр;
- массовая векторизация игр из командной строки (с продолжением после прерывания);
- фоновая векторизация по запросам backend через RabbitMQ;
- персональные рекомендации по оценкам, спискам «В планах / Отклонено» и настройкам пользователя (по умолчанию — центрированный item-kNN + слагаемое популярности);
- поиск игр: по ключевым словам (BM25) и по смыслу описания (гибрид BM25 + embedding);
- поиск похожих игр;
- поиск устаревших векторов, резервное копирование и пересборка коллекции без модели;
- офлайн-оценка рекомендаций (leave-k-out, базовые стратегии, коллаборативная фильтрация, LLM-судья);
- скрытие NSFW-игр по запросу backend.

## Архитектура

```text
               MariaDB (только чтение)
                  │
                  │ название, описание, отзывы, Steam-метрики
                  ▼
RabbitMQ ──▶ ML worker ──▶ EmbeddingGemma ──▶ Milvus (векторы + BM25)
  ▲          (векторизация,                    │
  │           рекомендации,                     │ поиск ближайших / BM25
  │           офлайн-оценка)                    ▼
  │                                       ┌─────────────┐
  └───────────── результаты ◀── ML API ◀──│ Milvus      │
                (HTTP: поиск, похожие,    └─────────────┘
                 устаревшие векторы)
```

- **ML worker** обрабатывает очереди RabbitMQ: `ml.vectorize-game` (векторизация одной игры и обновление её BM25-записи),
  `ml.recommend` (расчёт персональных рекомендаций) и `ml.evaluate` (офлайн-оценка). Результаты рекомендаций и оценки
  публикуются обратно в `api.recommendation-results` и `api.evaluation-results`. Если игры в MariaDB больше нет,
  её векторы удаляются. Worker загружает модель при старте (~2.4 ГБ RAM в fp32).
- **ML API** отдаёт синхронные HTTP-методы: поиск по каталогу, похожие игры, список устаревших векторов
  (и `POST /recommendations` только для отладки). Модель при старте не загружается и подгружается лениво при первом
  запросе поиска по смыслу (`exact=false`), поэтому API запускается за несколько секунд.
- ML-сервис **только читает** MariaDB. Записывает в базу данных только backend.

### Текст для векторизации

Вектор игры складывается из двух частей:

- **описание**: текст `название + описание` (HTML удаляется, ссылки и картинки отбрасываются, сохраняются абзацы);
- **отзывы**: до 8 отзывов, очищенных от Steam-BBCode и спама, отобранных по полезности (оценка Steam `weighted_vote_score`,
  затем `votes_up`, длина, id), с долей отрицательных, соответствующей реальному соотношению отзывов игры в Steam.
  Каждый отзыв векторизуется отдельно, затем векторы усредняются и нормируются.

Итоговый вектор (`reviews.fusion = rcenter-concat`, с 2026-11-12):
`normalize([v_описание, √w · normalize(v_отзывы − r̄)])`,
где `w = 0.7 · min(1, отзывов / 8)`, а `r̄` — средний вектор отзывов каталога, зафиксированный в файле `reviews.mean_path`.
Размерность вектора поиска 1536 (две половины по 768). Косинус двух игр равен сходству описаний плюс сходство
центрированных отзывов без перекрёстных слагаемых. У игр без отзывов вторая половина нулевая. Обе части хранятся
в Milvus отдельно, поэтому способ объединения и вес можно менять без модели: `ml recombine`.
Почему так: `docs/evaluation.md` («Fusion sweep») и `docs/ml.md` («Fusion»).

При изменении шаблона текста или правил отбора отзывов нужно увеличить `TEXT_VERSION` в `src/ml/text.py`
и заново векторизовать игры.

### Устаревшие векторы

Векторы не пересчитываются автоматически. Вместе с вектором в Milvus хранится «снимок» исходных данных
(хэш описания, id использованных отзывов, число и доля положительных отзывов в Steam). Команда `ml stale` (и `GET /vectorization/stale`)
сравнивает его с текущим состоянием MariaDB и выдаёт список игр, которые стоит векторизовать заново, с причинами:
изменилось описание, изменился набор отбираемых отзывов, сдвинулась доля положительных отзывов, сильно выросло число отзывов,
устарела версия текста, вектора нет, игра удалена. Администратор выбирает игры и отправляет их на векторизацию
(`POST /api/admin/games/vectorize`).

### Алгоритм рекомендаций по умолчанию

Алгоритм выбран офлайн-оценкой (см. `docs/evaluation.md`): **центрированный item-kNN + слагаемое популярности**.
Это не усреднённый «профиль вкуса»: усреднённый профиль (`build_profile`) оставлен только как базовая стратегия в оценке.

**Входные данные.** Backend отправляет оценки пользователя (только записи с `rating` или `recommend`), списки
`planned` и `rejected` (игры из них, уже имеющие оценку, пропускаются), лимит 1–100 (по умолчанию 20) и настройки:
`mainstream` 0–100 (по умолчанию 10), `dislikeMode` (по умолчанию `ignore`), `dislikeStrength` 0–100 (по умолчанию 50),
`hideNsfw` (по умолчанию `true`).

1. **Веса.** Оценка 1–10 переводится в диапазон [−1, 1] по формуле `(rating − 5.5) / 4.5` (10 → 1, 1 → −1, 5.5 → 0).
   Если оценки нет, используется признак «рекомендую»: ±1. Списки «В планах» и «Отклонено» получают явные веса +0.5 и −0.5.
   Понравившимися считаются игры с весом > 0 (включая «В планах»). Все переданные игры (оценённые, запланированные,
   отклонённые) исключаются из выдачи; если задан `hideNsfw`, дополнительно исключаются все NSFW-игры.
2. **Центрирование.** Из каталога берётся средний вектор (`CatalogueStats.mean` — среднее 5000 случайных векторов,
   с фиксированным seed) и каждый вектор сдвигается: `center(v) = normalize(v − mean)`. Это убирает общее для всех
   эмбеддингов направление, из-за которого обычный косинус отдавал предпочтение «хабам» — играм в центре каталога,
   близким к любому профилю.
3. **Кандидаты (item-kNN).** Для каждой из **30 понравившихся игр с наибольшим весом** (`KNN_QUERIES = 30`) выполняется
   поиск в Milvus по **50 ближайших соседей** (`KNN_NEIGHBOURS = 50`), одним пакетным запросом. Кандидаты объединяются
   и дедуплицируются; оценённые/списочные/NSFW-игры заранее исключены. Дополнительно, если включён вклад популярности,
   к пулу добавляются до **1000 популярных игр**, которых пользователь ещё не оценивал и не добавлял в списки.
4. **Оценка кандидата.** Для каждого кандидата считается косинус (на центрированных векторах) с каждой из 30
   понравившихся игр, умноженный на её вес. **kNN-оценка = среднее трёх лучших таких взвешенных сходств**
   (`KNN_TOP = 3`). Это позволяет пользователю любить несколько несвязанных жанров: близости к одной понравившейся
   игре достаточно, чтобы попасть в топ, тогда как усреднённый профиль «застревал» бы между жанрами.
   Вклад популярности: `β = 0.5 · mainstream / 100`, популярность игры = `log(1 + рекомендаций Steam) / log(1 + максимум)` ∈ [0, 1].
   Итог: `score = kNN + β · popularity`. По умолчанию `mainstream = 10` → `β = 0.05`; чем больше значение, тем выше
   вес известности игры.
5. **Непонравившиеся игры.** По умолчанию (`dislikeMode = ignore`) они не влияют на оценку (только исключаются из выдачи).
   Опциональные режимы (вес `λ = dislikeStrength / 100`, 0 = без эффекта):
   - `penalize_closer` (внутренне `margin`): `score −= λ · max(0, ближайшее сходство с нелюбимой − ближайшее сходство с любимой)` —
     штрафуются только игры, более близкие к нелюбимой, чем к любой любимой;
   - `penalize_similar` (`knn`): `score −= λ · лучшее взвешенное сходство с одной нелюбимой игрой`;
   - `hide_similar` (`exclude`): для каждой из 30 сильнейших нелюбимых игр скрываются `dislikeStrength` ближайших соседей
     (при 0 эффекта нет).
   В офлайн-оценке ни один режим не превзошёл `ignore`, поэтому по умолчанию непонравившиеся игры игнорируются.
6. **Выдача.** Кандидаты сортируются по `score` по убыванию (устойчиво), выбираются первые `limit` игр; возвращаются
   `gameId` и `score`. Если у пользователя нет ни одной понравившейся игры с вектором, результат пустой — backend
   показывает популярные игры. `usedRatings` = число понравившихся игр с вектором плюс число нелюбимых, если режим
   непонравившихся активен.

Справочник каталога (средний вектор, числа рекомендаций Steam и 3000 самых популярных игр с уже центрированными
векторами) кешируется (`catalogue.py`): загружается при первом запросе (~6 с) и перезагружается раз в 6 часов.
Типичный запрос занимает ~0.2–0.4 с для пользователя с ~150 понравившимися играми и ~3 с для библиотеки в ~21 000 игр.
NSFW-исключения читаются из MariaDB для каждой операции; если чтение классификации не удалось, операция завершается
ошибкой, а не ищет без фильтра.

### Поиск игр

`GET /search?q=…&exact=…` (backend: `GET /api/games?search=…&exact=…`). Режим выбирает вызывающий клиент:

- **`exact=true` (по умолчанию)** — ключевой поиск только по BM25. Модель не нужна, ~10 мс.
- **`exact=false`** — поиск по смыслу («игра-песочница с открытым миром и строительством»): к спискам BM25 добавляются
  ближайшие к эмбеддингу запроса игры из плотной коллекции. **ML API загружает модель при первом таком запросе**
  (ONNX на CPU ~10–20 с; torch на CPU — заметно дольше) и держит её в памяти (~2.4 ГБ RAM). После загрузки запрос
  занимает ~0.2–0.3 с. Если `search.dense: false` или модель не загрузилась, возвращается `mode: "bm25"`; неудачная
  загрузка не повторяется до перезапуска.

**Объединение — взвешенный RRF**: `score = Σ weight / (k + rank)`, `k = 60`, по трём спискам кандидатов (по 100):
BM25 по названиям (вес 2), BM25 по описаниям (1), плотный поиск (2, только `exact=false`). RRF использует только ранги,
поэтому оценки BM25 и косинусы не нужно приводить к одной шкале. Названия — отдельный более тяжёлый список: иначе игра,
упомянувшая «Satisfactory» в описании, могла бы обогнать саму Satisfactory. NSFW-игры исключаются до отбора кандидатов.

**BM25-индекс `games_text_v1`** — отдельная коллекция Milvus (плотная коллекция не затрагивается):
`title`, `text` (очищенное описание), разреженные поля `title_sparse`/`text_sparse` (BM25-функции Milvus,
`SPARSE_INVERTED_INDEX`, метрика `BM25`), а также `desc_hash`, `text_version`, `updated_at`.
Анализатор: стандартный токенизатор + `lowercase` + стоп-слова `_russian_` + русский стеммер (латиница проходит в нижнем регистре).
BM25-векторы считает сам Milvus при вставке и поиске, поэтому отдельной модели/словаря нет, а IDF остаётся актуальным.
`Vectorizer.vectorize` (worker и `ml vectorize`) обновляет и вектор, и текстовую строку игры, а для удалённых игр удаляет обе.
`ml index-text --all --skip-existing` строит/обновляет индекс без модели (несколько минут для всего каталога).

### NSFW-видимость

Backend передаёт `hideNsfw` в `GET /search`, `GET /games/{id}/similar` и задачи `ml.recommend`. Отладочный HTTP-запрос
рекомендаций принимает то же поле. Значение по умолчанию — `true`; офлайн-оценка и векторизация не ограничиваются.
ML читает из MariaDB список id NSFW-игр (`game_tags` + `tags.nsfw`) отдельным подключением для каждой операции;
исключения применяются к обоим полям BM25, плотному поиску, поиску кандидатов рекомендаций и пулу популярных игр
до применения лимитов. Скрытые оценки и записи списков продолжают влиять на профиль; backend дополнительно
перепроверяет выданные id по актуальной классификации. Новых полей в Milvus и переиндексации не требуется.

## Структура репозитория

```text
.
├── src/ml/
│   ├── __init__.py          # CLI: ml api | worker | vectorize | index-text | stale | evaluate | judge | recombine | export | import
│   ├── config.py            # Загрузка конфигурации (config.example.json + config.json + GRESYM_ML__*)
│   ├── db.py                # Чтение игр, отзывов и пользователей из MariaDB
│   ├── text.py              # Очистка HTML, шаблон текста игры, TEXT_VERSION, хэш текста
│   ├── reviews.py           # Очистка и отбор отзывов, вес отзывов
│   ├── fusion.py            # Объединение векторов описания и отзывов (sum / rcenter / concat / rcenter-concat)
│   ├── embedder.py          # Модель эмбеддингов (ONNX Runtime через FastEmbed или Sentence Transformers)
│   ├── vectors.py           # Коллекция Milvus: запись, поиск, повторы при обрывах соединения
│   ├── vectorize.py         # Векторизация игр (worker и массовый CLI)
│   ├── staleness.py         # Поиск устаревших векторов
│   ├── recommend.py         # Алгоритм рекомендаций по умолчанию и поиск похожих игр
│   ├── personal.py          # Общий запрос/ответ рекомендаций для worker и HTTP API
│   ├── catalogue.py         # Кеш среднего вектора, популярности и топ-3000 игр
│   ├── search.py            # Поиск игр: взвешенный RRF BM25 + плотный поиск
│   ├── text_index.py        # BM25-коллекция games_text_v1 и ml index-text
│   ├── visibility.py        # Исключение NSFW-игр
│   ├── api.py               # HTTP API (FastAPI)
│   ├── worker.py            # RabbitMQ consumers: векторизация, рекомендации, оценка
│   ├── backup.py            # Резервная копия векторов (ml export / ml import)
│   ├── recombine.py         # Пересборка коллекции с другим объединением без модели (ml recombine)
│   ├── memstore.py          # Векторы в памяти и точный поиск для ml evaluate --fusion
│   ├── evaluation.py        # Офлайн-оценка рекомендаций (leave-k-out, базовые стратегии, метрики)
│   ├── cf.py                # Базовые методы коллаборативной фильтрации: EASE, item-CF, популярность (ml evaluate --cf)
│   ├── tags.py              # TF-IDF по тегам (базовая стратегия оценки)
│   └── judge.py, judged.py  # LLM-судья релевантности и метрики (ml judge)
├── tests/                   # Офлайн-проверки (python unittest)
├── scripts/
│   ├── collect_steam_users.py  # Сбор анонимизированных пользователей Steam для оценки
│   └── filter_reviews.py       # Разметка низкокачественных отзывов (дообученный ALBERT)
├── models/                  # Модели (не в git): embeddinggemma-300m/ и embeddinggemma-300m-onnx/
├── config.example.json      # Пример конфигурации (в git)
├── config.json              # Локальная конфигурация с секретами (не в git)
├── Dockerfile               # Тонкий образ для `ml api` и `ml worker` (поверх gresym/ml-torch)
├── Dockerfile.torch         # Базовый образ с окружением и CPU/GPU PyTorch
├── pyproject.toml
└── uv.lock
```

## Требования

- Linux;
- [uv](https://docs.astral.sh/uv/) 0.12+ (Python 3.14 uv установит сам);
- MariaDB с базой данных GReSym (заполняется backend и парсером);
- Milvus 3.0 и RabbitMQ 4.x (Docker Compose из `../deploy`, RabbitMQ нужен только для `worker`);
- около 4 ГБ свободной оперативной памяти для модели.

PyTorch устанавливается в CPU-версии (индекс `pytorch-cpu` в `pyproject.toml`), видеокарта не нужна.
По умолчанию используется ONNX Runtime на CPU (`model.backend: onnx`).
GPU (AMD ROCm или NVIDIA CUDA) включается через `torch` (`model.backend: torch`) — в Docker настройкой
`TORCH_BACKEND=rocm|cuda ./manage.sh setup` в `../deploy` (см. README репозиториев `deploy` и организации).
Без Docker нужно заменить torch вручную и запускать через `uv run --no-sync`:

```bash
uv sync
uv pip uninstall torch
uv pip install --prerelease allow --index https://download.pytorch.org/whl/rocm7.14 torch   # или .../cu132
# индекс версионный (rocm7.14 / cu132) и меняется с релизами torch/ROCm — сверяйтесь с https://download.pytorch.org/whl/
# в config.json: "model": {"backend": "torch", "device": "cuda", "dtype": "bfloat16"}  (для ROCm тоже cuda; на RX 6600 быстрее float16)
uv run --no-sync ml worker
```

Опция `model.backend: onnx` поддерживает только CPU; для GPU нужен `model.backend: torch` и скачанная исходная модель.

## Установка

### 1. Зависимости

```bash
uv sync
```

### 2. Модель

Модели хранятся в игнорируемом git каталоге `models/`. По умолчанию (`model.backend: onnx`) используется ONNX Runtime на CPU. ONNX-модель нужно скачать в `models/embeddinggemma-300m-onnx/`:

```bash
uv run hf download onnx-community/embeddinggemma-300m-ONNX --local-dir models/embeddinggemma-300m-onnx
```

Для работы на GPU (`model.backend: torch`) нужна исходная модель в `models/embeddinggemma-300m/`:

```bash
uv run hf download google/embeddinggemma-300m --local-dir models/embeddinggemma-300m
```

или через git (нужен `git-lfs`):

```bash
git clone https://huggingface.co/google/embeddinggemma-300m models/embeddinggemma-300m
```

Для объединения `rcenter-concat` нужен зафиксированный средний вектор отзывов `reviews.mean_path`
(`models/fusion/review-mean-games_gemma_03b_rc07.npy`). Он создаётся `ml recombine`/`ml import` и должен
переезжать вместе с коллекцией Milvus; `ml export` включает его в резервную копию.

### 3. Milvus и RabbitMQ

Milvus 3.0.2, RabbitMQ 4.2 и MariaDB запускаются через Docker Compose из `../deploy`:

```bash
../deploy/manage.sh up
```

Milvus доступен на `localhost:19530`, RabbitMQ на `localhost:5672`. Проверка состояния Milvus:

```bash
curl localhost:9091/healthz
```

Exchange и очереди RabbitMQ создаются автоматически при запуске worker или при первой публикации из backend.

### 4. Конфигурация

Настройки читаются из `config.example.json` (в git), поверх которого накладывается `config.json` (не в git).
Поэтому в `config.json` достаточно указать только секреты:

```json
{
  "database": { "user": "...", "password": "..." },
  "rabbitmq": { "user": "...", "password": "..." }
}
```

Для ML-сервиса достаточно пользователя MariaDB с правами только на чтение (`SELECT`).
Незаполненные значения (`""`, `xxx`, `###`) приводят к ошибке при запуске с указанием, что нужно заполнить.
Путь к конфигурации можно переопределить переменной окружения `GRESYM_ML_CONFIG`.
Отдельные значения переопределяются переменными `GRESYM_ML__<РАЗДЕЛ>__<КЛЮЧ>` (например, `GRESYM_ML__DATABASE__HOST=mariadb`).
Так настраиваются Docker-контейнеры. Если секреты заданы переменными, `config.json` не обязателен.

Основные параметры `config.example.json`:

| Параметр | Значение по умолчанию | Описание |
|---|---|---|
| `database.*` | `localhost:3306`, `GamesRecommend` | Подключение к MariaDB (только чтение) |
| `milvus.uri` | `http://localhost:19530` | Адрес Milvus |
| `milvus.collection` | `games_gemma_03b_rc07` | Коллекция с векторами игр (одна коллекция = одна модель и один `reviews.fusion`) |
| `milvus.text_collection` | `games_text_v1` | BM25-коллекция названий и описаний |
| `milvus.retry_attempts`, `retry_backoff` | `6`, `2.0` | Повторы временных ошибок Milvus с экспоненциальной задержкой |
| `rabbitmq.*` | `localhost:5672`, `gresym.tasks`, `ml.vectorize-game` | Подключение и имена exchange/очередей (должны совпадать с backend) |
| `rabbitmq.delivery_limit` | `5` | Попыток обработки до перемещения в `.dlq` (также для результатов оценки/рекомендаций) |
| `rabbitmq.prefetch` | `4` | Prefetch для очередей векторизации |
| `rabbitmq.recommendation_*`, `evaluation_*` | `ml.recommend`, `ml.evaluate`, `api.*-results` | Имена очередей и ключей маршрутизации рекомендаций и офлайн-оценки |
| `model.name` | `google/embeddinggemma-300m` | Имя модели для FastEmbed/метаданных бэкапа |
| `model.backend` | `onnx` | `onnx` (FastEmbed + ONNX Runtime, только CPU) или `torch` (Sentence Transformers, CPU/GPU) |
| `model.path` | `models/embeddinggemma-300m` | Путь к модели для torch (относительно каталога репозитория) |
| `model.onnx_path` | `models/embeddinggemma-300m-onnx` | Путь к ONNX-модели |
| `model.dimension` | `768` | Размерность векторов модели |
| `model.query_prefix` | `task: search result \| query: ` | Префикс поискового запроса для EmbeddingGemma |
| `model.document_prefix` | `""` | Префикс документов/описаний (у EmbeddingGemma пустой) |
| `model.max_seq_length` | `1024` | Максимальная длина текста в токенах (длинные тексты обрезаются) |
| `model.batch_size` | `1` | Размер батча (на CPU 1 оказался быстрее 8) |
| `model.threads` | `null` | Число потоков (`null` — по умолчанию) |
| `model.device` | `cpu` | `cpu`, `cuda` (NVIDIA и AMD ROCm, только torch) или `auto` |
| `model.dtype` | `float32` | `float32` для CPU, `bfloat16`/`float16` для GPU (torch) |
| `reviews.max_selected` | `8` | Сколько отзывов учитывается в векторе игры |
| `reviews.max_chars` | `600` | Длина, до которой обрезается отзыв |
| `reviews.weight_max` | `0.7` | Вес отзывов при `max_selected` отзывах |
| `reviews.fusion` | `rcenter-concat` | Способ объединения описания и отзывов: `sum`, `rcenter`, `concat`, `rcenter-concat` |
| `reviews.mean_path` | `models/fusion/review-mean-games_gemma_03b_rc07.npy` | Зафиксированный средний вектор отзывов (для `rcenter*`), пишет `ml recombine`/`ml import` |
| `search.*` | `dense: true`, `candidates: 100`, `rrf_k: 60`, веса `2/1/2` | Параметры поиска (BM25 + плотный) |
| `staleness.*` | см. `config.example.json` | Пороги для поиска устаревших векторов |
| `steam.*` | см. `config.example.json` | Параметры скрипта `collect_steam_users.py` |
| `judge.*` | пусто | LLM-судья для `ml judge` (OpenAI-совместимый API; `api_key` — в `config.json`) |
| `api.host`, `api.port` | `127.0.0.1:8000` | Адрес HTTP API |

### Важно

`config.json` содержит учётные данные и не должен попадать в репозиторий. При смене модели или размерности векторов
нужно указать новое имя коллекции (`milvus.collection`) и заново векторизовать игры. Одна коллекция = одна модель
и один `reviews.fusion`; смена объединения без модели выполняется через `ml recombine` в новую коллекцию.

## Запуск

Все команды выполняются из корня репозитория.

### Массовая векторизация и поисковый индекс

```bash
uv run ml vectorize --limit 100            # первые 100 игр по id
uv run ml vectorize --ids 1,5,32           # конкретные игры
uv run ml vectorize --start 1000 --end 2000  # диапазон id
uv run ml vectorize --all --skip-existing  # все игры, пропуская уже векторизованные
uv run ml index-text --all --skip-existing # BM25-индекс без модели, ~2.5 мин для всего каталога
```

Векторы сохраняются порциями по 32 игры, поэтому прерванный запуск можно продолжить с флагом `--skip-existing`.
Скорость зависит от модели, бэкенда и железа: на CPU с ONNX это заметно медленнее GPU; игры с отзывами векторизуются
в несколько раз дольше, так как каждый отзыв — отдельный текст. `vectorize` заодно обновляет BM25-строки тех же игр.

### Устаревшие векторы

```bash
uv run ml stale                                   # список игр, которые стоит векторизовать заново
uv run ml stale --reason description --limit 50   # только с изменённым описанием
uv run ml vectorize --ids $(uv run ml stale --ids-only --reason reviews)
```

### Резервная копия векторов

```bash
uv run ml export                         # вся коллекция → milvus-<коллекция>-<дата>.npz (модель не нужна)
uv run ml export --out backup.npz
uv run ml export --from 1 --to 100000    # только диапазон id
uv run ml import backup.npz              # создаёт коллекцию и загружает векторы
uv run ml import backup.npz --collection test --yes   # в другую коллекцию / в непустую коллекцию
```

Файл содержит все поля, включая векторы и средний вектор отзывов, и не зависит от версии Milvus. Импорт проверяет модель,
размерность и соответствие `reviews.fusion`.

### Другой способ объединения векторов

```bash
uv run ml recombine --from games_gemma_03b_v1 --to games_gemma_03b_rc07   # ~5 минут, модель не нужна
```

Пересчитывает вектор поиска каждой игры по `reviews.fusion` / `reviews.weight_max` из сохранённых частей в новую коллекцию
(исходная только читается). Для `rcenter*` при отсутствии файла `reviews.mean_path` вычисляет и сохраняет средний вектор отзывов.

### Офлайн-оценка рекомендаций

```bash
uv run python scripts/collect_steam_users.py --seeds <профиль> --count 200   # сбор анонимизированных пользователей Steam → data/steam-users.json
uv run ml evaluate                                          # Precision/Recall/HitRate/nDCG@K, MRR против popular и random
uv run ml evaluate --test-selection random-liked --json report.json
uv run ml evaluate --center --fusion sum:0.35,rcenter-concat:0.7 --json sweep.json   # сравнение способов объединения, парные CI
uv run ml judge sweep.json --users 100 --json judged.json                           # LLM-судья (нужен judge.* в config.json)
uv run ml evaluate --center --cf --json cf.json                                     # + коллаборативная фильтрация (EASE, item-CF)
```

Для сбора нужны `steam.api_key` и `steam.anonymization_salt` в `config.json`. Файл импортируется в БД через backend
(`POST /api/admin/evaluation/steam-users/import`), а запуск через API (`POST /api/admin/evaluation/runs`) обрабатывает worker.
Подробности: `docs/evaluation.md` в корне проекта.

Разметка низкокачественных отзывов (отдельный скрипт, дообученный ALBERT):

```bash
uv run python scripts/filter_reviews.py --model <HF id | путь> [--threshold 0.2] [--device cuda]
```

### Docker

Docker Compose для всего проекта находится в `../deploy` (MariaDB, RabbitMQ, Milvus, Openinary, а в профиле `app` ещё API, `ml api` и `ml worker`).
Образ из этого репозитория тонкий: он собирается поверх локального базового образа `gresym/ml-torch:<тег>` с окружением и CPU/GPU PyTorch.
Модель в образ не входит: выбранный каталог модели из `models/` монтируется только для чтения.

### Worker (очереди RabbitMQ)

```bash
uv run ml worker
```

Загружает модель и одновременно обслуживает три очереди:

- `ml.vectorize-game` — сообщение `{ "gameId": 123, "reason": "game-updated" }`: векторизация игры и обновление BM25;
- `ml.recommend` — задача рекомендации `{recommendationId, ratings, planned, rejected, limit, mainstream, dislikeMode, dislikeStrength, hideNsfw}`:
  результат публикуется в `api.recommendation-results` как `{recommendationId, status: "completed"|"failed", items, usedRatings, error?}`;
- `ml.evaluate` — задача офлайн-оценки `{runId}`: прогресс и отчёт публикуются в `api.evaluation-results`.

Некорректные сообщения сразу перемещаются в `.dlq`. При ошибке обработки сообщение возвращается в очередь и после
исчерпания `delivery_limit` (5 для векторизации, 3 для рекомендаций, 2 для оценки) тоже попадает в `.dlq`.
Для рекомендаций worker на последней попытке или при невалидном payload возвращает `failed`, чтобы backend сразу
переключился на популярные игры.

### HTTP API

```bash
uv run ml api
```

Документация Swagger доступна по адресу `http://127.0.0.1:8000/docs`.

| Метод | Путь | Описание |
|---|---|---|
| `GET` | `/health` | Состояние сервиса, коллекция и количество векторов |
| `POST` | `/recommendations` | Рекомендации по оценкам/спискам пользователя (используется для отладки; backend ходит через RabbitMQ) |
| `GET` | `/games/{id}/similar?limit=10&hideNsfw=true` | Похожие игры (404, если у игры нет вектора) |
| `GET` | `/search?q=…&exact=true&hideNsfw=true&limit=200` | Поиск игр; `mode: "bm25"` или `"hybrid"` |
| `GET` | `/vectorization/stale?reason=…&limit=100&offset=0` | Игры с устаревшими векторами, по убыванию приоритета |

Пример запроса рекомендаций:

```bash
curl -X POST http://127.0.0.1:8000/recommendations \
  -H 'Content-Type: application/json' \
  -d '{"ratings": [{"gameId": 1, "rating": 10}, {"gameId": 6, "recommend": false}], "planned": [10], "rejected": [12], "limit": 5, "mainstream": 10}'
```

Тело запроса: `ratings` (до 5000, `rating` 1–10 и/или `recommend`), `planned` и `rejected` (id, до 5000),
`limit` 1–100 (по умолчанию 20), `mainstream` 0–100 (по умолчанию 10),
`dislikeMode` (`ignore` / `penalize_closer` / `penalize_similar` / `hide_similar`, по умолчанию `ignore`),
`dislikeStrength` 0–100 (по умолчанию 50), `hideNsfw` (по умолчанию `true`).

Ответ:

```json
{
  "items": [{ "gameId": 26, "score": 0.47 }, { "gameId": 16, "score": 0.44 }],
  "usedRatings": 2,
  "mainstream": 10,
  "dislikeMode": "ignore",
  "dislikeStrength": 50
}
```

`score` — итоговая оценка алгоритма (kNN + вклад популярности − штраф за непонравившиеся). API не имеет аутентификации
и по умолчанию слушает только `127.0.0.1`. Его вызывает backend, а не клиенты напрямую.

## Модель

По умолчанию используется **EmbeddingGemma 300M** через ONNX Runtime (FastEmbed):

- 300 млн параметров, векторы размерности 768;
- поддержка более 100 языков, включая русский (описания игр в базе данных на русском);
- описания и отзывы игр векторизуются как документы (без префикса), поисковые запросы используют `model.query_prefix`
  (`task: search result | query: `).

Для GPU можно переключить `model.backend` на `torch`; для этого скачайте исходную модель в каталог `model.path`
и укажите `model.device: cuda`, `model.dtype: bfloat16` или `float16`. ONNX-бэкенд работает только на CPU.

## Тесты

Из каталога `ml/`:

```bash
uv run python -m unittest discover -s tests -v
```
