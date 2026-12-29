# AGENTS.md — инструкция для ИИ-агентов

> Прочитай этот файл целиком до любых изменений в репозитории. Здесь описано текущее состояние `main`, правила работы с ветками и то, что уже было испробовано.

## 1. Главное правило: ветки — независимые эксперименты

- `main` — зафиксированный рабочий baseline: **быстрый DSP v3 без нейросетей** (тег `v3-dsp-baseline`). Он должен оставаться быстрым, лёгким и воспроизводимым.
- Каждый альтернативный путь решения (нейросеть, квантованная модель, другой DSP, гибрид) развивается в **отдельной ветке от `main`**:
  - `exp/neural-bs-roformer` — BS-RoFormer (ONNX / int8 / fp16 и т. п.);
  - `exp/neural-mdxnet-onnx` — лёгкие MDX-Net / MDX23C;
  - `exp/neural-mel-roformer` — Mel-Band RoFormer;
  - `exp/dsp-v4` — только если это принципиально другой DSP-подход.
- **Ветки нельзя сливать друг с другом и в `main`.** Запрещены `git merge`, автоматический rebase-merge и fast-forward-слияние экспериментальных веток. Это не feature-ветки, а взаимоисключающие гипотезы: они меняют одни и те же файлы (`separator.py`, `worker.py`, `main.py`, `Dockerfile`, `requirements.txt`, фронтенд, тесты) и проверяют разные компромиссы «качество / скорость / память». Слияние смешает конфигурации и уничтожит чистоту эксперимента и эталонный baseline.
- Сравнение веток — только по результатам замеров и прослушивания. Победителя выбирает владелец. Только после явного решения владельца изменения победившей ветки переносятся в `main` **новым коммитом / squash-PR / cherry-pick** (с обновлением README, AGENTS.md и тестов), а не merge-коммитом.
- Точечные общие исправления (например, баг в API, не относящийся к гипотезе) можно переносить между ветками через `git cherry-pick` конкретного коммита. Это не считается слиянием.
- Пуш разрешён только в свою ветку: `git push -u origin exp/<имя>`. В `main` напрямую не пушить без явного разрешения владельца; force-push запрещён.
- Не переключай ветки с незакоммиченными изменениями. Для параллельной работы над несколькими ветками используй `git worktree add ../music-to-text-<branch> <branch>`.
- На каждой экспериментальной ветке обнови раздел «Журнал экспериментов» в этом файле (или заведи `docs/experiments/<branch>.md`): гипотеза, модель и версия, лицензия/происхождение весов, что изменено, время/память/качество, следующий шаг.

## 2. Текущее состояние `main` (DSP v3)

- Один сервис: FastAPI + React 19/Vite в одном multi-stage Docker-образе (`python:3.12-alpine` + ffmpeg + NumPy, ~383 МБ).
- Вокал: `backend/app/separator.py`, алгоритм `center + lowcut + harmonic + soft-comb + guarded-gate`:
  - центр-маска по когерентности/балансу каналов;
  - нуль-фазовый Butterworth-ФВЧ 12-го порядка на 215 Гц (72 дБ/окт);
  - HPSS (гармоника/перкуссия);
  - YIN (80–700 Гц, порог 0.15, первый локальный минимум) + мягкий гармонический гребень (floor 0.40→0.60, sigma 0.09);
  - щадящий шумовой порог с предохранителем (p25/p90, `over=2.5`, нижний предел 0.25, отключение при малой динамике);
  - полки Presence +1.5 дБ (от 2.5 кГц) и Air +1.0 дБ (от 6 кГц), сглаживание маски, peak norm 0.92.
- Выход: MP3 44,1 кГц, стерео, 192 кбит/с (ffmpeg).
- Замеры в контейнере: 20 с — **1,4–1,9 с** (×11–14), 4 мин — **~18 с**, пик RSS ~190 / ~590 МБ, образ 383 МБ.
- 57 pytest-тестов проходят в контейнере. Стенд качества — 5 треков с эталонным вокалом + синтетика; цифры v2→v3 и ограничения — в `README.md`.
- Владелец **не удовлетворён качеством** DSP и хочет тестировать нейросети, квантованные модели и другие варианты — этим занимаются экспериментальные ветки, а не `main`.

### Текущая ветка `exp/neural-mdxnet-onnx` (MDX-Net ONNX, на прослушивании у владельца)

- В `backend/app/separator.py` DSP заменён на `MdxOnnxEngine` (UVR-MDX-NET-Voc_FT.onnx, 66 762 490 Б, SHA-256 `534b2070…ce111`, ONNX Runtime 1.32.0 CPU, 8 потоков, `enable_cpu_mem_arena=False`). Веса в git/образ не входят: скачиваются в `/app/data/models` (или `LAB_MODELS_DIR`) при первом задании, проверяются по SHA-256; override — `LAB_MDX_MODEL_PATH`, `LAB_MDX_MODEL_URL`, `LAB_MDX_THREADS`.
- Runtime-образ — `python:3.12-slim` + ffmpeg + `onnxruntime==1.32.0` + NumPy; образ **1,02 ГБ** (на `main` 383 МБ). `describe_engine()` → `onnx-mdxnet` / `UVR-MDX-NET-Voc_FT (ONNX Runtime, CPU)`, `ALGORITHM_INFO.id = mdxnet_voc_ft_onnx`. Контракт API/UI не менялся.
- Замеры на том же стенде: 20 с — **39–51 с в зависимости от нагрузки CPU** (на свободном CPU 39–41 с, первый запуск 49,7 с с загрузкой и скачиванием весов), ×0,40–0,51 RTF, пик RSS 1,34 ГиБ; 4 мин — **430 с (7:10)**, ×0,56 RTF, пик RSS 1,64 ГиБ. Один чанк ≈ 8,5–9,7 с на 8 потоках; 4 чанка на 20 с, 42 на 4 мин (overlap 0.02).
- Качество на стенде из 5 треков (среднее): SNR **7,20 дБ** против 0,86 у DSP v3, корреляция 0,874 против 0,721, утечка инструментала −16,92 против −10,14 дБ, утечка баса −31,61 против −16,16 дБ. Тон 440 Гц + шум 12 дБ после MP3: 31,7 дБ против 16,5. `only_time_reverb` по-прежнему сложный (−8,1 дБ утечки).
- Тесты: **55 passed, 1 skipped** (медленный тест с реальной моделью включается `LAB_TEST_MDX_MODEL=/path/to/UVR-MDX-NET-Voc_FT.onnx`). В `test_utils.py` DSP-регрессии заменены на roundtrip STFT/ISTFT, константы модели, скачивание/checksum и ffmpeg-тесты.
- Журнал эксперимента (гипотеза, происхождение/лицензия весов, что изменено, все замеры, ограничения, следующий шаг) — в [`docs/neural.md`](docs/neural.md), раздел «Эксперимент `exp/neural-mdxnet-onnx`». В `main` ветку не сливать; перенос — только новым коммитом/squash-PR после явного решения владельца.

### Ключевые файлы

| Файл | Назначение |
| --- | --- |
| `backend/app/separator.py` | весь DSP-экстрактор и кодирование MP3 |
| `backend/app/worker.py` | FIFO-воркер, `describe_engine()` (строка `algorithm` для `/api/health`) |
| `backend/app/main.py` | FastAPI: загрузка, треки, Range/HEAD-аудио, статика, `/api/health` |
| `backend/app/db.py` | SQLite (WAL): `tracks`, `vocals` |
| `backend/app/audio_utils.py` | ffprobe, подготовка playback, форматирование ошибок |
| `backend/app/config.py` | пути и переменные окружения |
| `backend/tests/test_utils.py` | регрессии DSP (частота, тон в шуме, guards, YIN, comb) |
| `backend/tests/test_api.py` | API, очередь, Range, retry, recovery |
| `frontend/src/App.tsx` | весь интерфейс (русский): загрузка, 3 колонки, список треков |
| `frontend/src/api.ts` | типы и клиент API |
| `scripts/smoke.py` | end-to-end проверка живого контейнера |
| `README.md` | пользовательская документация, метрики, ограничения |
| `docs/neural.md` | правила нейро-экспериментов, порядок моделей и архив удалённого нейросетевого v1 |
| `docs/screenshots/overview.png` | скриншот интерфейса |

## 3. Контракт сервиса

- Интерфейс и документация — на русском. Один экран: загрузка нескольких файлов, 3 колонки (оригинал / вокал / заглушка под субтитры шага 2), список треков, нативные плееры.
- **Фронтенд — только удобная обёртка над API, не более.** В нейросетевых экспериментах не тратить время на дизайн, стили, анимации, сложные компоненты и полировку: владельцу нужно лишь удобно загрузить трек, увидеть статус, послушать/скачать оригинал и вокал и переключать треки. Делать максимально просто и понятно, чтобы легко ориентироваться в проекте. Главное — бэкенд, качество и скорость.
- API: `GET /api/health`, `GET/POST /api/tracks`, `GET/DELETE /api/tracks/{id}`, `POST /api/tracks/{id}/retry`, `GET/HEAD /api/tracks/{id}/audio/original[?download=1]`, `GET/HEAD /api/tracks/{id}/audio/vocal[?download=1]`; аудио — с поддержкой `Range`/`HEAD`.
- `/api/health` сейчас возвращает `engine` (`name="numpy-dsp"`, `device="CPU"`, `algorithm`, `version`) и `algorithm` (`id="center_harmonic"`, `name`, `summary`). Если эксперимент меняет движок — обнови `describe_engine()` и ожидания в `backend/tests/test_api.py`.
- Аудио пользователя и результаты лежат в volume (`LAB_DATA_DIR=/app/data`, по умолчанию `vocal-lab-data-v2`), БД — `lab-v2.sqlite3`. Модели и веса — тоже в volume (например, `/app/data/models`), **не в git и не в образе**, если эксперимент не требует иного (тогда обоснуй в документации ветки).
- Не коммитить: `node_modules/`, `frontend/dist/`, `data/`, аудио, веса (`*.ckpt`, `*.onnx`, `*.pth`, `*.safetensors` и т. п.), логи, `.env`, токены. См. `.gitignore`.

## 4. Окружение и команды

Стенд: macOS arm64 (Apple M1, 8 ядер, 8 ГБ), Docker Desktop 29.x, Linux-контейнеры arm64, 8 vCPU, 4 ГБ RAM, только CPU. Локально: Python 3.9.6 (без pytest; NumPy 2.0.2), Node 24.18, ffmpeg/ffprobe в `/opt/homebrew/bin`. Живой контейнер `vocal-lab` на `http://127.0.0.1:8000`, volume `vocal-lab-data-v2` (сейчас там один трек «Imagine Dragons - Demons»).

```bash
cd /Users/pavel/Desktop/music-to-text

# сборка и запуск
docker build -t vocal-lab:latest .
docker rm -f vocal-lab
docker run -d --name vocal-lab -p 8000:8000 \
  -e LAB_MAX_UPLOAD_MB=200 -v vocal-lab-data-v2:/app/data \
  --restart unless-stopped vocal-lab:latest

# проверка
curl -s http://127.0.0.1:8000/api/health
python3 scripts/smoke.py "/tmp/demo_mardy20s.flac"

# тесты (pytest только внутри образа; 57 passed на main; 55 passed + 1 skipped в exp/neural-mdxnet-onnx)
docker run --rm --entrypoint sh \
  -v "$PWD/backend/tests:/app/backend/tests:ro" \
  -v "$PWD/backend/pytest.ini:/app/backend/pytest.ini:ro" \
  vocal-lab:latest -c "pip install -q 'pytest>=8.3,<10' 'httpx>=0.27,<1' >/dev/null 2>&1; cd /app/backend && pytest -p no:cacheprovider --tb=short -q"
```

Полезные временные материалы в `/tmp` (не в репозитории, могут исчезнуть после перезагрузки):
- демо-треки: `demo_mardy20s.flac`, `demo_fallen.mp3`, `demo_mardy4min.flac`, `Imagine Dragons - Demons.mp3`;
- стенд и скрипты: `exp_v3.py`, `art_metrics.py`, `grid7.py`–`grid10.py`, `lowcut_eval.py`, `yin2.py`, `final_render.py`;
- исходник `python-audio-separator` версии 0.49.2: `/tmp/audio-separator-src`.
Если эксперименту нужен воспроизводимый стенд — добавь скрипт в `scripts/` или `bench/` своей ветки и закоммить (без аудио и весов).

## 5. Что уже было с нейросетями (не повторять ошибки вслепую)

Подробно — в [`docs/neural.md`](docs/neural.md) (там же правила нейро-экспериментов и порядок перебора моделей от лёгких к тяжёлым). Кратко:
- В v1 использовался `audio-separator[cpu]==0.49.2` (PyTorch, CPU) с двумя моделями: **BS-RoFormer ViperX 1297** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt` + yaml, 639 МБ, SDR 11,77 дБ) и **MDX23C InstVoc HQ 8K FFT** (`MDX23C-8KFFT-InstVoc_HQ.ckpt` + `model_2_stem_full_band_8k.yaml`, 448 МБ, SDR 10,56 дБ).
- На этом же CPU-стенде 20-секундный фрагмент обрабатывался **670 с (11:10)** и **832 с (13:52)** соответственно; загрузка/инициализация — ~165/153 с. Выход был FLAC, в UI были вкладки двух моделей, в API — `/api/models`.
- Нейросетевой код, `catalog.py`, `/api/models` и старый volume `vocal-lab-data` с весами (~1,09 ГБ) удалены при переходе на DSP; веса нужно будет скачать заново.
- Вывод: для эксперимента с нейросетями на CPU критичны не только SDR, но и время, RAM и размер; квантованные/лёгкие варианты (ONNX int8/uint8, 1-stem, MDX-Net, Mel-RoFormer) стоит проверять именно на нашем стенде, а не по карточкам.

## 6. Ожидания от экспериментальной ветки

1. Гипотеза и модель зафиксированы в документации ветки (имя, файл, размер, версия, лицензия/условия использования весов, откуда скачано).
2. Сервис собирается и проходит тесты; API/UI остаются рабочими (или изменения явно описаны и покрыты тестами).
3. Замеры: 20-секундный фрагмент и 4-минутный трек (время, ×RTF, пик RSS), размер образа, размер и загрузка модели, качество на 5 треках стенда + синтетике + субъективное прослушивание.
4. Обновлены README/AGENTS.md ветки; в git нет весов, аудио, логов и секретов.
5. Ветка запушена как `exp/<имя>`; **не сливать** её в `main` и в другие ветки.
