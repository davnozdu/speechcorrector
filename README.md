# speechcorrector

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Лёгкая локальная ONNX-модель для постобработки русской диктовки после ASR (например, **GigaAM v3** в [LLM-dict](https://github.com/davnozdu/LLM-dict)).

Основана на [`ai-forever/sage-fredt5-distilled-95m`](https://huggingface.co/ai-forever/sage-fredt5-distilled-95m) (95M параметров), дообучена на коротких русских отрывках и современных фразах диктовки, экспортирована в **ONNX** (веса трансформера INT8, выходной `lm_head` в FP32).

## Готовая ONNX-модель

Веса модели опубликованы на Hugging Face:
👉 **[`davnozdubv/sage-ru-dictation-onnx`](https://huggingface.co/davnozdubv/sage-ru-dictation-onnx)**

| Файл | Размер | Назначение |
| :--- | :--- | :--- |
| `encoder_model.int8.onnx` | 43 МБ | Энкодер T5 (INT8) |
| `decoder_model.int8.onnx` | 148 МБ | Декодер T5 (INT8 + `lm_head` FP32) |
| `tokenizer.json` | 5 МБ | Fast BPE-токенизатор (совместим с Rust `tokenizers`) |

## Что умеет
* Расставляет знаки препинания (`. , ? ! — :`) и заглавные буквы.
* Различает **прямые вопросы (`?`)** и **косвенные вопросы / просьбы (`.`)** (10/10 на контрольном тесте).
* Исправляет опечатки, фонетические ошибки распознавания речи, повторы слов и неправильные русские окончания (падежи, род, число, глаголы).
* Переводит кириллическую транслитерацию IT/AI-брендов в правильный английский вид (`дипсик 4 1 флэш` → `DeepSeek 4.1 Flash`, `гитхаб` → `GitHub`, `гугл колаб` → `Google Colab`, `оннкс рантайм` → `ONNX Runtime`, `пайторч` → `PyTorch`, `апи` → `API` и др.).
* Не портит уже корректно оформленный текст.

## Производительность (Apple M2 Pro, CPU / ONNX Runtime)
* **Загрузка модели:** ~350 мс
* **Средняя задержка на фразу:** **~96 мс** (47–149 мс)

## Структура репозитория
* `build_dataset.py` — нарезка `.epub` на короткие русские отрывки (1–3 предложения) и генерация искажений в стиле GigaAM.
* `generate_dictation_synth.py` — генератор современных пар диктовки (опечатки, окончания, списки, косвенные/прямые вопросы, IT-бренды, самоисправления).
* `colab_benchmark_and_train.py` — бенчмарк (CER, WER, Punctuation F1, Exact Match) и обучение на GPU.
* `run_stage3_colab.py` — единый пайплайн совместного дообучения и экспорта в ONNX (INT8 + `lm_head` FP32).
* `test_local_onnx.py` — локальный тест и замер скорости ONNX-модели.
* `generate_synth_v2.py` — генератор v2: 150 тыс. разнообразных пар, ошибки окончаний через pymorphy3, единое правило для «?» и «.».
* `pipeline_v2.py` — данные, замер «до», обучение, экспорт ONNX, замер «после» и отчёт.
* `colab_run.py` — запуск `pipeline_v2.py` одной командой через Colab CLI.
* `sc_eval.py` — метрики и ONNX-инференс для замеров.
* `eval/` — отложенный тест, написанный вручную.

## v2: больше данных и честный замер «до / после»

Новый пайплайн (`pipeline_v2.py`) делает всё за один запуск на GPU в Colab:

1. Генерирует **150 000** синтетических пар (`generate_synth_v2.py`) и добавляет **150 000** коротких отрывков из русской Википедии (и твои книги, если передать их файл).
2. Меряет **текущую опубликованную ONNX-модель** на отложенном тесте ([`eval/heldout_test.jsonl`](eval/heldout_test.jsonl), 208 фраз, написаны вручную, в обучение не попадают).
3. Дообучает `ai-forever/sage-fredt5-distilled-95m`, выбирая лучшую эпоху по отдельной dev-выборке.
4. Экспортирует модель в ONNX **с тем же интерфейсом и именами файлов**, что сейчас (INT8, `lm_head` в FP32), сверяет ONNX с PyTorch и меряет новую модель на том же тесте тем же кодом.
5. Пишет отчёт `results/report.md` с таблицей «до / после» по метрикам и категориям, примерами «стало правильно / стало неправильно» и упаковывает всё в `results.tar.gz`.

### Запуск через Colab CLI

Один раз поставить CLI ([google-colab-cli](https://github.com/googlecolab/google-colab-cli)):

```bash
uv tool install google-colab-cli    # или: pip install google-colab-cli
```

Запуск (из папки репозитория, на ветке `v2-synth-pipeline` или после её слияния):

```bash
colab run --gpu L4 --keep -s speech --timeout 0 colab_run.py
colab download -s speech /content/sc_run/results.tar.gz results.tar.gz
colab stop -s speech
```

* `--keep` нужен, чтобы машина не удалилась сразу после конца и можно было скачать результаты. **Не забудь `colab stop`**, иначе сессия продолжит расходовать лимит.
* `--timeout 0` отключает обрыв по тишине (по умолчанию Colab CLI ждёт вывод не дольше 30 с). Скрипт и так печатает строку каждые 20 с.
* Параметры пайплайна передаются после имени файла: `colab run --gpu L4 --keep -s speech --timeout 0 colab_run.py --epochs 4 --n-synth 200000`.
* Только замер текущей модели, без обучения: `... colab_run.py --skip-train`.

С твоими книгами (`data/train.jsonl` из `build_dataset.py`) — сначала создать сессию и загрузить файл:

```bash
colab new -s speech --gpu L4
colab upload -s speech data/train.jsonl /content/books_train.jsonl
colab exec -s speech --timeout 0 --env SC_BOOKS=/content/books_train.jsonl -f colab_run.py
colab download -s speech /content/sc_run/results.tar.gz results.tar.gz
colab stop -s speech
```

В архиве `results.tar.gz`:
* `results/report.md` — таблица «до / после» и примеры;
* `results/sage_ru_corrector_int8/` — готовая модель (`encoder_model.int8.onnx`, `decoder_model.int8.onnx`, `tokenizer.json`, `config.json`, `ru_lemmas.fst`), можно подложить в LLM-dict вместо текущей;
* `results/test_predictions.jsonl` — ответы старой и новой модели на каждую фразу теста.

Новую модель на Hugging Face пайплайн **не выкладывает**: это решение за тобой (`upload_to_hf.py`).

### Метрики

Кроме прежних (точное совпадение, CER, WER, пунктуация F1) считаются:
* **пунктуация F1 по месту** — знак засчитывается, только если стоит после того же слова (старая метрика считала совпадение набора знаков без учёта места);
* **ошибки в словах** — WER без пунктуации и регистра, отдельно показывает исправление опечаток и окончаний;
* **регистр** — доля слов с правильной заглавной или строчной буквой;
* **порча правильного текста** — сколько уже правильных фраз модель испортила;
* **CER без учёта ё**.

Замер любой ONNX-модели на тесте: `python3 sc_eval.py --onnx-dir путь/к/модели --data eval/heldout_test.jsonl`.

## Быстрый локальный тест

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python onnxruntime tokenizers numpy
.venv/bin/python test_local_onnx.py
```

## Лицензия
Базовая модель `ai-forever/sage-fredt5-distilled-95m` распространяется под лицензией MIT. Скрипты в этом репозитории также распространяются под лицензией MIT.

## Поддержать проект

Проект делается в свободное время и бесплатно. Если он сэкономил вам время — можно отблагодарить:

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Спонсорство по желанию: код и релизы остаются открытыми для всех.
