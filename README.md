# Ранжирование объявлений в поиске

RuBERT сравнивает запрос с заголовком объявления. На порядок объявлений в поиске также влияют цена и история показов.

## Установка

Положите ZIP от организаторов рядом с `run.py` и откройте терминал в этой папке. Архив распаковывать не нужно. При первом запуске скрипт скачает RuBERT с Hugging Face.

Нужен Python 3.13. Команды ниже рассчитаны на видеокарту NVIDIA с CUDA 12.8.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Без видеокарты замените `cu128` на `cpu` в первой команде и добавьте `--cpu` при запуске `run.py`.

## Как получить прогноз

Готовые веса уже есть в `models/`.

```bash
python run.py "DS Bootcamp Classic ML + LLM 27w1.zip"
```

Чтобы сначала обучить модели заново, добавьте `--train`.

```bash
python run.py "DS Bootcamp Classic ML + LLM 27w1.zip" --train
```

## Файлы с прогнозом

В папке `outputs/RuBERT-Plus/` появятся `submission.csv` с оценками всех объявлений и `submission-top10.txt` с упакованными результатами по каждой выдаче.

Перед повторным запуском перенесите оба файла, иначе скрипт остановится.
