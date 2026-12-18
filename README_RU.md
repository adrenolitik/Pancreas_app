# Pancreas_app

Интерактивная программа для **поджелудочной железы**, построенная на
многоагентном фреймворке [mAIstro](https://github.com/eltzanis/mAIstro)
(извлечение радиомических признаков, разведочный анализ данных) и данных
поджелудочной железы из атласа
[Radiomics Atlas (RADAPT)](https://github.com/adrenolitik/Radiomics-Atlas)
(здоровые контроли).

Английская версия: [README.md](README.md)

## Возможности

- **EDA атласа** — загрузка радиомических признаков поджелудочной
  (`pancreas.xlsx`, NC/PVP): сводная статистика, гистограммы, PCA,
  кластеризация KMeans.
- **Извлечение признаков** — загрузка КТ-изображения и маски поджелудочной
  (NIfTI), извлечение радиомических признаков с помощью PyRadiomics,
  выгрузка в CSV.
- **Сравнение NC vs PVP** — сравнение распределений признаков для
  неконтрастных и контрастно-усиленных сканов.
- **Модель (ML)** — обучение Random Forest (классификация пола или
  регрессия возраста) на признаках атласа, объединённых с метаданными
  пациентов; вывод метрик и важности признаков.
- **i18n** — интерфейс на русском или английском через `PANCREAS_LANG`
  (ru/en).
- **Кэширование** — файлы Excel атласа кэшируются в памяти после первой
  загрузки.

## Требования

- Python 3.10+
- Зависимости в `requirements.txt`

## Настройка

Переменные окружения (все необязательны):

- `PANCREAS_DATA_DIR` — каталог с файлами данных атласа
  (`contrast-enhanced/.../pancreas.xlsx` и
  `non-contrast-enhanced/.../pancreas.xlsx`). По умолчанию — каталог
  программы.
- `PANCREAS_LANG` — язык интерфейса: `ru` (по умолчанию) или `en`.
- `PANCREAS_PORT` (или `PORT`) — порт сервера. По умолчанию `7860`.

Если файлы данных отсутствуют, программа выводит понятное сообщение с
перечнем ожидаемых путей.

## Установка

```bash
git clone https://github.com/adrenolitik/Pancreas_app.git
cd Pancreas_app
pip install -r requirements.txt
```

Поместите файлы данных поджелудочной из Radiomics-Atlas в ожидаемые пути:

```
contrast-enhanced/parenchymal-organs/pancreas.xlsx
non-contrast-enhanced/parenchymal-organs/pancreas.xlsx
Patient level data.xlsx
```

(Или скачайте их из репозитория Radiomics-Atlas.)

## Запуск

```bash
python pancreas_app.py
```

Затем откройте указанный в консоли URL в браузере.

## Лицензия

Apache 2.0 (программа). Данные Radiomics Atlas распространяются под
CC-BY-NC-ND 4.0.
