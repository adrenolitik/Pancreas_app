# Pancreas_app

Интерактивная программа для **поджелудочной железы**, построенная на
многоагентном фреймворке [mAIstro](https://github.com/eltzanis/mAIstro)
(извлечение радиомических признаков, разведочный анализ данных) и данных
поджелудочной железы из атласа
[Radiomics Atlas (RADAPT)](https://github.com/adrenolitik/Radiomics-Atlas)
(здоровые контроли).

## Возможности

- **EDA атласа** — загрузка радиомических признаков поджелудочной
  (`pancreas.xlsx`, NC/PVP): сводная статистика, гистограммы, PCA,
  кластеризация KMeans.
- **Извлечение признаков** — загрузка КТ-изображения и маски поджелудочной
  (NIfTI), извлечение радиомических признаков с помощью PyRadiomics,
  выгрузка в CSV.
- **Сравнение NC vs PVP** — сравнение распределений признаков для
  неконтрастных и контрастно-усиленных сканов.

## Требования

- Python 3.10+
- Зависимости в `requirements.txt`

## Настройка

Переменные окружения (все необязательны):

- `PANCREAS_DATA_DIR` — каталог с файлами данных атласа
  (`contrast-enhanced/.../pancreas.xlsx` и
  `non-contrast-enhanced/.../pancreas.xlsx`). По умолчанию — каталог
  программы.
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
