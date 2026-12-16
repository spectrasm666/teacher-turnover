# Запуск исследования

Для сводного расчёта установите зависимости из requirements.txt и выполните [final.ipynb](../notebooks/final.ipynb) сверху вниз. Четыре таблицы нужны только для пересчёта. Последняя функция export_local создаёт таблицу и модель в отдельной папке. Это новая экспериментальная модель. Храните её отдельно от поставляемой через LMS модели, для которой зафиксирован контрольный прогноз. [Сравнение версий](../results/recheck/README.md). Для приложения используйте [отдельное окружение](../app/README.md).

## Окружение

Проверенная версия Python — 3.12. Команды выполняются из корня проекта:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name teacher-turnover --display-name "Teacher turnover"
```

Откройте ноутбук в VS Code с расширением Jupyter или в JupyterLab.
Выберите ядро `Teacher turnover` и выполните ячейки сверху вниз.
Сохранённые результаты можно просматривать на GitHub без запуска.

## Данные

Поместите четыре Excel в `data/raw/`: `Педагоги.xlsx`, `Образование.xlsx`,
`ПК-ПП.xlsx`, `Школы.xlsx`. В первых трёх нужны листы `2022`, `2023`, `2024`.
Ноутбуки самостоятельно находят корень проекта по этой папке.

## Основные расчёты

| Этап | Ноутбук | Результаты |
| --- | --- | --- |
| Сравнение алгоритмов | [main_experiment.ipynb](../notebooks/research/main_experiment.ipynb) | [main_experiment](../results/main_experiment/) |
| Подбор трёх моделей | [week09_part1.ipynb](../notebooks/homework/week09_part1.ipynb) | [homework09_part1](../results/homework09_part1/) |
| Обогащение признаков образования | [week11_education_enrichment.ipynb](../notebooks/homework/week11_education_enrichment.ipynb) | [homework11](../results/homework11/RESULTS.md) |
| Эксперимент со школьными признаками | [tree_schools_gs_rs.ipynb](../notebooks/experiments/tree_schools_gs_rs.ipynb) | [tree_schools](../results/tree_schools/) |

Набор школьных признаков в отдельном эксперименте отличается от основного анализа.
Его показатели рассматриваются отдельно. Исходные учебные ноутбуки содержат прежние
пути к данным; для повторения текущих расчётов используйте таблицу выше.

## Проверка результатов

```bash
python scripts/check_results.py
python scripts/check_hw9_results.py
```

Проверки сопоставляют метрики с матрицами ошибок, оценки по фолдам и выбранные
параметры. Если исходные Excel доступны, дополнительно проверяются их контрольные суммы.
