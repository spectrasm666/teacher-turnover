# Результаты исследования

[Новые проверки и важность признаков](final/README.md) · [Итоговая таблица](final/comparison.csv)

## Основные эксперименты

| Эксперимент | Выводы | Таблицы |
| --- | --- | --- |
| Подбор трёх моделей | [Обзор результатов](homework09_part1/RESULTS.md) | [Тестовые метрики](homework09_part1/metrics_test.csv), [кросс-валидация](homework09_part1/cv_summary.csv) |
| Обогащение признаков образования | [Обзор результатов](homework11/RESULTS.md) | [Тестовые метрики](homework11/test_metrics.csv), [кросс-валидация](homework11/cv_summary.csv) |
| Сравнение алгоритмов | [Обзор результатов](main_experiment/RESULTS.md) | [Метрики](main_experiment/models_test.csv), [важности признаков](main_experiment/feature_importance.csv) |
| Школьные признаки и дерево | [Обзор результатов](tree_schools/RESULTS.md) | [Метрики](tree_schools/metrics_test.csv), [параметры](tree_schools/best_parameters.json) |

## Графики подбора моделей

[Матрицы ошибок](homework09_part1/confusion_matrices.png) ·
[ROC-кривые](homework09_part1/roc_curves.png) ·
[Оценки по фолдам](homework09_part1/cv_distributions.png) ·
[До и после настройки](homework09_part1/before_after_test.png)

В папках экспериментов также сохранены параметры поиска, контрольные суммы
источников и версии библиотек. Результаты со школьными признаками относятся
к отдельному набору данных и не объединяются с основным сравнением.
