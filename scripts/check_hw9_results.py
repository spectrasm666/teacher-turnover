"""Проверка согласованности сохранённых результатов ДЗ 9, без обучения моделей."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/homework09_part1'

def read(name):
    with (OUT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))

def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10), (a, b)

models = {'Logistic Regression', 'Random Forest', 'Stacking'}
metrics = read('metrics_test.csv')
matrices = read('confusion_counts.csv')
assert len(metrics) == len(matrices) == 6
audit = json.loads((OUT / 'data_audit.json').read_text())
for row in matrices:
    tn, fp, fn, tp = (int(row[k]) for k in ['TN', 'FP', 'FN', 'TP'])
    assert tn+fp+fn+tp == audit['test_n'] == 17799
    assert fn+tp == audit['test_out'] == 2133
    assert 0 < tp+fp < audit['test_n']
    target = next(m for m in metrics if (m['model'], m['stage']) == (row['model'], row['stage']))
    for metric, value in {
        'accuracy': (tn+tp)/(tn+fp+fn+tp),
        'balanced_accuracy': (tp/(tp+fn)+tn/(tn+fp))/2,
        'precision': tp/(tp+fp), 'recall': tp/(tp+fn),
        'F1': 2*tp/(2*tp+fp+fn), 'F2': 5*tp/(5*tp+fp+4*fn),
        'predicted_out': tp+fp,
    }.items():
        close(target[metric], value)
    assert 0 <= float(target['ROC_AUC']) <= 1

folds = read('cv_folds.csv')
summaries = read('cv_summary.csv')
assert len(folds) == 30 and len(summaries) == 6
metric_names = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'F1', 'F2', 'ROC_AUC']
for summary in summaries:
    group = [r for r in folds if (r['model'], r['stage']) == (summary['model'], summary['stage'])]
    assert {int(r['fold']) for r in group} == {1, 2, 3, 4, 5}
    for metric in metric_names:
        values = [float(r[metric]) for r in group]
        assert all(0 <= v <= 1 for v in values)
        close(summary[metric+'_mean'], statistics.mean(values))
        close(summary[metric+'_std'], statistics.stdev(values))

parameters = json.loads((OUT / 'best_parameters.json').read_text())
assert set(parameters) == models
for name in models:
    search = read(name.lower().replace(' ', '_')+'_search_cv.csv')
    best = max(search, key=lambda r: tuple(float(r['mean_test_'+m]) for m in ['balanced_accuracy', 'F2', 'accuracy']))
    after = next(s for s in summaries if s['model'] == name and s['stage'] == 'after')
    before = next(s for s in summaries if s['model'] == name and s['stage'] == 'before')
    close(after['balanced_accuracy_mean'], best['mean_test_balanced_accuracy'])
    assert float(after['balanced_accuracy_mean']) + 1e-10 >= float(before['balanced_accuracy_mean'])
    assert len(parameters[name]) >= 3
selection = json.loads((OUT / 'selection.json').read_text())
winner = max((r for r in summaries if r['stage'] == 'after'),
    key=lambda r: tuple(float(r[m+'_mean']) for m in ['balanced_accuracy', 'F2', 'accuracy']))
assert winner['model'] == selection['selected_by_cv']
assert selection['test_used_for_selection'] is False

# Исходные модели должны воспроизводить тестовые показатели ДЗ 8.
with (ROOT / 'results/main_experiment/models_test.csv').open(newline='') as stream:
    old = list(csv.DictReader(stream))
for row in metrics:
    if row['stage'] != 'before':
        continue
    other = next(r for r in old if r['algorithm'] == row['model'])
    for m in metric_names:
        close(row[m], other[m])

for filename, expected in json.loads((OUT / 'source_manifest.json').read_text()).items():
    path = ROOT / 'data/raw' / filename
    if path.exists():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256']

notebook = json.loads((ROOT / 'notebooks/homework/week09_part1.ipynb').read_text())
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        assert cell['execution_count'] is not None
        assert not any(o.get('output_type') == 'error' for o in cell.get('outputs', []))
print('OK: 3 модели, 30 оценок CV, 6 матриц, средние и отклонения, выбор по CV.')
print('OK: базовые модели воспроизвели ДЗ 8; исходные Excel сохранены без изменений.')
print('Выбрана модель:', selection['selected_by_cv'])
