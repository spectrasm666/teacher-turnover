"""Check reported metrics against aggregate confusion matrices without reading person records."""
from pathlib import Path
import csv,json,math,hashlib

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/main_experiment'
def read_csv(name,key):
    with (RESULTS/name).open() as f:return {r[key]:r for r in csv.DictReader(f)}
metrics=read_csv('models_test.csv','algorithm')
counts=read_csv('confusion_counts.csv','algorithm')
audit=json.loads((RESULTS/'data_audit.json').read_text())
selection=json.loads((RESULTS/'selection.json').read_text())
assert selection['selected_before_test'] in counts
required={'KNN','Decision Tree','Logistic Regression','SVM','Random Forest','AdaBoost','Stacking'}
assert required.issubset(metrics.keys())

for name,c in counts.items():
    tn,fp,fn,tp=(int(c[k]) for k in ['TN','FP','FN','TP'])
    total=tn+fp+fn+tp
    assert total==audit['test_n']
    assert tp+fn==audit['test_out']
    expected={
        'accuracy':(tn+tp)/total,
        'precision':tp/(tp+fp) if tp+fp else 0,
        'recall':tp/(tp+fn),
        'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
        'F2':5*tp/(5*tp+4*fn+fp) if 5*tp+4*fn+fp else 0,
        'balanced_accuracy':.5*(tp/(tp+fn)+tn/(tn+fp))}
    for field,value in expected.items():
        assert math.isclose(float(metrics[name][field]),value,abs_tol=1e-10),(name,field)
    assert int(metrics[name]['predicted_out'])==tp+fp
    assert 0<=float(metrics[name]['ROC_AUC'])<=1

assert math.isclose(float(metrics['Dummy majority']['accuracy']),
    1-audit['test_out']/audit['test_n'],abs_tol=1e-10)
assert float(metrics['Dummy majority']['recall'])==0
manifest=json.loads((RESULTS/'source_manifest.json').read_text())
checked=0
for filename,info in manifest.items():
    path=ROOT/'data/raw'/filename
    if path.exists():
        assert path.stat().st_size==info['bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
        checked+=1

print(f'OK: проверены {len(counts)} матриц и все связанные метрики.')
print(f'OK: тест {audit["test_n"]}, положительный класс {audit["test_out"]}.')
print(f'OK: предварительный выбор — {selection["selected_before_test"]}.')
print(f'Исходники по SHA-256: проверено {checked} из {len(manifest)} файлов.')
