"""Локальная проверка безопасного примера, формы и загрузки модели.

Запуск из корня проекта: python app/verify.py
Не требует Streamlit и не обращается к сети.
"""
import math
import sys
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from model_utils import (MODEL_FEATURES, build_model_row, predict_absence_score,
                         validate_profile)


def example_profile():
    ex = pd.read_csv(APP_DIR / 'example.csv').iloc[0].to_dict()
    return {
        'age': int(round(ex['age'])),
        'experience_ped': int(round(ex['experience_ped'])),
        'n_subjects': int(round(math.expm1(ex['log_n_subjects']))),
        'experience_other': int(round(ex['experience_other'])),
        'years_since_category': int(round(ex['years_since_category'])),
        'n_programs': int(round(math.expm1(ex['log_n_programs']))),
        'total_hours': int(round(math.expm1(ex['log_total_hours']))),
        'min_parallel': int(round(ex['min_parallel'])),
        'max_parallel': int(round(ex['max_parallel'])),
        'n_parallels': int(round(ex['n_parallels'])),
        'qualification_rank': int(round(ex['qualification_rank'])),
        'sex': int(round(ex['sex'])),
        'class_manager': bool(ex['class_manager']),
        'has_degree': bool(ex['has_degree']),
        'category_recorded': bool(ex['category_recorded']),
        'category_date_missing': bool(ex['category_date_missing']),
        'has_education_record': bool(ex['has_education_record']),
        'has_course_record': bool(ex['has_course_record']),
        'has_pp': bool(ex['has_pp']),
        'position_group': str(ex['position_group']),
        'speciality': str(ex['speciality']),
        'education_level': str(ex['education_level']),
    }


def main():
    example = pd.read_csv(APP_DIR / 'example.csv')
    assert list(example.columns) and set(example.columns) == set(MODEL_FEATURES), \
        'Набор полей example.csv не совпадает со схемой 22 признаков.'
    profile = example_profile()
    assert validate_profile(profile) == [], validate_profile(profile)
    row = build_model_row(profile)
    assert list(row.columns) == MODEL_FEATURES
    for col in ['log_n_subjects', 'log_n_programs', 'log_total_hours']:
        assert abs(float(row[col].iloc[0]) - float(example[col].iloc[0])) < 1e-12, col

    bad_cases = {
        'отрицательный возраст': {**profile, 'age': -1},
        'нулевые программы с часами': {**profile, 'n_programs': 0},
        'минимум параллелей больше максимума': {**profile, 'min_parallel': 9,
                                                'max_parallel': 7},
        'пустая специальность': {**profile, 'speciality': '  '},
    }
    for name, bad in bad_cases.items():
        assert validate_profile(bad), f'Не отклонено: {name}'

    model_path = ROOT / 'models' / 'stacking.joblib'
    if not model_path.is_file():
        raise FileNotFoundError('Для полной проверки требуется models/stacking.joblib из архива LMS.')
    if not (APP_DIR / 'data/features.csv').is_file():
        raise FileNotFoundError('Для полной проверки требуется app/data/features.csv из архива LMS.')
    import joblib
    model = joblib.load(model_path)
    control = model.predict_proba(example.loc[:, model.feature_names_in_])[0,
              list(model.classes_).index(1)]
    score, predicted, threshold = predict_absence_score(model, profile)
    print(f'Контроль: {control:.6f}, через форму: {score:.6f}, '
          f'класс: {predicted}, порог: {threshold:.2f}')
    assert abs(control - score) < 1e-12, 'Оценка формы не совпала с контрольной.'
    if (not math.isclose(score, 0.588546, rel_tol=0, abs_tol=0.0000005)
            or predicted != 1 or threshold != 0.5):
        raise ValueError(f'Ожидалось 0.588546, класс 1 и порог 0.50. Получена оценка {score:.8f}. Проверьте версию модели.')
    print('OK: прогноз совпадает с эталоном архивной модели.')


    # Проверяем также оба перехода в таблице для аналитики.
    data = pd.read_csv(APP_DIR / 'data/features.csv')
    assert len(data)==53999 and not data.duplicated(['year','id']).any()
    for year,n,absent in [(2022,17832,2469),(2023,17799,2133)]:
        subset=data[data.year==year]
        present=subset.id.isin(data.loc[data.year==year+1,'id'])
        assert len(subset)==n and (~present).sum()==absent
        assert (present==subset.status.eq('Есть в следующем году')).all()
    assert data.loc[data.year==2024,'status'].eq('Нет данных').all()
    for change in [dict(age=19,experience_ped=1,experience_other=0,years_since_category=16),
                   dict(years_since_category=11),dict(category_date_missing=True),dict(speciality='учитель'),dict(qualification_rank=10),dict(n_parallels=9),
                   dict(max_parallel=50),dict(n_programs=10,total_hours=1)]:
        assert validate_profile({**example_profile(),**change})
    print('OK: 53 999 профилей, статусы обоих переходов и ограничения формы.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Запускайте проверку без параметра -O.')
    main()
