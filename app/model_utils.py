"""Подготовка входа и расчёт прогноза по соглашению с координатором.

Форма принимает обычные числа. log1p применяется ровно один раз к числу
предметов, числу программ и суммарным часам (как в feature_schema.json).
"""
import math
import json
from pathlib import Path
SCHEMA = json.loads(Path(__file__).with_name('schema.json').read_text(encoding='utf-8'))

import pandas as pd

MODEL_FEATURES = [
    'age', 'experience_ped', 'log_n_subjects', 'experience_other',
    'years_since_category', 'log_n_programs', 'log_total_hours',
    'min_parallel', 'max_parallel', 'n_parallels', 'qualification_rank',
    'sex', 'class_manager', 'has_degree', 'category_recorded',
    'category_date_missing', 'has_education_record', 'has_course_record',
    'has_pp', 'position_group', 'speciality', 'education_level',
]

LOG1P_SOURCES = {
    'log_n_subjects': 'n_subjects',
    'log_n_programs': 'n_programs',
    'log_total_hours': 'total_hours',
}

INT_FIELDS = [
    'age', 'experience_ped', 'experience_other', 'years_since_category',
    'min_parallel', 'max_parallel', 'n_parallels', 'qualification_rank',
    'n_subjects', 'n_programs', 'total_hours',
]
BINARY_FIELDS = [
    'sex', 'class_manager', 'has_degree', 'category_recorded',
    'category_date_missing', 'has_education_record', 'has_course_record',
    'has_pp',
]
TEXT_FIELDS = ['position_group', 'speciality', 'education_level']


def validate_profile(profile):
    """Возвращает список понятных ошибок ввода (пустой список — всё верно)."""
    errors = []
    for field in INT_FIELDS:
        value = profile.get(field)
        if value is None:
            errors.append(f'Не заполнено поле «{field}».')
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f'Поле «{field}» должно быть числом.')
            continue
        if not math.isfinite(value):
            errors.append(f'Поле «{field}» должно быть конечным числом.')
            continue
        if abs(value - round(value)) > 1e-9:
            errors.append(f'Поле «{field}» должно быть целым числом.')
            continue
        if value < 0:
            errors.append(f'Поле «{field}» не может быть отрицательным.')
    if errors:
        return errors

    for k, (lo, hi) in SCHEMA['bounds_2022'].items():
        if not lo <= profile[k] <= hi:
            errors.append(f'{k} вне диапазона обучения {lo}–{hi}.')
    for k, values in SCHEMA['categories'].items():
        if profile.get(k) not in values:
            errors.append(f'Выберите известное значение для {k}.')
    span = profile['max_parallel'] - profile['min_parallel'] + 1
    if not (min(2, span) <= profile['n_parallels'] <= span):
        errors.append('Проверьте число параллелей между младшим и старшим классом.')
    if profile['n_programs'] > profile['total_hours']:
        errors.append('На каждую программу нужен хотя бы один час.')
    if bool(profile['qualification_rank']) != bool(profile['category_recorded']):
        errors.append('Проверьте наличие категории.')
    years = profile['years_since_category']
    if not profile['category_recorded'] or profile['category_date_missing']:
        if years != 0:
            errors.append('Если категории или её даты нет, укажите 0 лет с даты категории.')
        if not profile['category_recorded'] and not profile['category_date_missing']:
            errors.append('Без категории отметьте отсутствие даты её присвоения.')
    elif years > profile['experience_ped'] or years > profile['age'] - 14:
        errors.append('Дата получения категории не согласуется с возрастом или педагогическим стажем.')
    if profile['experience_ped'] + profile['experience_other'] > profile['age'] - 14:
        errors.append('Проверьте общий стаж с учётом возраста.')
    if profile['min_parallel'] > profile['max_parallel']:
        errors.append('Минимум параллелей не может быть больше максимума.')
    if profile['n_subjects'] < 1:
        errors.append('Число предметов должно быть не меньше 1.')
    if profile['n_programs'] == 0:
        if profile['total_hours'] != 0:
            errors.append('При нуле программ суммарные часы должны быть равны 0.')
        if profile['has_course_record']:
            errors.append('При нуле программ не может быть записи о ПК/ПП.')
        if profile['has_pp']:
            errors.append('При нуле программ не может быть профессиональной переподготовки.')
    elif profile['total_hours'] == 0:
        errors.append('Если есть программы ПК/ПП, суммарные часы должны быть больше 0.')
    if profile['n_programs'] > 0 and not profile['has_course_record']:
        errors.append('Если есть программы ПК/ПП, должна быть запись о ПК/ПП.')

    for field in BINARY_FIELDS:
        value = profile.get(field)
        if isinstance(value, bool):
            continue
        if value not in (0, 1):
            errors.append(f'Поле «{field}» должно быть 0 или 1.')
    for field in TEXT_FIELDS:
        value = profile.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'Заполните текстовое поле «{field}».')
    return errors


def build_model_row(profile):
    """Собирает одну строку признаков в порядке MODEL_FEATURES."""
    row = {}
    for name in MODEL_FEATURES:
        if name == 'years_since_category' and profile['category_date_missing']:
            row[name] = float('nan')
        elif name in LOG1P_SOURCES:
            raw = float(profile[LOG1P_SOURCES[name]])
            row[name] = math.log1p(raw)
        elif name in BINARY_FIELDS:
            row[name] = int(bool(profile[name]))
        elif name in INT_FIELDS:
            row[name] = int(profile[name])
        else:
            row[name] = str(profile[name]).strip()
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def check_model_features(model):
    names = getattr(model, 'feature_names_in_', None)
    if names is None:
        return None
    names = list(names)
    if set(names) != set(MODEL_FEATURES) or len(names) != len(MODEL_FEATURES):
        missing = sorted(set(MODEL_FEATURES) - set(names))
        extra = sorted(set(names) - set(MODEL_FEATURES))
        return f'Модель ожидает другой набор признаков. Не хватает: {missing}; лишние: {extra}.'
    return None


def predict_absence_score(model, profile):
    """Возвращает (оценка 0..1, класс 0/1, порог 0.5)."""
    errors = validate_profile(profile)
    if errors:
        raise ValueError('; '.join(errors))
    feature_error = check_model_features(model)
    if feature_error:
        raise ValueError(feature_error)
    row = build_model_row(profile)
    names = getattr(model, 'feature_names_in_', None)
    if names is not None:
        row = row.loc[:, list(names)]
    proba = model.predict_proba(row)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f'В модели нет класса 1, есть только {classes}.')
    score = float(proba[0, classes.index(1)])
    threshold = 0.5
    return score, int(score >= threshold), threshold
