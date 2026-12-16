import math
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from charts import (experience_chart, school_summary, schools_chart,
                    status_chart, subjects_chart)
from model_utils import (SCHEMA, MODEL_FEATURES, predict_absence_score,
                         validate_profile)

st.set_page_config(page_title='Кадровая динамика школ', layout='wide')
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = Path(BASE).resolve().parent
MODEL_PATH = ROOT / 'models' / 'stacking.joblib'
EXAMPLE_PATH = Path(BASE) / 'example.csv'
SHAP_PATH = Path(BASE) / 'assets' / 'shap.png'


@st.cache_data
def load_features():
    return pd.read_csv(Path(BASE) / 'data' / 'features.csv', dtype={'id': str})


@st.cache_data
def load_example():
    return pd.read_csv(EXAMPLE_PATH).iloc[0].to_dict()


@st.cache_resource
def load_model(path_str):
    return joblib.load(path_str)


def example_profile():
    """Обычные значения формы, обратные к log1p-признакам тестового примера."""
    ex = load_example()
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


def novice_profile():
    """Второй вымышленный профиль для демонстрации формы."""
    return {
        'age': 24, 'experience_ped': 1, 'n_subjects': 4, 'experience_other': 0,
        'years_since_category': 0, 'n_programs': 1, 'total_hours': 36,
        'min_parallel': 5, 'max_parallel': 9, 'n_parallels': 4,
        'qualification_rank': 0, 'sex': 1, 'class_manager': False,
        'has_degree': False, 'category_recorded': False,
        'category_date_missing': True, 'has_education_record': True,
        'has_course_record': True, 'has_pp': False,
        'position_group': 'педагог', 'speciality': 'математики',
        'education_level': 'высшее',
    }


if not (Path(BASE) / 'data/features.csv').is_file():
    st.title('Кадровая динамика школ')
    st.info('Открытая версия показывает сохранённые результаты. Фильтры и расчёт по профилю доступны в полном архиве для LMS.')
    summary = pd.read_csv(ROOT / 'results/homework09_part1/confusion_counts.csv')
    row = summary[(summary.model == 'Stacking') & (summary.stage == 'after')].iloc[0]
    a,b,c = st.columns(3)
    a.metric('Профилей за 2023 год', int(row.TP + row.TN + row.FP + row.FN))
    b.metric('Выявлено отсутствий', f'{row.TP} из {row.TP + row.FN}')
    c.metric('Подтвердилось предупреждений', f'{row.TP / (row.TP + row.FP):.1%}')
    st.caption('Прогноз относится к отсутствию записи в 2024 году. Причина отсутствия неизвестна.')
    st.subheader('Сравнение моделей на тестовой выборке')
    metrics = pd.read_csv(ROOT / 'results/homework09_part1/metrics_test.csv')
    names = {'model':'Модель','balanced_accuracy':'Сбалансированная точность',
             'precision':'Точность предупреждений','recall':'Полнота','ROC_AUC':'ROC-AUC'}
    st.dataframe(metrics.loc[metrics.stage == 'after',list(names)].rename(columns=names).round(4), hide_index=True)
    st.image(str(SHAP_PATH), caption='Вклад признаков в прогноз на выборке')
    st.caption('Для полной версии нужны app/data/features.csv и models/stacking.joblib. См. app/README.md.')
    st.stop()
features = load_features()
st.sidebar.title('Кадровая динамика')
page = st.sidebar.radio('Раздел', ['Главная', 'Кадровая динамика', 'Учебная нагрузка',
                                  'Качество данных', 'Прогноз отсутствия'])
st.sidebar.caption('Срезы 2022–2024. Номера школ заменены условными кодами.')
if page == 'Главная':
    st.title('Кадровая динамика школ')
    st.write('Система поддержки принятия решений для сравнения школ и изучения нагрузки за 2022–2024 годы.')
    st.info('Для 2022 и 2023 годов проверяем присутствие в реестре следующего года. За 2024 год доступна только нагрузка.')
    col1, col2, col3 = st.columns(3)
    col1.metric('Педагогов за все годы', features['id'].nunique())
    col2.metric('Записей педагог — год', len(features))
    col3.metric('Школ в данных педагогов', features['school_num'].nunique())
    st.subheader('Что можно посмотреть')
    st.write('Кадровая динамика: переходы между годами и сравнение школ.')
    st.write('Учебная нагрузка: число предметов и его связь со стажем.')
    st.write('Прогноз отсутствия: оценка модели для введённого профиля педагога.')
    st.info('Отсутствие в следующей выгрузке не доказывает уход из профессии. '
            'Количество предметов не равно рабочим часам.')
    st.caption('Один неоднозначный профиль 2022 года исключён в исходном исследовании. '
               'У школ без справочных сведений округ указан как неизвестный.')


# Общие фильтры для двух аналитических страниц.
if page == 'Кадровая динамика' or page == 'Учебная нагрузка':
    if page == 'Кадровая динамика':
        years = [2022, 2023]
    else:
        years = [2022, 2023, 2024]
    year = st.sidebar.selectbox('Год наблюдения', years, index=len(years) - 1)
    districts = st.sidebar.multiselect('Округ', sorted(features['district'].unique(),
                                                       key=str))

    filtered = features[features['year'] == year].copy()
    if districts:
        filtered = filtered[filtered['district'].isin(districts)]
    schools = st.sidebar.multiselect('Школа', sorted(filtered['school_num'].unique(),
                                                      key=str))
    if schools:
        filtered = filtered[filtered['school_num'].isin(schools)]

    age_min = int(features['age'].min())
    age_max = int(features['age'].max())
    age = st.sidebar.slider('Возраст, лет', age_min, age_max, (age_min, age_max))
    if tuple(age) != (age_min, age_max):
        filtered = filtered[filtered['age'].between(*age)]

    experience_min = int(features['experience_age_pedagogic'].min())
    experience_max = int(features['experience_age_pedagogic'].max())
    experience = st.sidebar.slider('Педагогический стаж, лет', experience_min, experience_max,
                                   (experience_min, experience_max))
    filtered = filtered[filtered['experience_age_pedagogic'].between(experience[0], experience[1])]

    levels = st.sidebar.multiselect('Уровень образования',
                                    sorted(features['education_level'].unique(), key=str))
    if levels:
        filtered = filtered[filtered['education_level'].isin(levels)]

    courses = st.sidebar.selectbox('Записи ПК/ПП', ['Все', 'Есть записи', 'Нет записей'])
    if courses == 'Есть записи':
        filtered = filtered[filtered['n_programs'] > 0]
    if courses == 'Нет записей':
        filtered = filtered[filtered['n_programs'] == 0]
    st.sidebar.caption('Пустой список означает «все». Графики обновляются сразу.')

    st.title(page)
    st.caption(f'Год наблюдения: {year}. Фильтры относятся к этому году. Школы обозначены условными кодами.')
    if filtered.empty:
        st.info('По выбранным фильтрам данных нет. Измените условия слева.')
        st.stop()
    if page == 'Кадровая динамика':
        absent = (filtered['status'] == 'Нет в следующем году').sum()
        rate = absent / len(filtered) * 100
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Период', f'{year} → {year + 1}', help='Переход к следующему годовому срезу')
        col2.metric('Педагогов в срезе', len(filtered))
        col3.metric('Школ в срезе', filtered['school_num'].nunique())
        col4.metric('Нет в следующем году', f'{rate:.1f}%')
        st.caption(f'Переход {year} → {year + 1}. Доля считается от всех педагогов среза '
                   f'({absent} из {len(filtered)}). Школы обозначены условными кодами.')
        minimum = st.slider('Минимум педагогов в школе для сравнения', 1, 100, 20)
        left, right = st.columns(2)
        left.plotly_chart(status_chart(filtered), width='stretch')
        right.plotly_chart(schools_chart(filtered, minimum), width='stretch')
        summary = school_summary(filtered, minimum)
        if summary.empty:
            st.info('Нет школ с такой численностью. Уменьшите порог.')
        with st.expander('Таблица сравнения школ'):
            st.dataframe(summary, hide_index=True)

    if page == 'Учебная нагрузка':
        average = filtered['n_subjects'].mean()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Период', f'{year} год')
        col2.metric('Педагогов в срезе', len(filtered))
        col3.metric('Школ в срезе', filtered['school_num'].nunique())
        col4.metric('Среднее число предметов', f'{average:.2f}')
        st.caption('Считаются разные названия предметов. Близкие по смыслу названия могут отличаться. '
                   'Школы обозначены условными кодами.')
        left, right = st.columns(2)
        left.plotly_chart(subjects_chart(filtered), width='stretch')
        right.plotly_chart(experience_chart(filtered), width='stretch')
        st.caption('Размер точки показывает число педагогов. Линия отражает линейный тренд, r — корреляция Пирсона в выбранном срезе. Связь не доказывает причинность.')
        st.subheader('Группа для дополнительного рассмотрения')
        left, right = st.columns(2)
        novice = left.slider('Стаж не больше, лет', 0, 10, 2)
        threshold = right.slider('Предметов больше', 1, 20, 5)
        selected = filtered[filtered['experience_age_pedagogic'] <= novice]
        selected = selected[selected['n_subjects'] > threshold]
        share = len(selected) / len(filtered) * 100
        st.write(f'Под условие подходят {len(selected)} педагогов ({share:.1f}% среза).')
        st.caption('Это группа для изучения, а не прогноз увольнения. '
                   'У учителей начальных классов много предметов может быть обычной практикой.')
    summary_export = filtered.groupby('district').size().reset_index(name='Профилей')
    st.download_button('Скачать сводку по округам', summary_export.to_csv(index=False).encode('utf-8-sig'), 'summary.csv', 'text/csv')

if page == 'Качество данных':
    st.title('Качество данных')
    quality = features.groupby('year').agg(Профилей=('id', 'size'),
        Школ=('school_num', 'nunique'),
        **{'Пропусков возраста': ('age', lambda s: s.isna().sum()),
           'Неизвестный округ': ('district', lambda s: s.eq('округ неизвестен').sum())})
    st.dataframe(quality)
    st.write('Повторов профиля в одном году', int(features.duplicated(['id','year']).sum()))
    for y in [2022,2023]:
        t = features[features.year==y]
        expected = t.id.isin(features.loc[features.year==y+1,'id'])
        st.write(f'{y} → {y+1}. Расхождений статуса', int((expected != t.status.eq('Есть в следующем году')).sum()))
    st.caption('При выборе возраста записи без возраста исключаются. По умолчанию показаны все профили.')

if page == 'Прогноз отсутствия':
    st.title('Прогноз отсутствия педагога в следующем срезе')
    st.caption('Профиль за 2023 год. Диапазоны формы соответствуют данным обучения 2022 года.')
    if not MODEL_PATH.exists():
        st.error('Модель недоступна: файл models/stacking.joblib не найден. '
                 'Прогноз отключён. Положите доверенную сборку модели по этому пути '
                 'и перезапустите приложение. Вымышленный результат не показывается.')
        model = None
        model_error = 'Файл модели отсутствует.'
    else:
        try:
            model = load_model(str(MODEL_PATH))
            model_error = None
        except Exception as exc:  # повреждённый или чужой файл
            model = None
            model_error = f'Не удалось загрузить модель: {exc}'
            st.error(f'Модель недоступна ({model_error}). Прогноз отключён.')

    st.caption('Используется сохранённая модель основного эксперимента. Повторный расчёт с проверкой дат образования приведён отдельно в статье.')
    st.subheader('Профиль педагога')
    preset = st.selectbox('Заполнить примером', [
        'Тестовый пример из app/example.csv',
        'Вымышленный начинающий педагог',
        'Свой профиль (значения ниже)',
    ])
    if preset.startswith('Тестовый'):
        defaults = example_profile()
        key = 'example'
    elif preset.startswith('Вымышленный'):
        defaults = novice_profile()
        key = 'novice'
    else:
        defaults = example_profile()
        key = 'own'
    st.caption('Все поля можно изменить. Возраст — лет, стаж — лет, часы — академические часы, '
               'число предметов/параллелей/программ — штуки.')

    with st.form('prediction_form'):
        st.markdown('**Общие и педагогические сведения**')
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input('Возраст, лет', min_value=18, max_value=88,
                              value=int(defaults['age']), step=1, key=f'age_{key}')
        experience_ped = c2.number_input('Педагогический стаж, лет', min_value=0, max_value=64,
                                         value=int(defaults['experience_ped']), step=1,
                                         key=f'exp_{key}')
        experience_other = c3.number_input('Прочий стаж, лет', min_value=0, max_value=51,
                                           value=int(defaults['experience_other']), step=1,
                                           key=f'expother_{key}')
        years_since_category = c4.number_input('Лет с даты категории', min_value=0, max_value=16,
                                               value=int(defaults['years_since_category']), step=1,
                                               key=f'ycat_{key}')

        c1, c2, c3, c4 = st.columns(4)
        sex = c1.selectbox('Пол',[0,1],int(defaults['sex']),format_func=SCHEMA['sex'].__getitem__,key=f'sex_{key}')
        qualification_rank = c2.selectbox('Категория',list(range(4)),int(defaults['qualification_rank']),format_func=SCHEMA['qualification_rank'].__getitem__,key=f'rank_{key}')
        def choose(col,label,k):
            options=SCHEMA['categories'][k]
            return col.selectbox(label,options,index=options.index(defaults[k]),key=f'{k}_{key}')
        position_group=choose(c3,'Группа должностей','position_group')
        speciality=choose(c4,'Специальность','speciality')
        education_level=choose(st,'Уровень образования','education_level')

        st.markdown('**Нагрузка и профессиональное развитие**')
        c1, c2, c3, c4 = st.columns(4)
        n_subjects = c1.number_input('Число предметов, шт.', min_value=1, max_value=21,
                                     value=int(defaults['n_subjects']), step=1,
                                     key=f'nsubj_{key}')
        n_parallels = c2.number_input('Число параллелей, шт.', min_value=1, max_value=11,
                                      value=int(defaults['n_parallels']), step=1,
                                      key=f'npar_{key}')
        min_parallel = c3.number_input('Младший класс', min_value=1, max_value=11,
                                       value=int(defaults['min_parallel']), step=1,
                                       key=f'minpar_{key}')
        max_parallel = c4.number_input('Старший класс', min_value=1, max_value=11,
                                       value=int(defaults['max_parallel']), step=1,
                                       key=f'maxpar_{key}')

        c1, c2, c3, c4 = st.columns(4)
        n_programs = c1.number_input('Число программ ПК/ПП, шт.', min_value=0, max_value=13,
                                     value=int(defaults['n_programs']), step=1,
                                     key=f'nprog_{key}')
        total_hours = c2.number_input('Суммарные часы ПК/ПП, акад. ч', min_value=0, max_value=486,
                                      value=int(defaults['total_hours']), step=1,
                                      key=f'hours_{key}')
        has_course_record = n_programs > 0
        has_pp = c4.checkbox('Есть профессиональная переподготовка (ПП)',
                             value=bool(defaults['has_pp']), key=f'pp_{key}')

        st.markdown('**Остальные признаки**')
        c1, c2, c3, c4 = st.columns(4)
        class_manager = c1.checkbox('Классный руководитель', value=bool(defaults['class_manager']),
                                    key=f'cm_{key}')
        has_degree = c2.checkbox('Есть учёная степень', value=bool(defaults['has_degree']),
                                 key=f'deg_{key}')
        category_recorded = qualification_rank > 0
        category_date_missing = c4.checkbox('Дата категории отсутствует',
                                            value=bool(defaults['category_date_missing']),
                                            key=f'catmiss_{key}')
        c1, c2 = st.columns(2)
        has_education_record = c1.checkbox('Есть запись об образовании',
                                           value=bool(defaults['has_education_record']),
                                           key=f'edurec_{key}')
        c2.caption('Если категория или её дата неизвестны, отметьте отсутствие даты и укажите 0 лет. Модель обработает пропуск. Наличие программ определяется по их числу.')
        submitted = st.form_submit_button('Рассчитать оценку')

    profile = {
        'age': age, 'experience_ped': experience_ped, 'experience_other': experience_other,
        'years_since_category': years_since_category, 'n_subjects': n_subjects,
        'n_parallels': n_parallels, 'min_parallel': min_parallel,
        'max_parallel': max_parallel, 'n_programs': n_programs,
        'total_hours': total_hours, 'qualification_rank': qualification_rank,
        'sex': sex, 'class_manager': class_manager, 'has_degree': has_degree,
        'category_recorded': category_recorded,
        'category_date_missing': category_date_missing,
        'has_education_record': has_education_record,
        'has_course_record': has_course_record, 'has_pp': has_pp,
        'position_group': position_group, 'speciality': speciality,
        'education_level': education_level,
    }

    if submitted:
        errors = validate_profile(profile)
        if errors:
            st.error('Проверьте значения формы:')
            for err in errors:
                st.write(f'— {err}')
        elif model is None:
            st.error('Прогноз недоступен: модель не загружена.')
        else:
            try:
                score, predicted, threshold = predict_absence_score(model, profile)
            except Exception as exc:
                st.error(f'Не удалось получить прогноз: {exc}')
            else:
                st.subheader('Результат для этого профиля')
                c1, c2, c3 = st.columns(3)
                c1.metric('Оценка модели (доля 0–1)', f'{score:.3f}',
                          help=f'{score * 100:.1f} % — оценка модели, не откалиброванная вероятность')
                c2.metric('Порог решения', f'{threshold:.2f}')
                c3.metric('Год исхода', '2024',
                          help='Проверка отсутствия ID в реестре 2024 года')
                if predicted == 1:
                    st.warning('Оценка достигла порога: модель относит профиль к группе '
                               'с отсутствием ID в следующем срезе.')
                else:
                    st.success('Оценка ниже порога: модель не относит профиль к группе '
                               'с отсутствием ID в следующем срезе.')
                st.warning('Важно: высок риск ложных тревог. На тесте 2023 года из '
                           '7 702 предупреждений подтвердилось 20,0 %, то есть около '
                           'четырёх ложных тревог на одно верное предупреждение. '
                           'Оценка не откалибрована как индивидуальная вероятность. '
                           'Отсутствие ID в реестре не доказывает уход из профессии '
                           'и не является основанием для кадрового решения по человеку.')

    st.divider()
    st.subheader('Общие факторы модели, а не объяснение конкретного профиля')
    st.caption('По результатам исследования важнее всего число программ, суммарные часы '
               'и педагогический стаж. SHAP рассчитан приближённо на 256 тестовых профилях; '
               'причинность не установлена. Этот график не объясняет результат формы выше.')
    if SHAP_PATH.exists():
        st.image(str(SHAP_PATH), caption='Общие факторы (SHAP), источник: результаты исследования')
    else:
        st.info('Файл графика общих факторов отсутствует в app/assets/shap.png.')

    st.subheader('Качество модели по сохранённому эксперименту')
    q1, q2, q3, q4 = st.columns(4)
    q1.metric('Balanced accuracy', '0.665')
    q2.metric('ROC-AUC', '0.724')
    q3.metric('Recall', '72.2%')
    q4.metric('Precision', '20.0%')
    st.caption('Обучение: переход 2022 → 2023 (17 832 профиля). Проверка: 17 799 профилей '
               '2023 года с исходом по 2024 году, порог 0.50. Тестовый год уже изучался ранее; '
               'для независимой проверки нужен новый период. Источник: '
               'results/homework09_part1.')
