import os
import pandas as pd
import streamlit as st
from charts import status_chart, schools_chart, subjects_chart, experience_chart, school_summary

st.set_page_config(page_title='Кадровая динамика школ', layout='wide')
# Путь к данным определяется по местоположению app.py.
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_features():
    return pd.read_csv(os.path.join(BASE, 'data', 'features.csv'), dtype={'id': str})

features = load_features()
st.sidebar.title('Кадровая динамика')
page = st.sidebar.radio('Раздел', ['Главная', 'Кадровая динамика', 'Учебная нагрузка',
                                  'Качество данных', 'Будущая модель'])


if page == 'Главная':
    st.title('Кадровая динамика школ')
    st.write('Прототип для сравнения школ и изучения нагрузки за 2022–2024 годы.')
    col1, col2, col3 = st.columns(3)
    col1.metric('Педагогов за все годы', features['id'].nunique())
    col2.metric('Записей педагог — год', len(features))
    col3.metric('Школ в данных педагогов', features['school_num'].nunique())
    st.subheader('Что можно посмотреть')
    st.write('Кадровая динамика: переходы между годами и сравнение школ.')
    st.write('Учебная нагрузка: число предметов и его связь со стажем.')
    st.info('Отсутствие в следующей выгрузке не доказывает уход из профессии. '
            'Количество предметов не равно рабочим часам.')
    st.caption('Один неоднозначный профиль 2022 года исключён. '
               'У школ без справочных сведений округ указан как неизвестный.')


# Общие фильтры для двух аналитических страниц.
if page == 'Кадровая динамика' or page == 'Учебная нагрузка':
    if page == 'Кадровая динамика':
        years = [2022, 2023]
    else:
        years = [2022, 2023, 2024]
    year = st.sidebar.selectbox('Год наблюдения', years, index=len(years)-1)
    districts = st.sidebar.multiselect('Округ', sorted(features['district'].unique()))

    filtered = features[features['year'] == year].copy()
    if districts:
        filtered = filtered[filtered['district'].isin(districts)]
    schools = st.sidebar.multiselect('Школа', sorted(filtered['school_num'].unique()))
    if schools:
        filtered = filtered[filtered['school_num'].isin(schools)]

    age_min = int(features['age'].min())
    age_max = int(features['age'].max())
    age = st.sidebar.slider('Возраст, лет', age_min, age_max, (age_min, age_max))
    filtered = filtered[filtered['age'].between(age[0], age[1])]

    experience_max = int(features['experience_age_pedagogic'].max())
    experience = st.sidebar.slider('Педагогический стаж, лет', 0, experience_max, (0, experience_max))
    filtered = filtered[filtered['experience_age_pedagogic'].between(experience[0], experience[1])]


    levels = st.sidebar.multiselect('Уровень образования', sorted(features['education_level'].unique()))
    if levels:
        filtered = filtered[filtered['education_level'].isin(levels)]

    courses = st.sidebar.selectbox('Записи ПК/ПП', ['Все', 'Есть записи', 'Нет записей'])
    if courses == 'Есть записи':
        filtered = filtered[filtered['n_programs'] > 0]
    if courses == 'Нет записей':
        filtered = filtered[filtered['n_programs'] == 0]
    st.sidebar.caption('Пустой список означает «все». Графики обновляются сразу.')

    st.title(page)
    st.caption(f'Год наблюдения: {year}. Фильтры относятся к этому году.')
    if filtered.empty:
        st.info('По выбранным фильтрам данных нет. Измените условия слева.')
        st.stop()
    col1, col2, col3 = st.columns(3)
    col1.metric('Педагогов в срезе', len(filtered))
    col2.metric('Школ в срезе', filtered['school_num'].nunique())


    if page == 'Кадровая динамика':
        absent = (filtered['status'] == 'Нет в следующем году').sum()
        rate = absent / len(filtered) * 100
        col3.metric('Нет в следующем году', f'{rate:.1f}%')
        st.caption(f'Переход {year} → {year + 1}. Доля считается от всех педагогов среза.')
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
        col3.metric('Среднее число предметов', f'{average:.2f}')
        st.caption('Считаются разные названия предметов. Близкие по смыслу названия могут отличаться.')
        left, right = st.columns(2)
        left.plotly_chart(subjects_chart(filtered), width='stretch')
        right.plotly_chart(experience_chart(filtered), width='stretch')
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
        with st.expander('Данные выбранной группы'):
            st.dataframe(selected[['id', 'school_num', 'age', 'experience_age_pedagogic',
                                   'n_subjects', 'n_parallels']], hide_index=True)

    csv = filtered.to_csv(index=False).encode('utf-8-sig')
    st.download_button('Скачать выбранный срез CSV', csv, 'selected.csv', 'text/csv')


if page == 'Качество данных':
    st.title('Качество данных')
    st.subheader('Пропуски в образовании')
    st.dataframe(pd.read_csv(os.path.join(BASE, 'data', 'education_missing.csv'), index_col=0))
    st.write('В ПК/ПП и справочнике школ пропусков не найдено.')
    st.subheader('Подозрительные значения')
    st.dataframe(pd.read_csv(os.path.join(BASE, 'data', 'invalid.csv')), hide_index=True)
    st.subheader('Статистические выбросы до обработки')
    st.dataframe(pd.read_csv(os.path.join(BASE, 'data', 'iqr.csv'), index_col=0))
    st.write('Корректные длинные программы и крупные школы сохранены. '
             'Для числовых хвостов созданы логарифмические признаки.')

if page == 'Будущая модель':
    st.title('Будущая модель')
    st.info('Модель ещё не обучена. Прогнозов в этой версии нет.')
    st.write('Планируется прогноз отсутствия педагога в следующей годовой выгрузке. '
             'Сменивший школу педагог остаётся в наблюдении.')
    st.write('Обучение: переход 2022–2023. Проверка: переход 2023–2024. '
             'Обработка признаков обучается только на обучающей части.')
    st.write('На странице появятся вероятность, год прогноза, версия модели и качество проверки.')
