import plotly.express as px


def _empty_figure(title, message):
    fig = px.bar(title=title)
    fig.update_layout(
        height=410,
        template='plotly_white',
        annotations=[dict(text=message, x=0.5, y=0.5, xref='paper', yref='paper',
                          showarrow=False, font=dict(size=14))],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# График 1: сколько педагогов относится к каждому статусу.
def status_chart(table):
    counts = table['status'].value_counts().reset_index()
    counts.columns = ['Статус', 'Педагогов']
    counts['Доля, %'] = counts['Педагогов'] / counts['Педагогов'].sum() * 100
    fig = px.bar(counts, x='Статус', y='Педагогов', color='Статус',
                 text='Педагогов', hover_data=['Доля, %'],
                 title='Что изменилось к следующему году')
    fig.update_layout(height=410, showlegend=False, template='plotly_white')
    return fig


# Для каждой школы считаем число педагогов и число отсутствующих.
def school_summary(table, minimum):
    data = table.copy()
    data['absent'] = data['status'] == 'Нет в следующем году'
    result = data.groupby(['school_num', 'district'])['absent'].agg(['count', 'sum']).reset_index()
    result.columns = ['Школа', 'Округ', 'Педагогов', 'Нет в следующем году']
    result['Доля, %'] = result['Нет в следующем году'] / result['Педагогов'] * 100
    result = result[result['Педагогов'] >= minimum]
    return result.sort_values(['Доля, %', 'Школа'], ascending=[False, True])


# График 2: до 15 школ с самой высокой долей отсутствующих.
def schools_chart(table, minimum=20):
    schools = school_summary(table, minimum).head(15)
    if schools.empty:
        return _empty_figure('До 15 школ с наибольшей долей отсутствующих',
                             'Нет школ с выбранной численностью')
    schools = schools.sort_values('Доля, %')
    schools['Школа'] = schools['Школа'].astype(str)
    fig = px.bar(schools, x='Доля, %', y='Школа', orientation='h',
                 hover_data=['Округ', 'Педагогов', 'Нет в следующем году'],
                 title='До 15 школ с наибольшей долей отсутствующих')
    fig.update_yaxes(type='category')
    fig.update_layout(height=410, template='plotly_white')
    return fig


# График 3: распределение числа предметов.
def subjects_chart(table):
    counts = table['n_subjects'].value_counts().sort_index().reset_index()
    counts.columns = ['Предметов', 'Педагогов']
    fig = px.bar(counts, x='Предметов', y='Педагогов',
                 title='Сколько разных предметов ведут педагоги')
    fig.update_layout(height=410, template='plotly_white')
    return fig


# График 4: каждая точка показывает группу с одинаковым стажем и числом предметов.
def experience_chart(table):
    counts = table.groupby(['experience_age_pedagogic', 'n_subjects']).size().reset_index(name='Педагогов')
    counts = counts.rename(columns={'experience_age_pedagogic': 'Стаж, лет', 'n_subjects': 'Предметов'})
    fig = px.scatter(counts, x='Стаж, лет', y='Предметов', size='Педагогов',
                     color='Педагогов', color_continuous_scale='Blues', size_max=30,
                     title='Разнообразие предметов и педагогический стаж')
    fig.update_layout(height=410, template='plotly_white')
    return fig
