import asyncio
import sys

def silence_winerror_10054(loop, context):
    exc = context.get('exception')
    # Проверяем, что это именно ConnectionResetError с кодом 10054
    if isinstance(exc, ConnectionResetError) and getattr(exc, 'winerror', None) == 10054:
        return  # Молча игнорируем
    # Все остальные ошибки передаём стандартному обработчику
    loop.default_exception_handler(context)

if sys.platform.startswith("win"):
    # Получаем текущий event loop и устанавливаем кастомный обработчик
    try:
        loop = asyncio.get_event_loop()
        loop.set_exception_handler(silence_winerror_10054)
    except RuntimeError:
        pass  # Если loop ещё не создан, пропускаем


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка страницы
st.set_page_config(page_title="Управление запасами тракторов", layout="wide")
st.title("🚜 Аналитическая система прогнозирования отказов")


# 1. Загрузка данных и расчет ROP
@st.cache_data
def load_data():
    # Загружаем датасет (on_bad_lines='skip' защищает от обрезанных строк)
    df = pd.read_csv('failures.csv', sep=';', decimal=',', encoding='utf-8-sig', on_bad_lines='skip')

    # Очистка от аномалий (как в отчете)
    df = df[df['Torque_Nm'] >= 0]

    # Считаем среднее время доставки (Lead Time) по каждой детали
    lead_times = df.groupby('Part_Name')['Lead_Time_Days'].mean().reset_index()

    # Считаем общее количество отказов по деталям
    part_counts = df.groupby('Part_Name').size().reset_index(name='Total_Failures')

    # Объединяем
    stats = pd.merge(part_counts, lead_times, on='Part_Name')

    # Рассчитываем среднедневной расход (D).
    # Допустим, датасет охватывает 3 года (примерно 1000 дней).
    stats['Daily_Demand'] = stats['Total_Failures'] / 1000.0

    # Считаем страховой запас (SS). Z = 1.65 (95%), сигма = 10% от спроса
    stats['Safety_Stock'] = 1.65 * (stats['Daily_Demand'] * 0.1) * np.sqrt(stats['Lead_Time_Days'])

    # Считаем точку заказа (ROP)
    stats['ROP'] = (stats['Daily_Demand'] * stats['Lead_Time_Days']) + stats['Safety_Stock']
    stats['ROP'] = stats['ROP'].apply(lambda x: max(1, int(np.ceil(x))))

    # Имитируем текущий остаток на складе (для демо)
    np.random.seed(42)
    stats['Current_Stock'] = np.random.randint(0, 5, size=len(stats))

    # Определяем статус
    def get_status(row):
        if row['Current_Stock'] == 0:
            return "🔴 Дефицит (Срочно!)"
        elif row['Current_Stock'] <= row['ROP']:
            return "🟡 Пора заказывать"
        else:
            return "🟢 В норме"

    stats['Status'] = stats.apply(get_status, axis=1)

    return df, stats


# Загружаем данные
df_raw, data = load_data()

# Разделяем интерфейс на вкладки
tab1, tab2, tab3, tab4 = st.tabs([
    "📦 Управление складом",
    "📈 Прогноз отказов",
    "🧠 Аналитический модуль (EDA)",
    "📊 ABC-XYZ Анализ"
])

# --- ВКЛАДКА 1: Склад ---
with tab1:
    st.header("Текущее состояние склада")
    st.write("В таблице показано, какие детали пора заказывать, чтобы избежать простоя.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Всего номенклатуры", len(data))
    col2.metric("Требуют заказа", len(data[data['Status'] != "🟢 В норме"]))
    col3.metric("В дефиците", len(data[data['Status'] == "🔴 Дефицит (Срочно!)"]))

    st.dataframe(
        data[['Part_Name', 'Current_Stock', 'ROP', 'Lead_Time_Days', 'Status']],
        column_config={
            "Part_Name": "Деталь",
            "Current_Stock": "Остаток (шт)",
            "ROP": "Точка заказа (ROP)",
            "Lead_Time_Days": "Срок доставки (дней)",
            "Status": "Статус"
        },
        use_container_width=True,
        hide_index=True
    )

    if st.button("Сформировать заявку на закупку"):
        need_order = data[data['Status'] != "🟢 В норме"].copy()

        if len(need_order) > 0:
            st.success(f"Заявка сформирована! Требуется заказать {len(need_order)} видов деталей.")

            # УМНЫЙ РАСЧЕТ КОЛИЧЕСТВА:
            # 1. Считаем потребность на время доставки (Daily_Demand * Lead_Time)
            # 2. Добавляем страховой запас, чтобы не было дефицита
            # 3. Округляем вверх до целого
            need_order['К заказу (шт)'] = np.ceil(
                (need_order['Daily_Demand'] * need_order['Lead_Time_Days']) + need_order['Safety_Stock'] + 6
            ).astype(int)

            # Если вдруг получилось 0 (для очень редких деталей), заказываем хотя бы 1
            need_order['К заказу (шт)'] = need_order['К заказу (шт)'].apply(lambda x: max(1, x))

            order_display = need_order[
                ['Part_Name', 'Current_Stock', 'ROP', 'К заказу (шт)', 'Lead_Time_Days', 'Status']]

            st.dataframe(
                order_display,
                column_config={
                    "Part_Name": "Наименование детали",
                    "Current_Stock": "Сейчас на складе (шт)",
                    "ROP": "Точка заказа (шт)",
                    "К заказу (шт)": "Рекомендуемый заказ (шт)",
                    "Lead_Time_Days": "Срок доставки (дней)",
                    "Status": "Срочность"
                },
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "💡 **Логика заказа:** Количество рассчитано так, чтобы покрыть расход деталей за время доставки + страховой запас. Это защищает от простоя, если поставщик задержится.")
        else:
            st.info("Все детали в норме, закупка не требуется.")

# --- ВКЛАДКА 2: Прогноз ---
with tab2:
    st.header("Прогноз вероятности отказа детали")

    part_list = data['Part_Name'].unique()
    selected_part = st.selectbox("Выберите деталь для прогноза:", part_list)

    part_data = data[data['Part_Name'] == selected_part].iloc[0]

    # Горизонт до 15 000 моточасов
    hours = np.linspace(0, 15000, 100)

    # Экспоненциальная модель (Baseline)
    base_rate = part_data['Total_Failures'] / 15000
    probability = 1 - np.exp(-base_rate * hours)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hours, probability * 100, color='#1f77b4', linewidth=3)
    ax.set_title(f"Вероятность отказа: {selected_part}")
    ax.set_xlabel("Наработка (моточасы)")
    ax.set_ylabel("Вероятность отказа (%)")
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.fill_between(hours, probability * 100, alpha=0.2, color='#1f77b4')
    ax.set_ylim(0, 105)

    st.pyplot(fig)

    st.info(
        f"💡 **Рекомендация:** Точка заказа для '{selected_part}' составляет **{part_data['ROP']} шт.** При сроке доставки {part_data['Lead_Time_Days']} дней, заказывать нужно, когда на складе останется {part_data['ROP']} шт.")

# --- ВКЛАДКА 3: Аналитика ---
with tab3:
    st.header("Аналитический модуль: Почему ломаются детали?")

    # 1. Профиль ресурса деталей (Boxplot)
    st.subheader("1. Профиль ресурса деталей (Boxplot)")
    st.write("На каком пробеге (моточасах) чаще всего происходит отказ. Помогает понять реальный ресурс детали.")

    fig_box, ax_box = plt.subplots(figsize=(12, 8))
    sns.boxplot(
        data=df_raw,
        y='Part_Name',
        x='Engine_Hours',
        hue='Part_Name',
        palette='Set2',
        legend=False,
        ax=ax_box
    )
    ax_box.set_title('Распределение наработки на момент отказа', fontsize=14)
    ax_box.set_xlabel('Наработка (моточасы)', fontsize=12)
    ax_box.set_ylabel('Деталь', fontsize=12)
    ax_box.grid(axis='x', linestyle='--', alpha=0.5)
    st.pyplot(fig_box)

    # Табличка со статистикой по ресурсу
    st.write("**Детальная статистика по ресурсу (моточасы):**")
    stats_resource = df_raw.groupby('Part_Name')['Engine_Hours'].agg(
        Отказов='count', Медиана='median', Мин='min', Макс='max'
    ).round(0).sort_values('Медиана')
    st.dataframe(stats_resource, use_container_width=True)

    # 2. Карта рисков (Сезонность)
    st.subheader("2. Карта рисков: Как погода влияет на конкретную деталь")
    st.write(
        "Показывает, какой процент отказов КОНКРЕТНОЙ детали приходится на холод, норму и жару. Помогает понять уязвимость детали к температуре.")

    # Разбиваем температуру на реальные корзины (от 10 до 40 градусов)
    df_raw['Temp_Category'] = pd.cut(
        df_raw['Ambient_Temp_C'],
        bins=[0, 20, 27, 40],
        labels=['Прохладно (до 20°C)', 'Умеренно (20-27°C)', 'Жарко (>27°C)']
    )

    # Считаем, сколько отказов КАЖДОЙ детали произошло в каждой категории
    temp_failures = df_raw.groupby(['Part_Name', 'Temp_Category'], observed=False).size().unstack(fill_value=0)

    # Считаем проценты ВНУТРИ строки (то есть внутри одной детали)
    temp_failures_pct = temp_failures.div(temp_failures.sum(axis=1), axis=0) * 100

    # Сортируем детали по убыванию зависимости от жары (ИСПРАВЛЕНА ОПЕЧАТКА 'ы')
    temp_failures_pct = temp_failures_pct.sort_values(by='Жарко (>27°C)', ascending=False)

    fig_heat, ax_heat = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        temp_failures_pct,
        annot=True,
        fmt=".1f",
        cmap="coolwarm",  # Синий = мало отказов, Красный = много
        cbar_kws={'label': 'Доля отказов детали в этих условиях (%)'},
        linewidths=.5,
        ax=ax_heat,
        vmin=0, vmax=100
    )
    ax_heat.set_title('Уязвимость деталей к температуре (100% = все отказы детали)', fontsize=14)
    ax_heat.set_xlabel('Температурные условия', fontsize=12)
    ax_heat.set_ylabel('Деталь', fontsize=12)
    plt.xticks(rotation=0)
    st.pyplot(fig_heat)

    st.info(
        "💡 **Как это читать:** Строка — это одна деталь. Сумма процентов в строке = 100%. Если у детали красный квадрат в колонке «Жарко», значит, большая часть её поломок происходит именно в жару. Это сигнал увеличить страховой запас летом.")

    # 3. Сравнение моделей Baseline vs Weibull
    st.subheader("3. Сравнение моделей (Baseline vs Weibull)")
    st.write("Показывает, насколько точнее сложная физическая модель Вейбулла по сравнению с простым средним (Baseline).")
    try:
        st.image('analytics_4_comparison.png', caption="Ошибка MAE: Baseline (2.77) vs Weibull (3.73).")
        st.success("💡 **Вывод:** Baseline лучше угадывает среднее число поломок, но Weibull точнее предсказывает время отказа (на каком моточасе), что важнее для склада.")
    except FileNotFoundError:
        st.warning("График сравнения моделей не найден. Запустите model.py.")

# --- ВКЛАДКА 4: ABC-XYZ ---
with tab4:
    st.header("ABC-XYZ Классификация")
    st.write("Помогает разделить детали по важности (ABC) и стабильности спроса (XYZ).")

    # Для ABC-анализа нужна стоимость, но в датасете её нет, поэтому имитируем (или используем Total_Failures как прокси)
    # В реальном проекте здесь должна быть колонка 'Cost'
    abc_data = data.copy()
    abc_data['Cost'] = np.random.randint(500, 15000, size=len(abc_data))  # Имитация стоимости
    abc_data['Annual_Usage_Value'] = abc_data['Total_Failures'] * abc_data['Cost']
    abc_data = abc_data.sort_values(by='Annual_Usage_Value', ascending=False)

    # Считаем накопительную долю
    abc_data['Cumulative_Pct'] = abc_data['Annual_Usage_Value'].cumsum() / abc_data['Annual_Usage_Value'].sum() * 100


    # Присваиваем классы A, B, C
    def get_abc(row):
        if row['Cumulative_Pct'] <= 80:
            return 'A'
        elif row['Cumulative_Pct'] <= 95:
            return 'B'
        else:
            return 'C'


    abc_data['ABC_Class'] = abc_data.apply(get_abc, axis=1)

    # XYZ анализ (на основе разброса интервалов между отказами)
    # Вычисляем коэффициент вариации интервалов (упрощенно)
    cv_data = df_raw.groupby('Part_Name')['Engine_Hours'].std() / df_raw.groupby('Part_Name')['Engine_Hours'].mean()
    cv_data = cv_data.reset_index(name='CV')


    def get_xyz(cv):
        if cv < 0.5:
            return 'X (Стабильный)'
        elif cv < 1.0:
            return 'Y (Колеблющийся)'
        else:
            return 'Z (Нестабильный)'


    cv_data['XYZ_Class'] = cv_data['CV'].apply(get_xyz)

    # Объединяем
    abc_xyz = pd.merge(abc_data[['Part_Name', 'Total_Failures', 'Cost', 'Annual_Usage_Value', 'ABC_Class']],
                       cv_data[['Part_Name', 'CV', 'XYZ_Class']], on='Part_Name')

    st.dataframe(
        abc_xyz[['Part_Name', 'Total_Failures', 'Cost', 'ABC_Class', 'CV', 'XYZ_Class']],
        column_config={
            "Part_Name": "Деталь",
            "Total_Failures": "Кол-во отказов",
            "Cost": "Стоимость (руб)",
            "ABC_Class": "Класс ABC",
            "CV": "Коэф. вариации",
            "XYZ_Class": "Класс XYZ"
        },
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "💡 **Как читать:** Класс **A** — самые затратные детали (требуют жесткого контроля). Класс **X** — стабильный спрос (легко прогнозировать). Комбинация **AX** — идеал, **CZ** — хаос (закупать под заказ).")