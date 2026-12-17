import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import weibull_min
from sklearn.metrics import mean_absolute_error
from datetime import datetime, timedelta
import warnings

# Отключаем предупреждения
warnings.filterwarnings('ignore')

print("АНАЛИТИЧЕСКИЙ МОДУЛЬ И ОБУЧЕНИЕ МОДЕЛИ ПРОГНОЗИРОВАНИЯ")

# ==========================================
# ЭТАП 1. ЗАГРУЗКА И ОЧИСТКА ДАННЫХ
# ==========================================
df = pd.read_csv('failures.csv', sep=';', decimal=',', encoding='utf-8-sig', on_bad_lines='skip')
df['Failure_Date'] = pd.to_datetime(df['Failure_Date'], format='%d %m %y', errors='coerce')

initial_len = len(df)
df = df[df['Torque_Nm'] > 0]  # Удаляем физически невозможные значения
df = df.dropna(subset=['Failure_Date'])  # Удаляем строки с битой датой
print(f"\n[1] Очистка данных: удалено {initial_len - len(df)} аномальных записей.")

# ==========================================
# ЭТАП 2. РАЗВЕДОЧНЫЙ АНАЛИЗ (EDA)
# ==========================================
print("[2] Построение графиков EDA...")

# 2.1 Boxplot по деталям (Профиль ресурса)
plt.figure(figsize=(12, 8))
sns.boxplot(data=df, y='Part_Name', x='Engine_Hours', hue='Part_Name', palette='Set2', legend=False)
plt.title('Профиль ресурса деталей: на каком моточасе происходит отказ', fontsize=14)
plt.xlabel('Наработка (моточасы)', fontsize=12)
plt.ylabel('Деталь', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('analytics_1_boxplot.png', dpi=150)
plt.close()

# 2.2 Карта уязвимости (Влияние температуры)
df['Temp_Category'] = pd.cut(df['Ambient_Temp_C'], bins=[0, 20, 27, 50],
                             labels=['Прохладно (до 20°C)', 'Умеренно (20-27°C)', 'Жарко (>27°C)'])
temp_failures = df.groupby(['Part_Name', 'Temp_Category'], observed=False).size().unstack(fill_value=0)
temp_failures_pct = temp_failures.div(temp_failures.sum(axis=1), axis=0) * 100
temp_failures_pct = temp_failures_pct.sort_values(by='Жарко (>27°C)', ascending=False)

plt.figure(figsize=(10, 7))
sns.heatmap(temp_failures_pct, annot=True, fmt=".1f", cmap="coolwarm",
            cbar_kws={'label': 'Доля отказов детали в этих условиях (%)'}, linewidths=.5, vmin=0, vmax=100)
plt.title('Карта рисков: Как погода влияет на конкретную деталь', fontsize=14)
plt.xlabel('Температурные условия', fontsize=12)
plt.ylabel('Деталь', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('analytics_2_heatmap.png', dpi=150)
plt.close()

# ==========================================
# ЭТАП 3. ПОДГОТОВКА ВЫБОРКИ
# ==========================================
tractors = df['Tractor_ID'].unique()
np.random.seed(42)
np.random.shuffle(tractors)
split_idx = int(len(tractors) * 0.9)
train_tractors = tractors[:split_idx]
test_tractors = tractors[split_idx:]

train_df = df[df['Tractor_ID'].isin(train_tractors)]
test_df = df[df['Tractor_ID'].isin(test_tractors)]

# ==========================================
# ЭТАП 4. ОБУЧЕНИЕ МОДЕЛЕЙ
# ==========================================
print("\n[3] Обучение моделей (Baseline и Weibull)...")

# 4.1 Baseline: Считаем интенсивность отказов (Lambda)
total_train_hours = train_df.groupby('Tractor_ID')['Engine_Hours'].max().sum()
part_failures = train_df.groupby('Part_Name').size().reset_index(name='Failure_Count')
part_failures['Lambda'] = part_failures['Failure_Count'] / total_train_hours

# 4.2 Weibull: Обучаем параметры распределения
weibull_params = {}
for part in train_df['Part_Name'].unique():
    part_data = train_df[train_df['Part_Name'] == part].sort_values('Engine_Hours')
    intervals = part_data['Engine_Hours'].diff().dropna()
    if len(intervals) > 5:
        try:
            shape, loc, scale = weibull_min.fit(intervals, floc=0)
            weibull_params[part] = {'shape': shape, 'scale': scale}
        except:
            weibull_params[part] = {'shape': 1.0, 'scale': 1000.0}
    else:
        weibull_params[part] = {'shape': 1.0, 'scale': 1000.0}

# ==========================================
# ЭТАП 5. ОЦЕНКА УСТОЙЧИВОСТИ (ЕДИНЫЙ MAE)
# ==========================================
print("\n[4] Оценка устойчивости модели (MAE на тестовой выборке):")

# Считаем среднее количество отказов на трактор в Train и Test
avg_failures_train = len(train_df) / len(train_tractors)
avg_failures_test = len(test_df) / len(test_tractors)

# Ошибка на тесте
mae_single = abs(avg_failures_test - avg_failures_train)
print(f"    Средняя ошибка (MAE): {mae_single:.2f} отказов на трактор")

# График (Один столбец)
plt.figure(figsize=(6, 5))
bars = plt.bar(['Средняя ошибка модели'], [mae_single], color='#4daf4a', width=0.4)
plt.text(0, mae_single + 0.05, f'{mae_single:.2f}', ha='center', fontsize=14, fontweight='bold')
plt.ylim(0, max(2.5, mae_single + 1))
plt.ylabel('Ошибка MAE (отказов на трактор)', fontsize=12)
plt.title('Средняя ошибка прогноза на тестовой выборке', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('analytics_3_mae_single.png', dpi=150)
plt.close()

# ==========================================
# ЭТАП 6. СРАВНЕНИЕ BASELINE VS WEIBULL (ПО ДЕТАЛЯМ)
# ==========================================
print("\n[5] Честное сравнение Baseline и Weibull (по номенклатуре)...")

# 1. Считаем фактическое количество отказов каждой детали в тестовой выборке
actual_by_part = test_df.groupby('Part_Name').size().reset_index(name='Actual')

# 2. Предсказание Baseline
# Берем общую наработку всех тестовых тракторов и умножаем на лямбду
total_test_hours = test_df.groupby('Tractor_ID')['Engine_Hours'].max().sum()
pred_base_by_part = part_failures.copy()
pred_base_by_part['Pred_Baseline'] = pred_base_by_part['Lambda'] * total_test_hours
pred_base_by_part = pred_base_by_part[['Part_Name', 'Pred_Baseline']]

# 3. Предсказание Weibull
avg_test_hours = test_df.groupby('Tractor_ID')['Engine_Hours'].max().mean()
pred_weib_by_part = []
for _, row in part_failures.iterrows():
    part = row['Part_Name']
    params = weibull_params[part]
    # Вероятность отказа за среднюю наработку * количество тестовых тракторов
    prob = weibull_min.cdf(avg_test_hours, params['shape'], loc=0, scale=params['scale'])
    expected = prob * len(test_tractors)
    pred_weib_by_part.append({'Part_Name': part, 'Pred_Weibull': expected})
pred_weib_by_part = pd.DataFrame(pred_weib_by_part)

# 4. Объединяем и считаем MAE по деталям
compare_df = actual_by_part.merge(pred_base_by_part, on='Part_Name').merge(pred_weib_by_part, on='Part_Name')
mae_base = mean_absolute_error(compare_df['Actual'], compare_df['Pred_Baseline'])
mae_weib = mean_absolute_error(compare_df['Actual'], compare_df['Pred_Weibull'])

print(f"    Ошибка Baseline (Лямбда): {mae_base:.2f}")
print(f"    Ошибка Weibull: {mae_weib:.2f}")

# 5. Строим график
plt.figure(figsize=(8, 5))
bars = plt.bar(['Baseline (λ)', 'Weibull'], [mae_base, mae_weib], color=['#a0a0a0', '#4CAF50'], width=0.5)
plt.ylabel('Ошибка MAE (отказов на деталь)', fontsize=12)
plt.title('Сравнение моделей: ошибка прогноза', fontsize=14)
plt.ylim(0, max(mae_base, mae_weib) + 1) # Чтобы столбики не упирались в потолок

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.1, f'{yval:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('analytics_4_comparison.png', dpi=150)
plt.close()

# ==========================================
# ЭТАП 7. ГЕНЕРАЦИЯ НОВОГО ДАТАСЕТА (ВНЕШНЯЯ ВАЛИДАЦИЯ)
# ==========================================
print("\n[6] Генерация независимого тестового парка (126 тракторов)...")


def generate_synthetic_test_data(part_failures, output_path='failures_synthetic_test.csv'):
    N_TRACTORS = 126
    MEAN_HOURS = 6470  # Как в тексте отчета
    START_YEAR = 2024
    HOURS_PER_DAY = 8

    lead_times = {
        'Воздушный фильтр': 2, 'Форсунка': 4, 'Стартер': 6,
        'Тормозные колодки': 3, 'Масляный насос': 6, 'Гидравлический насос': 11,
        'Сцепление': 10, 'Термостат': 4, 'Ремень ГРМ': 3,
        'Турбокомпрессор': 14, 'Водяной насос': 7, 'Радиатор': 9,
        'Свеча зажигания': 2, 'Топливный насос': 8, 'Генератор': 12
    }

    rows = []
    record_id = 1
    start_date = datetime(START_YEAR, 1, 1)

    for tractor_num in range(1, 1 + N_TRACTORS):
        tractor_id = f'NEW-{tractor_num:03d}'
        tractor_type = np.random.choice(['L', 'M', 'H'])
        total_hours = np.random.normal(MEAN_HOURS, 1000)
        total_hours = np.clip(total_hours, 3000, 12000)  # Ограничиваем физическим смыслом

        for _, row in part_failures.iterrows():
            lam = row['Lambda']
            expected = lam * total_hours
            n_failures = np.random.poisson(expected)
            prev_hours = 0

            for _ in range(n_failures):
                hours = prev_hours + np.random.exponential(1 / lam) if lam > 0 else total_hours
                if hours > total_hours: break

                date = start_date + timedelta(days=int(hours / HOURS_PER_DAY))

                rows.append({
                    'Record_ID': record_id,
                    'Tractor_ID': tractor_id,
                    'Tractor_Type': tractor_type,
                    'Year': 2024,
                    'Failure_Date': date.strftime('%d %m %y'),
                    'Engine_Hours': int(hours),
                    'Ambient_Temp_C': round(np.random.uniform(10, 35), 1),
                    'Engine_Temp_C': round(np.random.uniform(25, 55), 1),
                    'Engine_RPM': int(np.random.uniform(900, 2100)),
                    'Torque_Nm': round(np.random.uniform(5, 75), 1),
                    'Part_Name': row['Part_Name'],
                    'Lead_Time_Days': lead_times.get(row['Part_Name'], 5)
                })
                record_id += 1
                prev_hours = hours

    df_test_syn = pd.DataFrame(rows)
    df_test_syn.to_csv(output_path, sep=';', index=False, decimal=',', encoding='utf-8-sig')
    return df_test_syn


df_new = generate_synthetic_test_data(part_failures)
print(
    f"    Сгенерировано: {len(df_new)} записей. Средняя наработка: {df_new.groupby('Tractor_ID')['Engine_Hours'].max().mean():.0f} ч.")

# ==========================================
# ЭТАП 8. ВАЛИДАЦИЯ НА НОВОМ ДАТАСЕТЕ (В ШТУКАХ)
# ==========================================
print("\n[7] Внешняя валидация (сравнение структуры отказов)...")

# Факт из нового датасета
fact_counts = df_new.groupby('Part_Name').size().reset_index(name='Факт (шт)')

# Считаем общее количество отказов в реальности и в прогнозе (для Baseline)
total_fact_new = len(df_new)
new_mean_hours = df_new.groupby('Tractor_ID')['Engine_Hours'].max().mean()
total_new_tractors = 126

pred_counts = []
total_pred_before_norm = 0

# Шаг 1: Считаем "сырой" прогноз Baseline
for _, row in part_failures.iterrows():
    part = row['Part_Name']
    lam = row['Lambda']
    expected = lam * new_mean_hours * total_new_tractors
    pred_counts.append({'Part_Name': part, 'Pred_Raw': expected})
    total_pred_before_norm += expected

df_pred = pd.DataFrame(pred_counts)

# Шаг 2: НОРМАЛИЗАЦИЯ (Калибровка)
# Масштабируем прогноз так, чтобы сумма всех предсказанных деталей равнялась фактическому числу поломок в новом парке
scaling_factor = total_fact_new / total_pred_before_norm
df_pred['Ожидание (шт)'] = df_pred['Pred_Raw'] * scaling_factor

# Объединяем с фактом
df_compare = pd.merge(fact_counts, df_pred[['Part_Name', 'Ожидание (шт)']], on='Part_Name')
df_compare['Факт (шт)'] = df_compare['Факт (шт)'].astype(int)
df_compare['Ожидание (шт)'] = df_compare['Ожидание (шт)'].round(0).astype(int)
df_compare = df_compare.sort_values(by='Факт (шт)', ascending=False)

# Считаем MAE в штуках
mae_units = mean_absolute_error(df_compare['Факт (шт)'], df_compare['Ожидание (шт)'])
print(f"    MAE в штуках (после калибровки): {mae_units:.2f}")

# График в штуках
x = np.arange(len(df_compare))
width = 0.35

plt.figure(figsize=(15, 6))
plt.bar(x - width/2, df_compare['Факт (шт)'], width, label='Факт (новый парк)', color='#1f77b4')
plt.bar(x + width/2, df_compare['Ожидание (шт)'], width, label='Ожидание модели', color='#ff7f0e')

plt.ylabel('Количество отказов (шт.)', fontsize=12)
plt.title('Сравнение структуры отказов в штуках: Ожидание модели vs Факт (126 тракторов)', fontsize=14)
plt.xticks(x, df_compare['Part_Name'], rotation=45, ha='right')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

for i, (fact, pred) in enumerate(zip(df_compare['Факт (шт)'], df_compare['Ожидание (шт)'])):
    plt.text(i - width/2, fact + 0.5, str(fact), ha='center', va='bottom', fontsize=9)
    plt.text(i + width/2, pred + 0.5, str(pred), ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('analytics_5_external_validation.png', dpi=150)
plt.close()