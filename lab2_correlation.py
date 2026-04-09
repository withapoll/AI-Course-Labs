# Практика №2 — Корреляционный анализ

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# ============================================================
# Задание 1.3.1
# Массивы a = [10,20,30,40,50], b = [5,15,25,35,45]
# Корреляция Пирсона вручную и через NumPy
# ============================================================

print("=" * 60)
print("Задание 1.3.1: Корреляция Пирсона вручную и через NumPy")
print("=" * 60)

a = np.array([10, 20, 30, 40, 50])
b = np.array([5, 15, 25, 35, 45])

# Вручную
cov_ab = np.mean((a - np.mean(a)) * (b - np.mean(b)))
std_a = np.std(a)
std_b = np.std(b)
r_manual = cov_ab / (std_a * std_b)

# NumPy
corr_matrix = np.corrcoef(a, b)
r_numpy = corr_matrix[0, 1]

print(f"Ковариация: {cov_ab:.4f}")
print(f"Ст. откл. a: {std_a:.4f}, Ст. откл. b: {std_b:.4f}")
print(f"Корреляция Пирсона (вручную): {r_manual:.6f}")
print(f"Корреляция Пирсона (NumPy):   {r_numpy:.6f}")
print("Объяснение: Корреляция = 1.0 — идеальная положительная линейная зависимость.")
print("b = a - 5, т.е. b строго пропорционально a → r = 1.")

# Визуализация
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(a, b, color='steelblue', s=80, zorder=5)
ax.plot(a, b, color='coral', linewidth=1.5, linestyle='--', label='Линейная связь')
ax.set_title(f'Задание 1.3.1 | r = {r_numpy:.4f}')
ax.set_xlabel('a')
ax.set_ylabel('b')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab2_task1_plot.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab2_task1_plot.png', dpi=100) #for linux
plt.close()
print("График сохранён: lab2_task1_plot.png")

# ============================================================
# Задание 1.3.2
# Смоделированные данные с шумом: x = np.arange(10), y = 2*x + шум
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.3.2: Корреляция для данных с шумом")
print("=" * 60)

np.random.seed(42)
x = np.arange(10)
y = 2 * x + np.random.normal(0, 1, 10)

corr_noise, p_val_noise = pearsonr(x, y)
print(f"x: {x}")
print(f"y: {np.round(y, 3)}")
print(f"Корреляция Пирсона: {corr_noise:.4f}")
print(f"p-value: {p_val_noise:.6f}")
if p_val_noise < 0.05:
    print("Вывод: Корреляция статистически ЗНАЧИМА (p < 0.05).")
else:
    print("Вывод: Корреляция статистически НЕ значима (p >= 0.05).")
print("Интерпретация: Высокая положительная корреляция, несмотря на шум,")
print("так как линейная зависимость y ≈ 2x доминирует.")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(x, y, color='steelblue', s=80, zorder=5, label='Данные с шумом')
z = np.polyfit(x, y, 1)
p_fit = np.poly1d(z)
ax.plot(x, p_fit(x), color='coral', linewidth=2, label=f'Линия тренда (r={corr_noise:.3f})')
ax.set_title('Задание 1.3.2 | Данные с шумом: y = 2x + ε')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab2_task2_plot.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab2_task2_plot.png', dpi=100)
plt.close()
print("График сохранён: lab2_task2_plot.png")

# ============================================================
# Задание 1.3.3
# Вариант 15 — MAGIC Gamma Telescope
# Признаки: fLength (столбец №1) и fWidth (столбец №2)
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.3.3: MAGIC Gamma Telescope — корреляция fLength и fWidth")
print("=" * 60)

url_magic = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"
col_names = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1',
             'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
try:
    df_magic = pd.read_csv(url_magic, header=None, names=col_names)
    print(f"Датасет загружен: {df_magic.shape[0]} строк, {df_magic.shape[1]} столбцов")
    x_m = df_magic['fLength'].values
    y_m = df_magic['fWidth'].values
except Exception:
    print("Не удалось загрузить датасет. Используем синтетические данные.")
    np.random.seed(0)
    x_m = np.random.normal(30, 10, 500)
    y_m = 0.6 * x_m + np.random.normal(0, 5, 500)

# 1. Визуализация
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(x_m[:500], y_m[:500], alpha=0.4, s=15, color='steelblue')
ax.set_title('Задание 1.3.3 | MAGIC Gamma Telescope: fLength vs fWidth')
ax.set_xlabel('fLength')
ax.set_ylabel('fWidth')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab2_task3_scatter.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab2_task3_scatter.png', dpi=100)
plt.close()
print("Точечный график сохранён: lab2_task3_scatter.png")

# 2. Статистическая оценка коэффициента корреляции
corr_m, p_m = pearsonr(x_m, y_m)
print(f"\nКоэффициент корреляции Пирсона: {corr_m:.4f}")
print(f"p-value: {p_m:.2e}")

# 3. Проверка гипотезы о некоррелированности
alpha = 0.05
print(f"\nПроверка гипотезы H0: ρ = 0 (уровень значимости α = {alpha})")
if p_m < alpha:
    print(f"p-value = {p_m:.2e} < α = {alpha}")
    print("→ Отвергаем H0. Корреляция СТАТИСТИЧЕСКИ ЗНАЧИМА.")
    if corr_m > 0.7:
        strength = "сильная положительная"
    elif corr_m > 0.3:
        strength = "умеренная положительная"
    elif corr_m > 0:
        strength = "слабая положительная"
    elif corr_m > -0.3:
        strength = "слабая отрицательная"
    elif corr_m > -0.7:
        strength = "умеренная отрицательная"
    else:
        strength = "сильная отрицательная"
    print(f"→ Связь: {strength} (r = {corr_m:.4f})")
else:
    print(f"p-value = {p_m:.2e} ≥ α = {alpha}")
    print("→ Нет оснований отвергнуть H0. Корреляция не значима.")

print("\n✅ Практика 2 выполнена успешно!")
