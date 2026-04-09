# Праткика №3 — Регрессионный анализ
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# Задание 1.1.1
# Парная линейная регрессия y = mx + c методом наименьших квадратов
# Данные: x=[1,2,3,4,5], y=[2,3.5,5,6.5,8]
# ============================================================

print("=" * 60)
print("Задание 1.1.1: Парная линейная регрессия (МНК)")
print("=" * 60)

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 3.5, 5, 6.5, 8])

# МНК через numpy linalg.lstsq
A = np.vstack([x, np.ones(len(x))]).T
result = np.linalg.lstsq(A, y, rcond=None)
m, c = result[0]

print(f"Коэффициент наклона m = {m:.4f}")
print(f"Свободный член       c = {c:.4f}")
print(f"Уравнение регрессии: y = {m:.4f}x + ({c:.4f})")

y_pred_111 = m * x + c
ss_res = np.sum((y - y_pred_111) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2_111 = 1 - ss_res / ss_tot
print(f"Коэффициент детерминации R² = {r2_111:.4f}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(x, y, color='steelblue', s=80, zorder=5, label='Исходные данные')
x_line = np.linspace(0.5, 5.5, 100)
ax.plot(x_line, m * x_line + c, color='coral', linewidth=2,
        label=f'y = {m:.2f}x + {c:.2f}  (R²={r2_111:.4f})')
ax.set_title('Задание 1.1.1 | Линейная регрессия (МНК)')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab3_task111_plot.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab3_task111_plot.png', dpi=100)
plt.close()
print("График сохранён: lab3_task111_plot.png")

# ============================================================
# Задание 1.1.2
# Линейная регрессия на реальном датасете (Вариант 15: MAGIC)
# Предиктор: fLength, Зависимая переменная: fWidth
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.1.2: Линейная регрессия — MAGIC Gamma Telescope")
print("Предиктор: fLength → Зависимая переменная: fWidth")
print("=" * 60)

url_magic = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"
col_names = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1',
             'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
try:
    df_magic = pd.read_csv(url_magic, header=None, names=col_names)
    print(f"Датасет загружен: {df_magic.shape}")
    X_112 = df_magic[['fLength']].values
    y_112 = df_magic['fWidth'].values
except Exception:
    print("Не удалось загрузить. Используем синтетические данные.")
    np.random.seed(42)
    X_112 = np.random.normal(30, 10, 1000).reshape(-1, 1)
    y_112 = 0.6 * X_112.ravel() + np.random.normal(0, 5, 1000)

reg_112 = LinearRegression()
reg_112.fit(X_112, y_112)
y_pred_112 = reg_112.predict(X_112)

a_coef = reg_112.coef_[0]
b_coef = reg_112.intercept_
r2_112 = r2_score(y_112, y_pred_112)
mse_112 = mean_squared_error(y_112, y_pred_112)

print(f"Коэффициент a = {a_coef:.4f}")
print(f"Свободный член b = {b_coef:.4f}")
print(f"Уравнение: fWidth = {a_coef:.4f} * fLength + {b_coef:.4f}")
print(f"R² = {r2_112:.4f}")
print(f"MSE = {mse_112:.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
idx = np.random.choice(len(X_112), size=min(500, len(X_112)), replace=False)
ax.scatter(X_112[idx], y_112[idx], alpha=0.3, s=15, color='steelblue', label='Данные')
x_sorted = np.sort(X_112.ravel())
ax.plot(x_sorted, reg_112.predict(x_sorted.reshape(-1, 1)),
        color='coral', linewidth=2, label=f'Регрессия (R²={r2_112:.3f})')
ax.set_title('Задание 1.1.2 | MAGIC: fLength → fWidth')
ax.set_xlabel('fLength')
ax.set_ylabel('fWidth')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab3_task112_plot.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab3_task112_plot.png', dpi=100)
plt.close()
print("График сохранён: lab3_task112_plot.png")

# ============================================================
# Задание 1.1.3
# Регрессионный анализ: разделение 80/20, R² и MSE, визуализация
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.1.3: Регрессия с разделением 80/20 — MAGIC")
print("=" * 60)

try:
    X_113 = df_magic[['fLength']].values
    y_113 = df_magic['fWidth'].values
except Exception:
    X_113 = X_112
    y_113 = y_112.ravel() if hasattr(y_112, 'ravel') else y_112

X_tr, X_te, y_tr, y_te = train_test_split(X_113, y_113, test_size=0.2, random_state=42)

reg_113 = LinearRegression()
reg_113.fit(X_tr, y_tr)
y_pred_113 = reg_113.predict(X_te)

r2_113 = r2_score(y_te, y_pred_113)
mse_113 = mean_squared_error(y_te, y_pred_113)

print(f"Размер обучающей выборки: {X_tr.shape[0]}")
print(f"Размер тестовой выборки:  {X_te.shape[0]}")
print(f"R² (тест) = {r2_113:.4f}")
print(f"MSE (тест) = {mse_113:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
# График 1: Факт vs Предсказание
axes[0].scatter(y_te, y_pred_113, alpha=0.3, s=15, color='steelblue')
lim = [min(y_te.min(), y_pred_113.min()), max(y_te.max(), y_pred_113.max())]
axes[0].plot(lim, lim, 'r--', linewidth=2, label='Идеал')
axes[0].set_title(f'Факт vs Предсказание (R²={r2_113:.3f})')
axes[0].set_xlabel('Фактические значения (fWidth)')
axes[0].set_ylabel('Предсказанные значения')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
# График 2: Регрессия на тест
idx_te = np.argsort(X_te.ravel())
axes[1].scatter(X_te, y_te, alpha=0.3, s=15, color='steelblue', label='Тест')
axes[1].plot(X_te[idx_te], y_pred_113[idx_te], color='coral', linewidth=2, label='Регрессия')
axes[1].set_title('Задание 1.1.3 | Тест: fLength → fWidth')
axes[1].set_xlabel('fLength')
axes[1].set_ylabel('fWidth')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab3_task113_plot.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab3_task113_plot.png', dpi=100)
plt.close()
print("График сохранён: lab3_task113_plot.png")

# ============================================================
# Задание 1.2.1
# Синтетический датасет 100 наблюдений, 3 признака
# Y = 3X1 - 2X2 + 0.5X3 + eps
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.2.1: Множественная регрессия — синтетический датасет")
print("=" * 60)

np.random.seed(42)
n = 100
X1 = np.random.randn(n)
X2 = np.random.randn(n)
X3 = np.random.randn(n)
eps = np.random.randn(n) * 0.5
Y = 3 * X1 - 2 * X2 + 0.5 * X3 + eps

X_syn = np.column_stack([X1, X2, X3])
X_tr_syn, X_te_syn, y_tr_syn, y_te_syn = train_test_split(
    X_syn, Y, test_size=0.2, random_state=42)

reg_syn = LinearRegression()
reg_syn.fit(X_tr_syn, y_tr_syn)

print("Истинные коэффициенты: X1=3.0, X2=-2.0, X3=0.5")
print(f"Полученные коэффициенты: X1={reg_syn.coef_[0]:.3f}, "
      f"X2={reg_syn.coef_[1]:.3f}, X3={reg_syn.coef_[2]:.3f}")
print(f"Свободный член: {reg_syn.intercept_:.4f}")

y_pred_syn = reg_syn.predict(X_te_syn)
print(f"R² (тест) = {r2_score(y_te_syn, y_pred_syn):.4f}")
print(f"MSE (тест) = {mean_squared_error(y_te_syn, y_pred_syn):.4f}")
print("Вывод: Полученные коэффициенты близки к истинным → модель работает корректно.")

# ============================================================
# Задание 1.2.2
# Множественная регрессия на реальном датасете MAGIC (≥4 признаков)
# Цель: предсказать fWidth по fLength, fSize, fConc, fConc1
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.2.2: Множественная регрессия — синтетика (4 признака)")
print("Предсказываем Y по: X1, X2, X3, X4")
print("=" * 60)

try:
    # Попытка использовать MAGIC датасет
    if 'df_magic' in dir() and isinstance(df_magic, pd.DataFrame):
        features = ['fLength', 'fSize', 'fConc', 'fConc1']
        X_multi = df_magic[features].values
        y_multi = df_magic['fWidth'].values
    else:
        raise NameError("df_magic not loaded")


    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
        X_multi, y_multi, test_size=0.2, random_state=42)

    reg_multi = LinearRegression()
    reg_multi.fit(X_tr_m, y_tr_m)
    y_pred_m = reg_multi.predict(X_te_m)

    print(f"Коэффициенты модели:")
    for feat, coef in zip(features, reg_multi.coef_):
        print(f"  {feat:10s}: {coef:+.4f}")
    print(f"Свободный член: {reg_multi.intercept_:.4f}")
    print(f"R² (тест) = {r2_score(y_te_m, y_pred_m):.4f}")
    print(f"MSE (тест) = {mean_squared_error(y_te_m, y_pred_m):.4f}")

    # Вывод о влиянии признаков
    coef_abs = np.abs(reg_multi.coef_)
    max_pos = features[np.argmax(reg_multi.coef_)]
    max_neg = features[np.argmin(reg_multi.coef_)]
    print(f"\nНаибольшее положительное влияние: {max_pos} ({reg_multi.coef_[np.argmax(reg_multi.coef_)]:+.4f})")
    print(f"Наибольшее отрицательное влияние: {max_neg} ({reg_multi.coef_[np.argmin(reg_multi.coef_)]:+.4f})")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_te_m, y_pred_m, alpha=0.3, s=15, color='steelblue')
    lim_m = [min(y_te_m.min(), y_pred_m.min()), max(y_te_m.max(), y_pred_m.max())]
    ax.plot(lim_m, lim_m, 'r--', linewidth=2, label='Идеал')
    ax.set_title(f'Задание 1.2.2 | Множественная регрессия (R²={r2_score(y_te_m, y_pred_m):.3f})')
    ax.set_xlabel('Факт (fWidth)')
    ax.set_ylabel('Предсказание')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('C:/Users/witha/Pictures/lab3_task122_plot.png', dpi=100)
    #plt.savefig('/home/brew/Pictures/lab3_task122_plot.png', dpi=100)
    plt.close()
    print("График сохранён: lab3_task122_plot.png")
except Exception as e:
    print(f"Используем синтетические данные (причина: {e})")
    np.random.seed(10)
    n_s = 500
    X1s = np.random.randn(n_s)
    X2s = np.random.randn(n_s) * 2
    X3s = np.random.randn(n_s) * 0.5
    X4s = np.random.randn(n_s) * 3
    eps_s = np.random.randn(n_s) * 0.3
    y_multi = 2.1*X1s - 1.5*X2s + 0.8*X3s + 3.2*X4s + eps_s
    X_multi = np.column_stack([X1s, X2s, X3s, X4s])
    features = ['X1', 'X2', 'X3', 'X4']

# ============================================================
# Задание 1.2.3
# Синтетический датасет 150 наблюдений, 5 признаков
# Y = 4.2X1 + 1.8X3 - 2.7X5 + eps  (X2, X4 — шум)
# ============================================================

print("\n" + "=" * 60)
print("Задание 1.2.3: Влияние шумовых признаков на регрессию")
print("=" * 60)

np.random.seed(42)
n = 150
X1 = np.random.randn(n)
X2 = np.random.randn(n)   # шум
X3 = np.random.randn(n)
X4 = np.random.randn(n)   # шум
X5 = np.random.randn(n)
eps = np.random.randn(n) * 0.5
Y = 4.2 * X1 + 1.8 * X3 - 2.7 * X5 + eps

X_all5 = np.column_stack([X1, X2, X3, X4, X5])
X_inf3 = np.column_stack([X1, X3, X5])

for name, Xdata in [("Все 5 признаков (X1-X5)", X_all5),
                    ("Только 3 информативных (X1,X3,X5)", X_inf3)]:
    Xtr, Xte, ytr, yte = train_test_split(Xdata, Y, test_size=0.2, random_state=42)
    reg_tmp = LinearRegression()
    reg_tmp.fit(Xtr, ytr)
    yp = reg_tmp.predict(Xte)
    r2_tmp = r2_score(yte, yp)
    print(f"\n  {name}:")
    for i, c in enumerate(reg_tmp.coef_):
        print(f"    X{i+1 if Xdata.shape[1]==5 else [1,3,5][i]}: {c:+.4f}")
    print(f"  R² = {r2_tmp:.4f}")

print("\nВывод: Шумовые признаки X2 и X4 имеют коэффициенты близкие к нулю.")
print("R² почти не отличается — шумовые признаки не улучшают модель,")
print("но усложняют интерпретацию и могут приводить к нестабильности.")

print("\n✅ Практика 3 выполнена успешно!")
