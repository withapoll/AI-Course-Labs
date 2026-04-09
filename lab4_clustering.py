# Практика №4 — Кластеризация (k-means)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ============================================================
# Задание 1
# make_blobs: n_samples=500, centers=4, cluster_std=1.0, random_state=42
# ============================================================

print("=" * 60)
print("Задание 1: k-means на синтетическом датасете (make_blobs)")
print("=" * 60)

X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=1.0, random_state=42)

# 1. Scatter plot с истинными метками
fig, ax = plt.subplots(figsize=(7, 5))
scatter = ax.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', s=25, alpha=0.8)
ax.set_title('Задание 1 | Исходные данные (истинные метки)')
ax.set_xlabel('Признак 1')
ax.set_ylabel('Признак 2')
plt.colorbar(scatter, ax=ax, label='Кластер')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task1_original.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task1_original.png', dpi=100)
plt.close()
print("График 1 (исходные данные) сохранён: lab4_task1_original.png")

# 2. k-means с n_clusters=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)
centers = kmeans.cluster_centers_

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis', s=25, alpha=0.8)
ax.scatter(centers[:, 0], centers[:, 1],
           marker='X', c='red', s=200, edgecolors='black', linewidths=1.5,
           zorder=10, label='Центры кластеров')
ax.set_title('Задание 1 | Результат k-means (k=4)')
ax.set_xlabel('Признак 1')
ax.set_ylabel('Признак 2')
ax.legend()
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task1_kmeans.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task1_kmeans.png', dpi=100)
plt.close()
print("График 2 (результат k-means) сохранён: lab4_task1_kmeans.png")

# 3. WCSS и силуэтный коэффициент
wcss = kmeans.inertia_
sil = silhouette_score(X, y_kmeans)
print(f"\nWCSS (инерция): {wcss:.2f}")
print(f"Силуэтный коэффициент: {sil:.4f}")
if sil > 0.7:
    quality = "отличная кластеризация"
elif sil > 0.5:
    quality = "хорошая кластеризация"
elif sil > 0.25:
    quality = "удовлетворительная кластеризация"
else:
    quality = "неудовлетворительная кластеризация"
print(f"Интерпретация: {quality}")

# 4. Метод локтя (k от 2 до 8)
wcss_list = []
k_range = range(2, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    wcss_list.append(km.inertia_)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(list(k_range), wcss_list, marker='o', linestyle='--', color='steelblue', linewidth=2)
ax.set_title('Задание 1 | Метод локтя (k от 2 до 8)')
ax.set_xlabel('Количество кластеров (k)')
ax.set_ylabel('WCSS (инерция)')
ax.grid(True, alpha=0.3)
# Отметим оптимальный k
deltas = np.diff(wcss_list)
delta2 = np.diff(deltas)
opt_k = list(k_range)[np.argmin(delta2) + 2]
ax.axvline(x=opt_k, color='red', linestyle=':', linewidth=1.5, label=f'Оптимальный k={opt_k}')
ax.legend()
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task1_elbow.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task1_elbow.png', dpi=100)
plt.close()
print(f"График 3 (метод локтя) сохранён: lab4_task1_elbow.png")
print(f"Оптимальное количество кластеров (по методу локтя): {opt_k}")

# ============================================================
# Задание 2
# k-means для k = 2..8, WCSS и силуэт для каждого k
# ============================================================

print("\n" + "=" * 60)
print("Задание 2: Сравнение WCSS и силуэта для k = 2..8")
print("=" * 60)

wcss_values = []
sil_values = []
k_range2 = range(2, 9)

print(f"{'k':>4} | {'WCSS':>12} | {'Силуэт':>10}")
print("-" * 32)
for k in k_range2:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    w = km.inertia_
    s = silhouette_score(X, labels)
    wcss_values.append(w)
    sil_values.append(s)
    print(f"{k:>4} | {w:>12.2f} | {s:>10.4f}")

# Два графика рядом
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(list(k_range2), wcss_values, marker='o', linestyle='--',
             color='steelblue', linewidth=2)
axes[0].set_title('Метод локтя (WCSS)')
axes[0].set_xlabel('k')
axes[0].set_ylabel('WCSS')
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_range2), sil_values, marker='s', linestyle='--',
             color='coral', linewidth=2)
axes[1].set_title('Силуэтный коэффициент')
axes[1].set_xlabel('k')
axes[1].set_ylabel('Силуэт')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Задание 2 | Сравнение метрик k-means', fontsize=13)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task2_metrics.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task2_metrics.png', dpi=100)
plt.close()
print("График (метрики) сохранён: lab4_task2_metrics.png")

best_k_wcss = list(k_range2)[np.argmin(np.diff(wcss_values)) + 1]
best_k_sil = list(k_range2)[np.argmax(sil_values)]
print(f"\nОптимальный k по методу локтя (WCSS):     {best_k_wcss}")
print(f"Оптимальный k по силуэтному коэффициенту: {best_k_sil}")
if best_k_wcss == best_k_sil:
    print("→ Оба метода совпадают — выбираем k =", best_k_wcss)
else:
    print(f"→ Методы не совпадают. Рекомендуем k={best_k_sil} "
          f"(силуэт более интерпретируем).")

# ============================================================
# Задание 3
# Вариант 15: Zoo dataset
# Признак 1: feathers (столбец 3), Признак 2: eggs (столбец 4)
# Истинные классы: type (столбец 18)
# ============================================================

print("\n" + "=" * 60)
print("Задание 3: Кластеризация — Zoo Dataset")
print("Признаки: feathers, eggs | Классы: type")
print("=" * 60)

url_zoo = "https://archive.ics.uci.edu/ml/machine-learning-databases/zoo/zoo.data"
zoo_cols = ['animal_name', 'hair', 'feathers', 'eggs', 'milk', 'airborne',
            'aquatic', 'predator', 'toothed', 'backbone', 'breathes', 'venomous',
            'fins', 'legs', 'tail', 'domestic', 'catsize', 'type']
try:
    df_zoo = pd.read_csv(url_zoo, header=None, names=zoo_cols)
    print(f"Zoo датасет загружен: {df_zoo.shape}")
    X_zoo = df_zoo[['feathers', 'eggs']].values
    y_zoo_true = df_zoo['type'].values
    n_classes_zoo = len(np.unique(y_zoo_true))
    print(f"Число истинных классов: {n_classes_zoo}")
except Exception:
    print("Не удалось загрузить Zoo. Используем синтетику.")
    np.random.seed(7)
    X_zoo = np.random.randint(0, 2, (101, 2)).astype(float)
    y_zoo_true = np.random.randint(1, 8, 101)
    n_classes_zoo = 7

# 2. Z-масштабирование
scaler_zoo = StandardScaler()
X_zoo_scaled = scaler_zoo.fit_transform(X_zoo)
print("\nПояснение Z-масштабирования:")
print("  k-means использует евклидово расстояние. Если признаки имеют")
print("  разные масштабы (например, длина в см и вес в кг), доминирует")
print("  признак с большим разбросом. Z-масштабирование приводит все")
print("  признаки к единому масштабу (среднее=0, ст.откл.=1).")

# 3. Scatter plot истинных классов
fig, ax = plt.subplots(figsize=(7, 5))
scatter_z = ax.scatter(X_zoo[:, 0], X_zoo[:, 1],
                       c=y_zoo_true, cmap='tab10', s=60, alpha=0.8, edgecolors='k', linewidths=0.4)
ax.set_title('Задание 3 | Zoo: Истинные классы')
ax.set_xlabel('feathers')
ax.set_ylabel('eggs')
plt.colorbar(scatter_z, ax=ax, label='Тип животного')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task3_original.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task3_original.png', dpi=100)
plt.close()
print("График (истинные классы) сохранён: lab4_task3_original.png")

# 4. k-means с числом кластеров = числу истинных классов
kmeans_zoo = KMeans(n_clusters=n_classes_zoo, random_state=42, n_init=10)
y_zoo_kmeans = kmeans_zoo.fit_predict(X_zoo_scaled)
centers_zoo_scaled = kmeans_zoo.cluster_centers_
centers_zoo_orig = scaler_zoo.inverse_transform(centers_zoo_scaled)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_zoo[:, 0], X_zoo[:, 1], c=y_zoo_kmeans,
           cmap='tab10', s=60, alpha=0.8, edgecolors='k', linewidths=0.4)
ax.scatter(centers_zoo_orig[:, 0], centers_zoo_orig[:, 1],
           marker='X', c='red', s=200, edgecolors='black', linewidths=1.5,
           zorder=10, label='Центры')
ax.set_title(f'Задание 3 | Zoo: k-means (k={n_classes_zoo})')
ax.set_xlabel('feathers')
ax.set_ylabel('eggs')
ax.legend()
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task3_kmeans.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task3_kmeans.png', dpi=100)
plt.close()
print("График (k-means) сохранён: lab4_task3_kmeans.png")

# 5. Метрики
if len(np.unique(y_zoo_kmeans)) > 1:
    wcss_zoo = kmeans_zoo.inertia_
    sil_zoo = silhouette_score(X_zoo_scaled, y_zoo_kmeans)
    print(f"\nWCSS = {wcss_zoo:.4f}")
    print(f"Силуэтный коэффициент = {sil_zoo:.4f}")
    if sil_zoo > 0.7:
        q_zoo = "отличная"
    elif sil_zoo > 0.5:
        q_zoo = "хорошая"
    elif sil_zoo > 0.25:
        q_zoo = "удовлетворительная"
    else:
        q_zoo = "неудовлетворительная"
    print(f"Качество кластеризации: {q_zoo}")

# 6. Метод локтя для Zoo
wcss_zoo_list = []
k_range_zoo = range(2, 11)
for k in k_range_zoo:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_zoo_scaled)
    wcss_zoo_list.append(km.inertia_)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(list(k_range_zoo), wcss_zoo_list, marker='o', linestyle='--',
        color='steelblue', linewidth=2)
ax.axvline(x=n_classes_zoo, color='red', linestyle=':', linewidth=1.5,
           label=f'Истинное число классов = {n_classes_zoo}')
ax.set_title('Задание 3 | Zoo: Метод локтя (k=2..10)')
ax.set_xlabel('k')
ax.set_ylabel('WCSS')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab4_task3_elbow.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab4_task3_elbow.png', dpi=100)
plt.close()
print("График (метод локтя) сохранён: lab4_task3_elbow.png")

# 7. Сравнение
deltas_zoo = np.diff(wcss_zoo_list)
d2_zoo = np.diff(deltas_zoo)
opt_k_zoo = list(k_range_zoo)[np.argmin(d2_zoo) + 2]
print(f"\nОптимальный k (метод локтя): {opt_k_zoo}")
print(f"Истинное число классов:      {n_classes_zoo}")
if opt_k_zoo == n_classes_zoo:
    print("→ Совпадение с истинным числом классов!")
else:
    print(f"→ Расхождение: Δk = {abs(opt_k_zoo - n_classes_zoo)}")
    print("  Причина: Признаки feathers и eggs — бинарные (0/1),")
    print("  поэтому точки образуют только 4 комбинации. k-means")
    print("  не может найти 7 чётко разделимых кластеров в 2D.")

print("\n✅ Практика 4 выполнена успешно!")
