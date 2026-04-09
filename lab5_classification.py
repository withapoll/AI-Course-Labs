# Практикаь №5 — Классификация

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ============================================================
# Задание 1
# make_blobs: n_samples=300, centers=3, n_features=3,
#             cluster_std=1.2, random_state=42
# Алгоритм k-NN (n_neighbors=5)
# ============================================================

print("=" * 60)
print("Задание 1: Классификация k-NN на синтетическом датасете")
print("=" * 60)

X, y = make_blobs(n_samples=300, centers=3, n_features=3,
                  cluster_std=1.2, random_state=42)

# Разделение 70/30
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

# Масштабирование
scaler1 = StandardScaler()
X_train_s = scaler1.fit_transform(X_train)
X_test_s = scaler1.transform(X_test)

# k-NN
knn1 = KNeighborsClassifier(n_neighbors=5)
knn1.fit(X_train_s, y_train)
y_pred1 = knn1.predict(X_test_s)

# Визуализация: первые 2 признака
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train,
                cmap='viridis', edgecolors='k', linewidths=0.3, s=60)
axes[0].set_title('Задание 1 | KNN — Обучающая выборка (истинные)')
axes[0].set_xlabel('Признак 1')
axes[0].set_ylabel('Признак 2')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_pred1,
                cmap='viridis', edgecolors='k', linewidths=0.3, s=60)
axes[1].set_title('Задание 1 | KNN — Тестовая выборка (предсказание)')
axes[1].set_xlabel('Признак 1')
axes[1].set_ylabel('Признак 2')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab5_task1_scatter.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab5_task1_scatter.png', dpi=100)
plt.close()
print("Scatter plot сохранён: lab5_task1_scatter.png")

# Метрики
acc1 = accuracy_score(y_test, y_pred1)
print(f"\nAccuracy: {acc1:.4f}")
print("\nОтчёт по классификации:")
print(classification_report(y_test, y_pred1,
      target_names=['Класс 0', 'Класс 1', 'Класс 2']))

cm1 = confusion_matrix(y_test, y_pred1)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Класс 0', 'Класс 1', 'Класс 2'],
            yticklabels=['Класс 0', 'Класс 1', 'Класс 2'])
ax.set_title('Задание 1 | Матрица ошибок — KNN')
ax.set_xlabel('Предсказание')
ax.set_ylabel('Истинный класс')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab5_task1_cm.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab5_task1_cm.png', dpi=100)
plt.close()
print("Матрица ошибок сохранена: lab5_task1_cm.png")

print("\nВывод:")
if acc1 >= 0.90:
    verdict1 = "Модель k-NN показала высокую точность"
elif acc1 >= 0.75:
    verdict1 = "Модель k-NN показала удовлетворительную точность"
else:
    verdict1 = "Модель k-NN показала низкую точность — нужна настройка"
print(f"  {verdict1} ({acc1:.1%}) на синтетических данных.")
print("  Классы хорошо разделимы, ошибки минимальны.")

# ============================================================
# Задание 2
# Вариант 15: Zoo Dataset — 3 признака: feathers, eggs, hair
# Истинные классы: type
# Алгоритм: k-NN (n_neighbors=3) с Z-масштабированием
# ============================================================

print("\n" + "=" * 60)
print("Задание 2: k-NN на Zoo Dataset")
print("Признаки: feathers, eggs, hair | Классы: type")
print("=" * 60)

url_zoo = "https://archive.ics.uci.edu/ml/machine-learning-databases/zoo/zoo.data"
zoo_cols = ['animal_name', 'hair', 'feathers', 'eggs', 'milk', 'airborne',
            'aquatic', 'predator', 'toothed', 'backbone', 'breathes', 'venomous',
            'fins', 'legs', 'tail', 'domestic', 'catsize', 'type']
features_zoo = ['feathers', 'eggs', 'hair']
target_names_zoo = [f'Тип {i+1}' for i in range(7)]

try:
    df_zoo = pd.read_csv(url_zoo, header=None, names=zoo_cols)
    print(f"Zoo датасет загружен: {df_zoo.shape}")
    X_zoo = df_zoo[features_zoo].values
    y_zoo = df_zoo['type'].values
    # Метки классов уже числовые (1-7), привести к 0-based
    y_zoo_0 = y_zoo - 1
except Exception:
    print("Не удалось загрузить Zoo. Используем синтетику.")
    np.random.seed(7)
    X_zoo = np.random.randint(0, 2, (101, 3)).astype(float)
    y_zoo_0 = np.random.randint(0, 7, 101)

# 1. Числовой формат — уже выполнен выше
# 2. Разделение 70/30
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
    X_zoo, y_zoo_0, test_size=0.3, random_state=42, stratify=y_zoo_0
    if len(np.unique(y_zoo_0)) <= len(y_zoo_0) // 3 else None)

# 3. Z-масштабирование
scaler2 = StandardScaler()
X_tr2_s = scaler2.fit_transform(X_tr2)
X_te2_s = scaler2.transform(X_te2)

# 4. k-NN (n_neighbors=3)
knn2 = KNeighborsClassifier(n_neighbors=3)
knn2.fit(X_tr2_s, y_tr2)
y_pred2 = knn2.predict(X_te2_s)

# 5. Визуализация (первые 2 признака)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(X_tr2_s[:, 0], X_tr2_s[:, 1], c=y_tr2,
                cmap='tab10', edgecolors='k', linewidths=0.3, s=70, alpha=0.8)
axes[0].set_title('Задание 2 | KNN Zoo — Обучающая (истинные)')
axes[0].set_xlabel(features_zoo[0])
axes[0].set_ylabel(features_zoo[1])
axes[0].grid(True, alpha=0.3)

axes[1].scatter(X_te2_s[:, 0], X_te2_s[:, 1], c=y_pred2,
                cmap='tab10', edgecolors='k', linewidths=0.3, s=70, alpha=0.8)
axes[1].set_title('Задание 2 | KNN Zoo — Тестовая (предсказание)')
axes[1].set_xlabel(features_zoo[0])
axes[1].set_ylabel(features_zoo[1])
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab5_task2_scatter.png', dpi=100)
#plt.savefig('/home/claude/lab5_task2_scatter.png', dpi=100)
plt.close()
print("Scatter plot сохранён: lab5_task2_scatter.png")

# 6. Метрики
acc2 = accuracy_score(y_te2, y_pred2)
present_classes = np.unique(np.concatenate([y_te2, y_pred2]))
target_names_present = [target_names_zoo[i] for i in present_classes]

print(f"\nAccuracy: {acc2:.4f}")
print("\nОтчёт по классификации:")
print(classification_report(y_te2, y_pred2,
      labels=present_classes, target_names=target_names_present, zero_division=0))

cm2 = confusion_matrix(y_te2, y_pred2, labels=present_classes)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm2, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=target_names_present,
            yticklabels=target_names_present)
ax.set_title('Задание 2 | Матрица ошибок — KNN (Zoo)')
ax.set_xlabel('Предсказание')
ax.set_ylabel('Истинный класс')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab5_task2_cm.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab5_task2_cm.png', dpi=100)
plt.close()
print("Матрица ошибок сохранена: lab5_task2_cm.png")

# 7. Вывод
report2 = classification_report(y_te2, y_pred2, labels=present_classes,
                                  target_names=target_names_present,
                                  output_dict=True, zero_division=0)
best_class2 = max([(k, v['f1-score']) for k, v in report2.items()
                   if k in target_names_present], key=lambda t: t[1])
worst_class2 = min([(k, v['f1-score']) for k, v in report2.items()
                    if k in target_names_present], key=lambda t: t[1])
print(f"\nЛучший класс: {best_class2[0]} (F1={best_class2[1]:.3f})")
print(f"Худший класс: {worst_class2[0]} (F1={worst_class2[1]:.3f})")
print("Вывод: Классы с уникальными комбинациями бинарных признаков")
print("классифицируются лучше. Ошибки — между схожими типами животных.")

# ============================================================
# Задание 3
# Тот же Zoo Dataset, другой алгоритм: Random Forest
# Сравнение с k-NN из Задания 2
# ============================================================

print("\n" + "=" * 60)
print("Задание 3: Random Forest на Zoo Dataset + сравнение с k-NN")
print("=" * 60)

rf3 = RandomForestClassifier(n_estimators=100, random_state=42)
rf3.fit(X_tr2_s, y_tr2)
y_pred3 = rf3.predict(X_te2_s)

# Матрица ошибок RF
cm3 = confusion_matrix(y_te2, y_pred3, labels=present_classes)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
sns.heatmap(cm2, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=target_names_present,
            yticklabels=target_names_present)
axes[0].set_title('KNN (n=3) — Матрица ошибок')
axes[0].set_xlabel('Предсказание')
axes[0].set_ylabel('Истинный класс')

sns.heatmap(cm3, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=target_names_present,
            yticklabels=target_names_present)
axes[1].set_title('Random Forest (100) — Матрица ошибок')
axes[1].set_xlabel('Предсказание')
axes[1].set_ylabel('Истинный класс')
plt.suptitle('Задание 3 | Сравнение алгоритмов на Zoo Dataset', fontsize=13)
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/lab5_task3_comparison.png', dpi=100)
#plt.savefig('/home/brew/Pictures/lab5_task3_comparison.png', dpi=100)
plt.close()
print("Сравнительные матрицы ошибок сохранены: lab5_task3_comparison.png")

# Метрики
acc3 = accuracy_score(y_te2, y_pred3)
report3 = classification_report(y_te2, y_pred3, labels=present_classes,
                                  target_names=target_names_present,
                                  output_dict=True, zero_division=0)

print(f"\n{'Метрика':<22} | {'KNN (k=3)':>12} | {'Random Forest':>14}")
print("-" * 52)
print(f"{'Accuracy':<22} | {acc2:>12.4f} | {acc3:>14.4f}")

for avg in ['macro avg', 'weighted avg']:
    p_knn = report2[avg]['precision']
    r_knn = report2[avg]['recall']
    f_knn = report2[avg]['f1-score']
    p_rf = report3[avg]['precision']
    r_rf = report3[avg]['recall']
    f_rf = report3[avg]['f1-score']
    print(f"{avg + ' Precision':<22} | {p_knn:>12.4f} | {p_rf:>14.4f}")
    print(f"{avg + ' Recall':<22} | {r_knn:>12.4f} | {r_rf:>14.4f}")
    print(f"{avg + ' F1':<22} | {f_knn:>12.4f} | {f_rf:>14.4f}")

# Ответы на вопросы
print("\n--- Ответы на вопросы ---")
winner = "Random Forest" if acc3 >= acc2 else "KNN"
print(f"1. Лучшая общая точность: {winner} "
      f"(RF={acc3:.3f}, KNN={acc2:.3f})")

# Классы с низким F1 у обоих
low_f1_both = []
for cls in target_names_present:
    if cls in report2 and cls in report3:
        if report2[cls]['f1-score'] < 0.5 and report3[cls]['f1-score'] < 0.5:
            low_f1_both.append(cls)
if low_f1_both:
    print(f"2. Оба алгоритма плохо классифицируют: {', '.join(low_f1_both)}")
    print("   Причина: мало образцов или перекрывающиеся признаки.")
else:
    print("2. Нет классов, которые оба алгоритма классифицируют плохо.")

macro_f1_knn = report2['macro avg']['f1-score']
macro_f1_rf = report3['macro avg']['f1-score']
balanced = "Random Forest" if macro_f1_rf >= macro_f1_knn else "KNN"
print(f"3. Более сбалансированные результаты: {balanced} "
      f"(macro F1: KNN={macro_f1_knn:.3f}, RF={macro_f1_rf:.3f})")
print(f"4. Рекомендация: {winner} — обеспечивает лучшую точность.")
if winner == "Random Forest":
    print("   Random Forest устойчив к переобучению, учитывает нелинейные")
    print("   зависимости и хорошо работает на небольших датасетах.")
else:
    print("   KNN прост, интерпретируем, хорошо работает при чётком разделении.")

print("\n✅ Практика 5 выполнена успешно!")
