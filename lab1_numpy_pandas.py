# Практика №1 — NumPy и Pandas

import numpy as np
import pandas as pd
from sklearn import preprocessing

# ============================================================
# РАЗДЕЛ 1: NumPy
# ============================================================

print("=" * 60)
print("РАЗДЕЛ 1: NumPy")
print("=" * 60)

# --- Задание 1.3.1 ---
print("\n--- Задание 1.3.1: 8x8 матрица в шахматном порядке ---")
chess = np.zeros((8, 8), dtype=int)
chess[1::2, ::2] = 1
chess[::2, 1::2] = 1
print(chess)

# --- Задание 1.3.2 ---
print("\n--- Задание 1.3.2: 5x5 матрица со значениями в строках от 0 до 4 ---")
m = np.arange(5) * np.ones((5, 1), dtype=int)
print(m.astype(int))

# --- Задание 1.3.3 ---
print("\n--- Задание 1.3.3: Массив 3x3x3 со случайными значениями ---")
arr_3d = np.random.random((3, 3, 3))
print(arr_3d)

# --- Задание 1.3.4 ---
print("\n--- Задание 1.3.4: Матрица с 0 внутри и 1 на границах ---")
border = np.ones((6, 6), dtype=int)
border[1:-1, 1:-1] = 0
print(border)

# --- Задание 1.3.5 ---
print("\n--- Задание 1.3.5: Массив отсортированный по убыванию ---")
arr = np.array([3, 1, 7, 2, 9, 4, 6, 5, 8])
arr_desc = np.sort(arr)[::-1]
print("Исходный:", arr)
print("По убыванию:", arr_desc)

# --- Задание 1.3.6 ---
print("\n--- Задание 1.3.6: Матрица — форма, размер, размерность ---")
mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
print("Матрица:\n", mat)
print("Форма (shape):", mat.shape)
print("Размер (size):", mat.size)
print("Размерность (ndim):", mat.ndim)

# ============================================================
# РАЗДЕЛ 2: Pandas
# ============================================================

print("\n" + "=" * 60)
print("РАЗДЕЛ 2: Pandas")
print("=" * 60)

# --- Задание 2.3.1 ---
print("\n--- Задание 2.3.1: Евклидово расстояние между двумя Series ---")
a = pd.Series([1, 2, 3, 4, 5])
b = pd.Series([5, 4, 3, 2, 1])
distance = np.sqrt(((a - b) ** 2).sum())
print(f"Series a: {a.values}")
print(f"Series b: {b.values}")
print(f"Евклидово расстояние: {distance:.4f}")

# --- Задание 2.3.2 ---
print("\n--- Задание 2.3.2: Загрузка датасета (sklearn built-in Iris) ---")
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=['sepal_length_cm', 'sepal_width_cm',
                                       'petal_length_cm', 'petal_width_cm'])
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
print("Первые 5 строк датасета Iris:")
print(df.head())

# --- Задание 2.3.3 ---
print("\n--- Задание 2.3.3: Анализ фрейма данных (примеры 2.2.5–2.2.7) ---")
print("\nПервые 2 строки (head):")
print(df.head(2))
print("\nПоследние 3 строки (tail):")
print(df.tail(3))
print("\nФорма датасета:", df.shape)
print("\nОписательная статистика:")
print(df.describe())
print("\nСтроки 1-3 (iloc[1:4]):")
print(df.iloc[1:4])
print("\nФильтрация: только setosa:")
print(df[df['species'] == 'setosa'].head(3))

# ============================================================
# РАЗДЕЛ 3: Нормализация данных
# ============================================================

print("\n" + "=" * 60)
print("РАЗДЕЛ 3: Нормализация данных")
print("=" * 60)

# --- Задание 3.3.2 ---
print("\n--- Задание 3.3.2: Нормализация признаков датасета Iris ---")
from sklearn.datasets import load_iris as _load_iris
_iris = _load_iris()
df_iris = pd.DataFrame(_iris.data, columns=['sepal_length_cm', 'sepal_width_cm',
                                              'petal_length_cm', 'petal_width_cm'])

# Минимакс для первого признака (sepal_length_cm)
minmax_scaler = preprocessing.MinMaxScaler()
df_iris['sepal_length_cm_minmax'] = minmax_scaler.fit_transform(
    df_iris[['sepal_length_cm']]
)

# Z-масштабирование для второго признака (sepal_width_cm)
standard_scaler = preprocessing.StandardScaler()
df_iris['sepal_width_cm_z'] = standard_scaler.fit_transform(
    df_iris[['sepal_width_cm']]
)

print("Исходные значения (первые 5 строк):")
print(df_iris[['sepal_length_cm', 'sepal_width_cm']].head())
print("\nПосле нормализации (первые 5 строк):")
print(df_iris[['sepal_length_cm_minmax', 'sepal_width_cm_z']].head())
print(f"\nMinMax sepal_length_cm: min={df_iris['sepal_length_cm_minmax'].min():.4f}, "
      f"max={df_iris['sepal_length_cm_minmax'].max():.4f}")
print(f"Z-scale sepal_width_cm:  mean={df_iris['sepal_width_cm_z'].mean():.4f}, "
      f"std={df_iris['sepal_width_cm_z'].std():.4f}")

print("\n✅ Практика 1 выполнена успешно!")
