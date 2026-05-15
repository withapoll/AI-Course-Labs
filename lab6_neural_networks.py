"""
Лабораторная работа №6 — Нейронные сети
Датасет: Breast Cancer Wisconsin (встроен в sklearn)
Задание 1.1: Персептрон (вручную + sklearn)
Задание 2.1: Многослойная нейронная сеть (с нуля + MLPClassifier)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Загрузка и подготовка данных
data = load_breast_cancer()
X = data.data          # 30 признаков
y_raw = data.target    # 0 = malignant, 1 = benign

# Для персептрона метки должны быть +1 / -1
y_perc = np.where(y_raw == 1, 1, -1)
# Для нейронной сети оставляем 0/1
y_nn = y_raw

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train_p, y_test_p = train_test_split(
    X_scaled, y_perc, test_size=0.2, random_state=42)

X_train_nn, X_test_nn, y_train_nn, y_test_nn = train_test_split(
    X_scaled, y_nn, test_size=0.2, random_state=42)

print("=" * 60)
print("Датасет: Breast Cancer Wisconsin")
print(f"Всего объектов: {X.shape[0]}, Признаков: {X.shape[1]}")
print(f"Классы: benign (1) = {np.sum(y_raw==1)}, malignant (0) = {np.sum(y_raw==0)}")
print("=" * 60)

#  ЗАДАНИЕ 1.1 — Персептрон

class MyPerceptron:
    def __init__(self, n_features, learning_rate=0.1):
        self.lr = learning_rate
        self.w = np.zeros(n_features)
        self.b = 0.0

    def _calc(self, x):
        return np.dot(self.w, x) + self.b

    def _sign(self, x):
        return 1 if self._calc(x) > 0 else -1

    def _learn(self, x, y_true):
        if y_true * self._calc(x) <= 0:   # ошибка
            self.w += self.lr * y_true * x
            self.b += self.lr * y_true

    def fit(self, X, y, epochs=100):
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                self._learn(xi, yi)

    def predict(self, X):
        return np.array([self._sign(x) for x in X])


p_manual = MyPerceptron(n_features=X_train.shape[1], learning_rate=0.1)
p_manual.fit(X_train, y_train_p, epochs=100)
y_pred_manual = p_manual.predict(X_test)
acc_manual = accuracy_score(y_test_p, y_pred_manual)
print(f"\n[Задание 1.1] Персептрон (ручная реализация)")
print(f"Точность: {acc_manual:.2%}")

#sklearn Perceptron
p_sklearn = Perceptron(max_iter=100, eta0=0.1, random_state=42)
p_sklearn.fit(X_train, y_train_p)
y_pred_sklearn_p = p_sklearn.predict(X_test)
acc_sklearn_p = accuracy_score(y_test_p, y_pred_sklearn_p)
print(f"Точность (sklearn): {acc_sklearn_p:.2%}")

#Визуализация матриц ошибок
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

labels = ['Malignant (-1)', 'Benign (+1)']

cm1 = confusion_matrix(y_test_p, y_pred_manual)
ConfusionMatrixDisplay(cm1, display_labels=labels).plot(ax=axes[0], cmap='Blues', colorbar=False)
axes[0].set_title(f'Персептрон (ручной)\nТочность: {acc_manual:.2%}', fontsize=13)

cm2 = confusion_matrix(y_test_p, y_pred_sklearn_p)
ConfusionMatrixDisplay(cm2, display_labels=labels).plot(ax=axes[1], cmap='Blues', colorbar=False)
axes[1].set_title(f'Персептрон (sklearn)\nТочность: {acc_sklearn_p:.2%}', fontsize=13)

fig.suptitle('Задание 1.1 — Breast Cancer: Персептрон', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/task1_perceptron.png', dpi=150, bbox_inches='tight') #windows run
plt.savefig('/home/brew/Pictures/task1_perceptron.png', dpi=150, bbox_inches='tight') # linux run
plt.close()
print("График сохранён: task1_perceptron.png")


#  ЗАДАНИЕ 2.1 — Многослойная нейронная сеть


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(a):
    return a * (1 - a)


# реализация MLP
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size=10, lr=0.05):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, 1) * 0.1
        self.b2 = np.zeros((1, 1))
        self.lr = lr

    def forward(self, X):
        self.X = X
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def compute_loss(self, y):
        y = y.reshape(-1, 1)
        return -np.mean(y * np.log(self.a2 + 1e-9) +
                        (1 - y) * np.log(1 - self.a2 + 1e-9))

    def backward(self, y):
        m = y.shape[0]
        y = y.reshape(-1, 1)
        dz2 = self.a2 - y
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.mean(dz2, axis=0, keepdims=True)
        dz1 = np.dot(dz2, self.W2.T) * sigmoid_deriv(self.a1)
        dW1 = np.dot(self.X.T, dz1) / m
        db1 = np.mean(dz1, axis=0, keepdims=True)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=2000):
        losses = []
        for epoch in range(epochs):
            self.forward(X)
            self.backward(y)
            if epoch % 200 == 0:
                loss = self.compute_loss(y)
                losses.append((epoch, loss))
                print(f"  Эпоха {epoch:4d} | Ошибка: {loss:.4f}")
        return losses

    def predict(self, X):
        probs = self.forward(X)
        return (probs > 0.5).astype(int).flatten()


print(f"\n[Задание 2.1] Нейронная сеть (ручная реализация)")
np.random.seed(42)
nn = SimpleNeuralNetwork(input_size=X_train_nn.shape[1], hidden_size=10, lr=0.05)
losses = nn.train(X_train_nn, y_train_nn, epochs=2000)

y_pred_nn = nn.predict(X_test_nn)
acc_nn = accuracy_score(y_test_nn, y_pred_nn)
print(f"Точность: {acc_nn:.2%}")
print(f"Матрица ошибок:\n{confusion_matrix(y_test_nn, y_pred_nn)}")

# MLPClassifier
print(f"\n[Задание 2.1] MLPClassifier (sklearn)")
mlp = MLPClassifier(
    hidden_layer_sizes=(10,),
    activation='logistic',
    solver='sgd',
    learning_rate_init=0.05,
    max_iter=2000,
    random_state=42
)
mlp.fit(X_train_nn, y_train_nn)
y_pred_mlp = mlp.predict(X_test_nn)
acc_mlp = accuracy_score(y_test_nn, y_pred_mlp)
print(f"Точность (sklearn MLPClassifier): {acc_mlp:.2%}")
print(f"Матрица ошибок:\n{confusion_matrix(y_test_nn, y_pred_mlp)}")

#Визуализация MLP 
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Кривая обучения
epochs_list, loss_list = zip(*losses)
axes[0].plot(epochs_list, loss_list, color='steelblue', linewidth=2, marker='o', markersize=5)
axes[0].set_title('Кривая обучения\n(ручная реализация)', fontsize=13)
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Loss (cross-entropy)')
axes[0].grid(True, alpha=0.4)

labels_nn = ['Malignant (0)', 'Benign (1)']

# Матрица ошибок
cm_nn = confusion_matrix(y_test_nn, y_pred_nn)
ConfusionMatrixDisplay(cm_nn, display_labels=labels_nn).plot(ax=axes[1], cmap='viridis', colorbar=False)
axes[1].set_title(f'MLP (ручная реализация)\nТочность: {acc_nn:.2%}', fontsize=13)

# Матрица ошибок — sklearn
cm_mlp = confusion_matrix(y_test_nn, y_pred_mlp)
ConfusionMatrixDisplay(cm_mlp, display_labels=labels_nn).plot(ax=axes[2], cmap='viridis', colorbar=False)
axes[2].set_title(f'MLPClassifier (sklearn)\nТочность: {acc_mlp:.2%}', fontsize=13)

fig.suptitle('Задание 2.1 — Breast Cancer: Многослойная нейронная сеть', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('C:/Users/witha/Pictures/task1_perceptron.png', dpi=150, bbox_inches='tight') #windows run
plt.savefig('/home/brew/Pictures/task1_perceptron.png', dpi=150, bbox_inches='tight') # linux run
plt.close()
print("График сохранён: task2_mlp.png")

# total
print("\n" + "=" * 60)
print("ИТОГОВАЯ СВОДКА")
print("=" * 60)
print(f"{'Модель':<35} {'Точность':>10}")
print("-" * 46)
print(f"{'Персептрон (ручной)':<35} {acc_manual:>10.2%}")
print(f"{'Персептрон (sklearn)':<35} {acc_sklearn_p:>10.2%}")
print(f"{'MLP с нуля':<35} {acc_nn:>10.2%}")
print(f"{'MLPClassifier (sklearn)':<35} {acc_mlp:>10.2%}")
print("=" * 60)
