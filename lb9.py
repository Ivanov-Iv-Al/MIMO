import numpy as np
from numpy import linalg as la
from numpy.linalg import inv
import scipy.io as sp

Hmatr = sp.loadmat("H16_4_35.mat")
hl = list(Hmatr.values())
h = hl[3]  # Размерность массива: (16 антенн, 400 поднесущих, 35 пользователей)

subcarrier = 15
users = [2, 10, 21, 30]

h1 = h[:, subcarrier, users[0]] / la.norm(h[:, subcarrier, users[0]])
h2 = h[:, subcarrier, users[1]] / la.norm(h[:, subcarrier, users[1]])
h3 = h[:, subcarrier, users[2]] / la.norm(h[:, subcarrier, users[2]])
h4 = h[:, subcarrier, users[3]] / la.norm(h[:, subcarrier, users[3]])

H = np.zeros([16, 4], dtype=complex)
H[:, 0] = h1
H[:, 1] = h2
H[:, 2] = h3
H[:, 3] = h4
H = H.T

H_herm = H.conj().T
W = H_herm @ inv(H @ H_herm)

w1 = W[:, 0] / la.norm(W[:, 0])
w2 = W[:, 1] / la.norm(W[:, 1])
w3 = W[:, 2] / la.norm(W[:, 2])
w4 = W[:, 3] / la.norm(W[:, 3])

W0 = np.column_stack((w1, w2, w3, w4))

print("Проверка ортогональности (взаимной интерференции)")
print(f"Канал 2 * Прекодер 1 (|h2^T * w1|): {np.abs(h2.T @ w1):.2e}")
print(f"Канал 3 * Прекодер 1 (|h3^T * w1|): {np.abs(h3.T @ w1):.2e}")
print(f"Канал 4 * Прекодер 1 (|h4^T * w1|): {np.abs(h4.T @ w1):.2e}")

Ik = H @ W0
print("\nРезультирующая матрица Ik = H * W0 (модули элементов)")

print(np.round(np.abs(Ik), 4))
