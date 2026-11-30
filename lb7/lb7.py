import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

# 1. Загрузка матрицы канала H16_1.mat и выделение подматрицы 4x4
mat_data = sio.loadmat("H16_1.mat")
# Автоматический поиск ключа с массивом данных (исключая служебные __header__ и т.д.)
var_name = [k for k in mat_data.keys() if not k.startswith("__")][0]
H_full = mat_data[var_name]

# Выбор произвольной поднесущей (если массив 3D/4D) и канала 4x4
if H_full.ndim == 3:
    H_sub = H_full[:4, :4, 0]
elif H_full.ndim == 4:
    H_sub = H_full[:4, :4, 0, 0]
else:
    H_sub = H_full[:4, :4]

Nr, Nt = 4, 4
# Нормализация по норме Фробениуса согласно формуле из методички
H_norm = (1 / np.sqrt(Nr * Nt)) * (H_sub / np.linalg.norm(H_sub, 'fro'))

# 2. SVD и ранг канала
U, S, Vh = np.linalg.svd(H_norm)
rank_H = np.linalg.matrix_rank(H_norm)
print(f"Ранг канала 4x4: {rank_H}")
print("Сингулярные числа:", S)

plt.figure(figsize=(6, 4))
plt.stem(np.arange(1, len(S) + 1), S)
plt.xlabel("Номер сингулярного числа")
plt.ylabel("Значение $\sigma_k$")
plt.title("Распределение сингулярных чисел канала 4x4")
plt.grid(True)
plt.savefig("pr2_svd.png", dpi=300)

# 3-4. Расчет пропускной способности для SISO, MIMO 4x4 и Beamforming (SNR 0..25 дБ)
snr_db = np.linspace(0, 25, 26)
snr_lin = 10 ** (snr_db / 10)

# SISO (одиночный канал с нормированным усилением |h|^2 = 1)
C_siso = np.log2(1 + snr_lin)

# MIMO 4x4 (равномерное распределение мощности по r каналам)
C_mimo = np.array([np.sum(np.log2(1 + (S**2 * snr) / rank_H)) for snr in snr_lin])

# MIMO 4x4 в режиме Beamforming (вся мощность в максимальный сингулярный канал)
C_bf = np.log2(1 + (S[0]**2) * snr_lin)

plt.figure(figsize=(7, 5))
plt.plot(snr_db, C_siso, '--', label='SISO')
plt.plot(snr_db, C_mimo, 'o-', label='MIMO 4x4 (Spatial Multiplexing)')
plt.plot(snr_db, C_bf, 's-', label='MIMO 4x4 (Beamforming)')
plt.xlabel("SNR ($E_x / N_0$), дБ")
plt.ylabel("Пропускная способность, бит/с/Гц")
plt.title("Пропускная способность канала SU-MIMO")
plt.grid(True)
plt.legend()
plt.savefig("pr2_capacity.png", dpi=300)
