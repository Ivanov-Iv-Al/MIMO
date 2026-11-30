import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

np.random.seed(42)

# 1. Загрузка H16_uma_nlos_2.mat и выделение подматрицы 8x8
mat_data = sio.loadmat("H16_uma_nlos_2.mat")
var_name = [k for k in mat_data.keys() if not k.startswith("__")][0]
H_full = mat_data[var_name]

if H_full.ndim == 3:
    H_sub = H_full[:8, :8, 0]
elif H_full.ndim == 4:
    H_sub = H_full[:8, :8, 0, 0]
else:
    H_sub = H_full[:8, :8]

# Нормализация H / ||H||_F
H = H_sub / np.linalg.norm(H_sub, 'fro')

# 2-3. SVD, ранг канала, матрицы V и U^H
U, S, Vh = np.linalg.svd(H)
V = Vh.conj().T
Uh = U.conj().T
r = np.linalg.matrix_rank(H)
print(f"Ранг канала 8x8: {r}")

plt.figure(figsize=(6, 4))
plt.stem(np.arange(1, len(S) + 1), S)
plt.xlabel("Номер слоя")
plt.ylabel("Сингулярное число $\sigma_k$")
plt.title("Сингулярные числа канала 8x8")
plt.grid(True)
plt.savefig("pr3_svd.png", dpi=300)


# Генерация QPSK символов для r слоев (всего >= 10^4 бит)
def generate_qpsk_layers(r_layers, total_bits=10 ** 4):
    num_sym = int(np.ceil(total_bits / (2 * r_layers)))
    bits = np.random.randint(0, 2, (r_layers, 2 * num_sym))
    syms = ((1 - 2 * bits[:, 0::2]) + 1j * (1 - 2 * bits[:, 1::2])) / np.sqrt(2)
    return bits, syms


def calc_ser(bits_tx, syms_rx):
    bi_rx = (syms_rx.real < 0).astype(int)
    bq_rx = (syms_rx.imag < 0).astype(int)
    bi_tx = bits_tx[:, 0::2]
    bq_tx = bits_tx[:, 1::2]
    return np.mean((bi_rx != bi_tx) | (bq_rx != bq_tx))


bits_tx, X = generate_qpsk_layers(r)
snr_range = np.arange(0, 13, 1)

# --- МЕТОД 1: SVD ---
Tx_svd = V[:, :r] @ X
Y_svd_clean = H @ Tx_svd

# Сигнальная диаграмма при SNR = 10 дБ
sig_p = np.mean(np.abs(Y_svd_clean) ** 2)
n_p_10 = sig_p / (10 ** (10 / 10))
noise_10 = np.sqrt(n_p_10 / 2) * (np.random.randn(*Y_svd_clean.shape) + 1j * np.random.randn(*Y_svd_clean.shape))
Y_svd_10 = Y_svd_clean + noise_10
X_hat_svd_10 = (Uh[:r, :] @ Y_svd_10) / S[:r].reshape(-1, 1)

# --- МЕТОДЫ 2 и 3: ZF и MMSE (передача без прекодирования V, X подается на r антенн) ---
H_eff = H[:, :r]
Y_raw_clean = H_eff @ X
W_zf = np.linalg.pinv(H_eff)  # (H^H H)^(-1) H^H

# Графики созвездий при SNR = 10 дБ (слой 0)
sig_p_raw = np.mean(np.abs(Y_raw_clean) ** 2)
n_p_raw_10 = sig_p_raw / (10 ** (10 / 10))
noise_raw_10 = np.sqrt(n_p_raw_10 / 2) * (
            np.random.randn(*Y_raw_clean.shape) + 1j * np.random.randn(*Y_raw_clean.shape))
Y_raw_10 = Y_raw_clean + noise_raw_10

X_hat_zf_10 = W_zf @ Y_raw_10
W_mmse_10 = np.linalg.inv(H_eff.conj().T @ H_eff + n_p_raw_10 * np.eye(r)) @ H_eff.conj().T
X_hat_mmse_10 = W_mmse_10 @ Y_raw_10

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
titles = ["На 1 антенне (10 дБ)", "SVD (слой 1)", "ZF (слой 1)", "MMSE (слой 1)"]
data_plots = [Y_raw_10[0, :], X_hat_svd_10[0, :], X_hat_zf_10[0, :], X_hat_mmse_10[0, :]]
for ax, title, d in zip(axes, titles, data_plots):
    ax.scatter(d.real, d.imag, s=4, alpha=0.5)
    ax.set_title(title)
    ax.grid(True)
plt.tight_layout()
plt.savefig("pr3_constellations.png", dpi=300)

# Моделирование SER для SVD, ZF и MMSE (0-12 дБ)
ser_svd, ser_zf, ser_mmse = [], [], []

for snr in snr_range:
    # SVD
    np_svd = sig_p / (10 ** (snr / 10))
    n_svd = np.sqrt(np_svd / 2) * (np.random.randn(*Y_svd_clean.shape) + 1j * np.random.randn(*Y_svd_clean.shape))
    x_svd = (Uh[:r, :] @ (Y_svd_clean + n_svd)) / S[:r].reshape(-1, 1)
    ser_svd.append(calc_ser(bits_tx, x_svd))

    # ZF & MMSE
    np_raw = sig_p_raw / (10 ** (snr / 10))
    n_raw = np.sqrt(np_raw / 2) * (np.random.randn(*Y_raw_clean.shape) + 1j * np.random.randn(*Y_raw_clean.shape))
    y_noisy = Y_raw_clean + n_raw

    x_zf = W_zf @ y_noisy
    ser_zf.append(calc_ser(bits_tx, x_zf))

    W_mmse = np.linalg.inv(H_eff.conj().T @ H_eff + np_raw * np.eye(r)) @ H_eff.conj().T
    x_mmse = W_mmse @ y_noisy
    ser_mmse.append(calc_ser(bits_tx, x_mmse))

plt.figure(figsize=(7, 5))
plt.semilogy(snr_range, ser_svd, 'o-', label='SVD')
plt.semilogy(snr_range, ser_zf, 's-', label='ZF')
plt.semilogy(snr_range, ser_mmse, '^-', label='MMSE')
plt.xlabel("SNR, дБ")
plt.ylabel("SER")
plt.title("Сравнение методов детектирования SVD, ZF и MMSE")
plt.grid(True, which="both")
plt.legend()
plt.savefig("pr3_ser_comparison.png", dpi=300)
