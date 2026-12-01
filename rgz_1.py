import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

np.random.seed(42)

mat_data = sio.loadmat("H16_uma_nlos_2.mat")
var_name = [k for k in mat_data.keys() if not k.startswith("__")][0]
H_full = mat_data[var_name]

Nc = 64
N_pilot = 8
pilot_indices = np.arange(0, Nc, Nc // N_pilot)
pilot_value = 1 + 1j
snr_est_db = 20

H_sub_freq = H_full[:8, :8, :Nc, 0] if H_full.ndim == 4 else H_full[:8, :8, :Nc]
H_est_freq = np.zeros_like(H_sub_freq, dtype=complex)

for rx in range(8):
    for tx in range(8):
        h_true_f = H_sub_freq[rx, tx, :]
        rx_pilots = h_true_f[pilot_indices] * pilot_value
        noise_p = np.mean(np.abs(rx_pilots)**2) / (10**(snr_est_db / 10))
        noise = np.sqrt(noise_p / 2) * (np.random.randn(N_pilot) + 1j * np.random.randn(N_pilot))
        h_ls_pilots = (rx_pilots + noise) / pilot_value
        H_est_freq[rx, tx, :] = np.interp(np.arange(Nc), pilot_indices, h_ls_pilots)

subcarrier_idx = 15
H_raw = H_est_freq[:, :, subcarrier_idx]
H = H_raw / np.linalg.norm(H_raw, 'fro')

U, S, Vh = np.linalg.svd(H)
V = Vh.conj().T
Uh = U.conj().T
r = np.linalg.matrix_rank(H)
print(f"Ранг канала 8x8: {r}")

plt.figure(figsize=(6, 4))
plt.stem(np.arange(1, len(S) + 1), S)
plt.xlabel("Номер слоя")
plt.ylabel("Сингулярное число")
plt.title("Сингулярные числа канала 8x8")
plt.grid(True)
plt.tight_layout()
plt.savefig("su_mimo_svd_singular.png", dpi=300)

def generate_qpsk_layers(r_layers, total_bits=10**4):
    num_sym = int(np.ceil(total_bits / (2 * r_layers)))
    bits = np.random.randint(0, 2, (r_layers, 2 * num_sym))
    syms = ((1 - 2 * bits[:, 0::2]) + 1j * (1 - 2 * bits[:, 1::2])) / np.sqrt(2)
    return bits, syms

def calc_ser(bits_tx, syms_rx):
    bi_rx = (syms_rx.real < 0).astype(int)
    bq_rx = (syms_rx.imag < 0).astype(int)
    return np.mean((bi_rx != bits_tx[:, 0::2]) | (bq_rx != bits_tx[:, 1::2]))

bits_tx, X = generate_qpsk_layers(r)
snr_range = np.arange(0, 13, 1)

Tx_svd = V[:, :r] @ X
Y_svd_clean = H @ Tx_svd

plt.figure(figsize=(5, 4))
plt.scatter(Tx_svd[0, :].real, Tx_svd[0, :].imag, s=5, alpha=0.5, color='purple')
plt.title("Сигнальная диаграмма Tx = V*x")
plt.grid(True)
plt.tight_layout()
plt.savefig("su_mimo_tx_precoded.png", dpi=300)

sig_p = np.mean(np.abs(Y_svd_clean)**2)
n_p_10 = sig_p / (10**(10 / 10))
noise_10 = np.sqrt(n_p_10 / 2) * (np.random.randn(*Y_svd_clean.shape) + 1j * np.random.randn(*Y_svd_clean.shape))
Y_svd_10 = Y_svd_clean + noise_10
X_hat_svd_10 = (Uh[:r, :] @ Y_svd_10) / S[:r].reshape(-1, 1)

H_eff = H[:, :r]
Y_raw_clean = H_eff @ X
W_zf = np.linalg.pinv(H_eff)

sig_p_raw = np.mean(np.abs(Y_raw_clean)**2)
n_p_raw_10 = sig_p_raw / (10**(10 / 10))
noise_raw_10 = np.sqrt(n_p_raw_10 / 2) * (np.random.randn(*Y_raw_clean.shape) + 1j * np.random.randn(*Y_raw_clean.shape))
Y_raw_10 = Y_raw_clean + noise_raw_10

X_hat_zf_10 = W_zf @ Y_raw_10
W_mmse_10 = np.linalg.inv(H_eff.conj().T @ H_eff + n_p_raw_10 * np.eye(r)) @ H_eff.conj().T
X_hat_mmse_10 = W_mmse_10 @ Y_raw_10

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
titles = ["1 антенна (10 дБ)", "SVD (слой 1)", "ZF (слой 1)", "MMSE (слой 1)"]
for ax, title, d in zip(axes, titles, [Y_raw_10[0, :], X_hat_svd_10[0, :], X_hat_zf_10[0, :], X_hat_mmse_10[0, :]]):
    ax.scatter(d.real, d.imag, s=4, alpha=0.5)
    ax.set_title(title)
    ax.grid(True)
plt.tight_layout()
plt.savefig("su_mimo_constellations.png", dpi=300)

ser_svd, ser_zf, ser_mmse = [], [], []
for snr in snr_range:
    np_svd = sig_p / (10**(snr / 10))
    n_svd = np.sqrt(np_svd / 2) * (np.random.randn(*Y_svd_clean.shape) + 1j * np.random.randn(*Y_svd_clean.shape))
    x_svd = (Uh[:r, :] @ (Y_svd_clean + n_svd)) / S[:r].reshape(-1, 1)
    ser_svd.append(calc_ser(bits_tx, x_svd))

    np_raw = sig_p_raw / (10**(snr / 10))
    n_raw = np.sqrt(np_raw / 2) * (np.random.randn(*Y_raw_clean.shape) + 1j * np.random.randn(*Y_raw_clean.shape))
    y_noisy = Y_raw_clean + n_raw

    ser_zf.append(calc_ser(bits_tx, W_zf @ y_noisy))
    W_mmse = np.linalg.inv(H_eff.conj().T @ H_eff + np_raw * np.eye(r)) @ H_eff.conj().T
    ser_mmse.append(calc_ser(bits_tx, W_mmse @ y_noisy))

plt.figure(figsize=(7, 5))
plt.semilogy(snr_range, ser_svd, 'o-', label='SVD')
plt.semilogy(snr_range, ser_zf, 's-', label='ZF')
plt.semilogy(snr_range, ser_mmse, '^-', label='MMSE')
plt.xlabel("SNR, дБ")
plt.ylabel("SER")
plt.title("Вероятность символьной ошибки SU-MIMO")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("su_mimo_ser_comparison.png", dpi=300)
plt.show()