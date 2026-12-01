import numpy as np
from numpy import linalg as la
from numpy.linalg import inv
import scipy.io as sp
import matplotlib.pyplot as plt

np.random.seed(42)

# 1. Загрузка канала MU-MIMO
Hmatr = sp.loadmat("H16_4_35.mat")
h = list(Hmatr.values())[3]

subcarrier = 13
users = [5, 20, 21, 30]
num_users = len(users)

# 2. Последовательность SRS, ЧХ канала и оценка LS
n_zc = np.arange(24)
srs_seq = np.exp(-1j * np.pi * 1 * n_zc * (n_zc + 1) / 24)

plt.figure(figsize=(8, 4))
plt.plot(np.arange(48), np.abs(h[0, :48, users[0]]), 'b-o', markersize=4)
plt.title(f"АЧХ канала абонента {users[0]} (48 поднесущих)")
plt.xlabel("Индекс поднесущей")
plt.ylabel("|H|")
plt.grid(True)
plt.tight_layout()
plt.savefig("mu_mimo_channel_freq.png", dpi=300)

def estimate_mu_channel(h_tensor, user_list, target_sc, snr_db=15):
    N_sc = 48
    pilot_idx = np.arange(0, N_sc, 2)
    H_true = np.zeros((len(user_list), 16), dtype=complex)
    H_est = np.zeros((len(user_list), 16), dtype=complex)

    for idx_u, u in enumerate(user_list):
        H_true[idx_u, :] = h_tensor[:, target_sc, u] / la.norm(h_tensor[:, target_sc, u])
        for ant in range(16):
            h_48 = h_tensor[ant, :N_sc, u]
            ofdm_freq = np.zeros(N_sc, dtype=complex)
            ofdm_freq[pilot_idx] = srs_seq

            y_freq = h_48 * ofdm_freq
            noise_p = np.mean(np.abs(y_freq[pilot_idx])**2) / (10**(snr_db / 10))
            noise = np.sqrt(noise_p / 2) * (np.random.randn(N_sc) + 1j * np.random.randn(N_sc))
            y_noisy = y_freq + noise

            h_ls_pilots = y_noisy[pilot_idx] / srs_seq
            H_est[idx_u, ant] = np.interp(np.arange(N_sc), pilot_idx, h_ls_pilots)[target_sc]

        H_est[idx_u, :] /= la.norm(H_est[idx_u, :])
    return H_true, H_est

H_true, H_est = estimate_mu_channel(h, users, subcarrier, snr_db=15)

# 3. Прекодирование ZF
def compute_zf_precoder(H_mat):
    H_herm = H_mat.conj().T
    W = H_herm @ inv(H_mat @ H_herm)
    W0 = np.zeros_like(W, dtype=complex)
    for i in range(W.shape[1]):
        W0[:, i] = W[:, i] / la.norm(W[:, i])
    return W0

W0_true = compute_zf_precoder(H_true)
W0_est = compute_zf_precoder(H_est)

# 4. Проверка подавления интерференции
print("Подавление интерференции (идеальный канал):")
print(np.round(np.abs(H_true @ W0_true), 4))

print("\nПодавление интерференции (оценка LS):")
print(np.round(np.abs(H_true @ W0_est), 4))

# 5. Моделирование SER(SNR)
num_sym = 10**4
snr_range = np.arange(0, 16, 2)
ser_true_ch, ser_est_ch = [], []

bits_all = np.random.randint(0, 2, (num_users, 2 * num_sym))
syms_all = ((1 - 2 * bits_all[:, 0::2]) + 1j * (1 - 2 * bits_all[:, 1::2])) / np.sqrt(2)
target_u = 0

for snr in snr_range:
    rx_clean_true = H_true @ (W0_true @ syms_all)
    noise_p = np.mean(np.abs(rx_clean_true[target_u, :])**2) / (10**(snr / 10))
    noise = np.sqrt(noise_p / 2) * (np.random.randn(*rx_clean_true.shape) + 1j * np.random.randn(*rx_clean_true.shape))

    dec_true = (rx_clean_true + noise)[target_u, :] / (H_true @ W0_true)[target_u, target_u]
    ser_true_ch.append(np.mean(((dec_true.real < 0) != bits_all[target_u, 0::2]) | ((dec_true.imag < 0) != bits_all[target_u, 1::2])))

    rx_clean_est = H_true @ (W0_est @ syms_all)
    dec_est = (rx_clean_est + noise)[target_u, :] / (H_est @ W0_est)[target_u, target_u]
    ser_est_ch.append(np.mean(((dec_est.real < 0) != bits_all[target_u, 0::2]) | ((dec_est.imag < 0) != bits_all[target_u, 1::2])))

plt.figure(figsize=(7, 5))
plt.semilogy(snr_range, ser_true_ch, 'o-', label='ZF (Идеальный канал)')
plt.semilogy(snr_range, ser_est_ch, 's--', label='ZF (Оценка LS)')
plt.xlabel("SNR, дБ")
plt.ylabel("SER")
plt.title(f"Вероятность символьной ошибки MU-MIMO (Абонент {users[target_u]})")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("mu_mimo_ser.png", dpi=300)
plt.show()