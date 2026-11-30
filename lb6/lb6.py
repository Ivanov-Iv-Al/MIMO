import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

np.random.seed(42)


# 1. Управляющие векторы линейной АР (шаг d = lambda/2)
def steering_vector(N, theta_deg):
    theta_rad = np.deg2rad(theta_deg)
    n = np.arange(N).reshape(-1, 1)
    return np.exp(-1j * np.pi * n * np.sin(theta_rad))


N = 8
# Проверка ортогональности (для 8 элементов нули ДН при sin(theta) = k/4)
a1 = steering_vector(N, 0)
a2 = steering_vector(N, np.rad2deg(np.arcsin(0.25)))
ortho_check = np.abs(np.vdot(a1, a2))
print(f"Проверка ортогональности (скалярное произведение): {ortho_check:.2e}")

# 2. Генерация многолучевого канала (Np = 20)
Np = 20
H = np.zeros((N, N), dtype=complex)
for _ in range(Np):
    alpha = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
    theta_t = np.random.uniform(-30, 30)
    theta_r = np.random.uniform(-60, 60)
    u_l = steering_vector(N, theta_r) / np.sqrt(N)
    v_l = steering_vector(N, theta_t) / np.sqrt(N)
    H += alpha * (u_l @ v_l.T)

# 3. SVD и оптимальные векторы прекодирования/комбинирования
U, S, Vh = np.linalg.svd(H)
rank_H = np.linalg.matrix_rank(H)
sigma_max = S[0]
w_tx = Vh[0, :].conj().reshape(-1, 1)  # v_1^*
w_rx = U[:, 0].conj().reshape(-1, 1)  # u_1^*
print(f"Ранг канала: {rank_H}, max сингулярное число: {sigma_max:.4f}")

# 4. Формирование 10^4 бит и QPSK модуляция
num_bits = 10 ** 4
bits = np.random.randint(0, 2, num_bits)
symbols = (1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])
symbols = symbols / np.sqrt(2)  # Нормировка средней мощности к 1
num_sym = len(symbols)

# 5-6. Передача через канал с учетом потерь 40 дБ
path_loss_db = 40
path_loss_lin = 10 ** (-path_loss_db / 20)
H_loss = H * path_loss_lin

X_tx = w_tx @ symbols.reshape(1, -1)
Y_rx_clean = H_loss @ X_tx


# Функция добавления АБГШ по заданному SNR (относительно мощности принятого сигнала)
def add_awgn(signal, snr_db):
    sig_power = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape))
    return signal + noise


# 7-9. Прием при SNR = 10 дБ и сигнальные диаграммы
Y_rx_10db = add_awgn(Y_rx_clean, 10)
z_out_10db = (w_rx.T @ Y_rx_10db).flatten()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(Y_rx_10db[0, :].real, Y_rx_10db[0, :].imag, s=5, alpha=0.5)
ax[0].set_title("Один антенный элемент (SNR = 10 дБ)")
ax[0].grid(True)
ax[1].scatter(z_out_10db.real, z_out_10db.imag, s=5, alpha=0.5, color='orange')
ax[1].set_title("Выход схемы сложения (SNR = 10 дБ)")
ax[1].grid(True)
plt.tight_layout()
plt.savefig("pr1_constellation.png", dpi=300)

# 10. Кривые SER = f(SNR) для 1 антенны и АР (0-12 дБ)
snr_range = np.arange(0, 13, 1)
ser_siso, ser_mimo = [], []


def qpsk_demod(rx_sym):
    b_i = (rx_sym.real < 0).astype(int)
    b_q = (rx_sym.imag < 0).astype(int)
    return b_i, b_q


b_i_orig, b_q_orig = bits[0::2], bits[1::2]

for snr in snr_range:
    # SISO (1x1 без beamforming)
    y_siso = add_awgn(symbols * H_loss[0, 0], snr) / H_loss[0, 0]
    bi, bq = qpsk_demod(y_siso)
    ser_siso.append(np.mean((bi != b_i_orig) | (bq != b_q_orig)))

    # MIMO 8x8 Beamforming (шум нормируется к мощности на 1 элементе при приеме без усиления)
    noise_p = np.mean(np.abs(Y_rx_clean) ** 2) / (10 ** (snr / 10))
    noise = np.sqrt(noise_p / 2) * (np.random.randn(*Y_rx_clean.shape) + 1j * np.random.randn(*Y_rx_clean.shape))
    z_mimo = (w_rx.T @ (Y_rx_clean + noise)).flatten() / (sigma_max * path_loss_lin)
    bi_m, bq_m = qpsk_demod(z_mimo)
    ser_mimo.append(np.mean((bi_m != b_i_orig) | (bq_m != b_q_orig)))

plt.figure(figsize=(7, 5))
plt.semilogy(snr_range, ser_siso, 'o-', label='1 антенна (SISO)')
plt.semilogy(snr_range, ser_mimo, 's-', label='АР 8x8 (Beamforming)')
plt.xlabel("SNR, дБ")
plt.ylabel("SER")
plt.title("Вероятность символьной ошибки P = f(SNR)")
plt.grid(True, which="both")
plt.legend()
plt.savefig("pr1_ser.png", dpi=300)
