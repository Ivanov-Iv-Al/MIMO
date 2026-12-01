import matplotlib.pyplot as plt
import numpy as np

# Фиксация генератора случайных чисел для воспроизводимости
np.random.seed(42)

# 1. Параметры моделирования и геометрии антенной решетки (АР)
fc = 2.4e9  # Несущая частота, Гц (2.4 ГГц)
c = 3e8  # Скорость света, м/с
lam = c / fc  # Длина волны, м
d = 0.5 * lam  # Расстояние между элементами АР (полволны)
theta_deg = 30.0  # Угол прихода сигнала, градусы
theta = np.deg2rad(theta_deg)


def steering_vector(N, theta_rad, d_elem, wavelength):
    """Вычисление управляющего вектора a(theta) для линейной АР из N элементов."""
    n = np.arange(N).reshape(-1, 1)
    return np.exp(-1j * (2 * np.pi * d_elem / wavelength) * n * np.sin(theta_rad))


# Управляющие векторы для N = 4 и N = 8 элементов
a4 = steering_vector(4, theta, d, lam)
a8 = steering_vector(8, theta, d, lam)

print("Управляющий вектор a(theta) для N = 4:")
print(np.round(a4.flatten(), 4))
print("\nУправляющий вектор a(theta) для N = 8:")
print(np.round(a8.flatten(), 4))

# 2. Формирование битового потока (10^4 бит) и QPSK-модуляция
num_bits = 10**4
bits = np.random.randint(0, 2, num_bits)

# Разделение на синфазную (I) и квадратурную (Q) компоненты
b_i = bits[0::2]
b_q = bits[1::2]
symbols = ((1 - 2 * b_i) + 1j * (1 - 2 * b_q)) / np.sqrt(
    2
)  # Нормированная мощность Es = 1
num_sym = len(symbols)
x = symbols.reshape(1, -1)  # Строка передаваемых символов (1 x N_sym)

# 3. Расчет принятого сигнала с учетом потерь в канале 40 дБ
path_loss_db = 40.0
g0 = 10 ** (-path_loss_db / 20.0)  # Коэффициент ослабления по амплитуде (0.01)

h4 = g0 * a4  # Вектор канала для N = 4 (4 x 1)
h8 = g0 * a8  # Вектор канала для N = 8 (8 x 1)

# Принятые сигналы без шума (столбцы — отсчеты на элементах АР)
r4_clean = (h4 @ x).T  # Размерность: (N_sym x 4)
r8_clean = (h8 @ x).T  # Размерность: (N_sym x 8)

# 4. Добавление нормального шума при SNR = 10 дБ на одном элементе АР
snr_10_db = 10.0
sig_power_elem = np.mean(np.abs(r8_clean[:, 0]) ** 2)  # Мощность сигнала на 1 антенне
noise_power_10 = sig_power_elem / (10 ** (snr_10_db / 10.0))

noise8_10 = np.sqrt(noise_power_10 / 2) * (
    np.random.randn(*r8_clean.shape) + 1j * np.random.randn(*r8_clean.shape)
)
noise4_10 = noise8_10[:, :4]

r4_noisy_10 = r4_clean + noise4_10
r8_noisy_10 = r8_clean + noise8_10

# 5. Вычисление оптимальных весовых векторов схемы сложения MRC: w_opt = h / ||h||^2
w4_opt = h4 / (np.linalg.norm(h4) ** 2)
w8_opt = h8 / (np.linalg.norm(h8) ** 2)

# 6. Применение весовых векторов к принятым сигналам и построение созвездий
y1_10 = r8_noisy_10[:, 0] / g0  # Прием на 1 элемент (с компенсацией затухания)
y4_mrc_10 = (r4_noisy_10 @ w4_opt.conj()).flatten()  # Выход MRC для N = 4
y8_mrc_10 = (r8_noisy_10 @ w8_opt.conj()).flatten()  # Выход MRC для N = 8

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
titles = [
    "На 1 элементе АР (SNR = 10 дБ)",
    "Выход MRC, N = 4 (SNR = 10 дБ)",
    "Выход MRC, N = 8 (SNR = 10 дБ)",
]
constellations = [y1_10, y4_mrc_10, y8_mrc_10]

for ax, title, data in zip(axes, titles, constellations):
    ax.scatter(data.real, data.imag, s=5, alpha=0.5, color="#1f77b4")
    ax.scatter(
        [0.707, 0.707, -0.707, -0.707],
        [0.707, -0.707, 0.707, -0.707],
        color="red",
        marker="x",
        s=60,
        label="Идеальные точки QPSK",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_xlim([-1.6, 1.6])
    ax.set_ylim([-1.6, 1.6])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("mrc_constellations.png", dpi=300)
plt.show()


# 7. Моделирование вероятности символьной ошибки SER = f(SNR) для 0..12 дБ
def calc_ser(bits_i, bits_q, rx_syms):
    rx_i = (rx_syms.real < 0).astype(int)
    rx_q = (rx_syms.imag < 0).astype(int)
    return np.mean((rx_i != bits_i) | (rx_q != bits_q))


snr_range = np.arange(0, 13, 1)
ser_1, ser_4, ser_8 = [], [], []

for snr in snr_range:
    n_pow = sig_power_elem / (10 ** (snr / 10.0))
    noise = np.sqrt(n_pow / 2) * (
        np.random.randn(*r8_clean.shape) + 1j * np.random.randn(*r8_clean.shape)
    )

    r8_n = r8_clean + noise
    r4_n = r8_n[:, :4]

    # Детектирование на 1 антенне и после MRC
    y1 = r8_n[:, 0] / g0
    y4 = (r4_n @ w4_opt.conj()).flatten()
    y8 = (r8_n @ w8_opt.conj()).flatten()

    ser_1.append(calc_ser(b_i, b_q, y1))
    ser_4.append(calc_ser(b_i, b_q, y4))
    ser_8.append(calc_ser(b_i, b_q, y8))

plt.figure(figsize=(8, 5))
plt.semilogy(snr_range, ser_1, "o-", label="1 антенный элемент")
plt.semilogy(snr_range, ser_4, "s-", label="АР N = 4 (MRC)")
plt.semilogy(snr_range, ser_8, "^-", label="АР N = 8 (MRC)")
plt.axhline(1e-2, color="gray", linestyle=":", label="Уровень SER = 10⁻²")
plt.xlabel("SNR на одном элементе, дБ")
plt.ylabel("Символьная вероятность ошибки (SER)")
plt.title("Зависимость вероятности ошибки P = f(SNR) при приеме с MRC")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig("mrc_ser_curves.png", dpi=300)
plt.show()
