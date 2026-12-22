# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
run_simulation.py
=================

Simulacion offline y validacion del "Phase-Space Audio Rotator".

Genera:
  * Señal de prueba (pulso gaussiano + armonicos).
  * FrFT a alpha = -45 grados  ->  grafica antes/despues (forma de onda + espectro).
  * Superficie 3D del plano de Laplace  |X(sigma + j*omega)|.
  * Distribucion de Wigner-Ville  W(t, omega).
  * Rotacion 4D con cuaterniones del vector [t, omega, sigma, x(t)] + proyeccion a 1D.
  * Exporta audio WAV (original, FrFT rotado, proyeccion 4D).
  * Exporta datos JSON (superficie de Laplace + señal) para el frontend WebGL.

Ejecutar:
    python run_simulation.py
Salidas en:  python_core/output/
"""

from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # sin ventana; guarda a archivo
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D      # noqa: F401  (registra proyeccion 3d)
import soundfile as sf

import math_kernel as mk


OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


# -----------------------------------------------------------------------------
def _p(name: str) -> str:
    return os.path.join(OUT, name)


def save_wav(name: str, x: np.ndarray, fs: float) -> None:
    x = mk.normalize_audio(np.real(x)).astype(np.float32)
    sf.write(_p(name), x, int(fs))
    print(f"  [wav]  {name}   ({len(x)} muestras @ {int(fs)} Hz)")


# =============================================================================
# 1. FrFT: rotacion de -45 grados en el plano tiempo-frecuencia
# =============================================================================
def demo_frft(fs=22050.0):
    print("\n[1] FrFT  (alpha = -45 grados,  a = -0.5)")
    N = 1024
    t = np.arange(N) / fs
    # pulso + 4 armonicos
    x = np.exp(-((t - t[N // 2]) / 0.0015) ** 2)
    for k in range(1, 5):
        x += (0.5 / k) * np.sin(2 * np.pi * (600 * k) * t)

    a = -0.5                                   # alpha = a*90 = -45 grados
    Xa = mk.frft(x, a)

    fig = plt.figure(figsize=(12, 7))
    ax1 = fig.add_subplot(221)
    ax1.plot(t * 1e3, x, lw=0.8)
    ax1.set_title("Señal original x(t)  (pulso + armonicos)")
    ax1.set_xlabel("t [ms]"); ax1.set_ylabel("amplitud")

    ax2 = fig.add_subplot(222)
    ax2.plot(t * 1e3, np.real(Xa), lw=0.8, color="C3", label="Re")
    ax2.plot(t * 1e3, np.abs(Xa), lw=0.8, color="C1", alpha=0.6, label="|.|")
    ax2.set_title(f"FrFT  a={a}  (rotacion -45 grados)")
    ax2.set_xlabel("coordenada rotada u"); ax2.legend()

    ax3 = fig.add_subplot(223)
    freqs = np.fft.rfftfreq(N, 1 / fs)
    ax3.semilogy(freqs, np.abs(np.fft.rfft(x)) + 1e-9, lw=0.8)
    ax3.set_title("Espectro original |X(f)|"); ax3.set_xlabel("f [Hz]")
    ax3.set_xlim(0, 4000)

    ax4 = fig.add_subplot(224)
    ax4.semilogy(freqs, np.abs(np.fft.rfft(np.real(Xa))) + 1e-9, lw=0.8, color="C3")
    ax4.set_title("Espectro tras FrFT (dispersion / chirp)")
    ax4.set_xlabel("f [Hz]"); ax4.set_xlim(0, 4000)

    fig.tight_layout()
    fig.savefig(_p("01_frft_before_after.png"), dpi=110)
    plt.close(fig)
    print("  [fig]  01_frft_before_after.png")

    # barrido de angulos -> montaje "rotando la onda"
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for ax, aa in zip(axes, [-1.0, -0.5, 0.0, 0.5, 1.0]):
        y = mk.frft(x, aa)
        ax.plot(np.abs(y), lw=0.7)
        ax.set_title(f"a={aa:+.1f}\n(alpha={aa*90:+.0f} grados)", fontsize=9)
        ax.set_xticks([])
    fig.suptitle("Rotacion continua en el espacio de fases (|FrFT|)")
    fig.tight_layout()
    fig.savefig(_p("02_frft_sweep.png"), dpi=110)
    plt.close(fig)
    print("  [fig]  02_frft_sweep.png")


# =============================================================================
# 2. Superficie 3D del plano de Laplace
# =============================================================================
def demo_laplace(fs=8000.0):
    print("\n[2] Superficie de Laplace  |X(sigma + j*omega)|")
    # Señal con polos claros: dos modos amortiguados.
    T = 0.4
    t = np.arange(int(T * fs)) / fs
    x = (np.exp(-8 * t) * np.sin(2 * np.pi * 120 * t)
         + 0.7 * np.exp(-3 * t) * np.sin(2 * np.pi * 300 * t))

    sigma = np.linspace(-25, 3, 160)
    omega = 2 * np.pi * np.linspace(20, 420, 200)
    Zdb = mk.laplace_surface_log(x, t, sigma, omega, floor_db=-60.0)

    SIG, OM = np.meshgrid(sigma, omega / (2 * np.pi), indexing="ij")

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(SIG, OM, Zdb, cmap="magma",
                           linewidth=0, antialiased=True, rcount=120, ccount=120)
    ax.set_xlabel("sigma  (atenuacion)")
    ax.set_ylabel("f = omega/2pi  [Hz]")
    ax.set_zlabel("|X(s)|  [dB]")
    ax.set_title("Topografia del plano de Laplace: crestas = polos resonantes")
    ax.view_init(elev=35, azim=-60)
    fig.colorbar(surf, shrink=0.5, aspect=12, label="dB")
    fig.tight_layout()
    fig.savefig(_p("03_laplace_surface.png"), dpi=110)
    plt.close(fig)
    print("  [fig]  03_laplace_surface.png")

    # Exportar superficie (submuestreada) a JSON para el frontend WebGL.
    step_s = max(1, len(sigma) // 96)
    step_o = max(1, len(omega) // 96)
    Zlin = mk.laplace_surface(x, t, sigma[::step_s], omega[::step_o])
    data = {
        "sigma": sigma[::step_s].tolist(),
        "freq_hz": (omega[::step_o] / (2 * np.pi)).tolist(),
        "Z": Zlin.tolist(),                     # |X(s)| lineal, shape [Ns][Nw]
        "z_max": float(Zlin.max()),
    }
    with open(_p("laplace_surface.json"), "w") as f:
        json.dump(data, f)
    print(f"  [json] laplace_surface.json  ({Zlin.shape[0]}x{Zlin.shape[1]})")


# =============================================================================
# 3. Distribucion de Wigner-Ville
# =============================================================================
def demo_wigner(fs=4000.0):
    print("\n[3] Distribucion de Wigner-Ville  W(t, omega)")
    N = 512
    t = np.arange(N) / fs
    # chirp lineal + tono estable -> el chirp es una diagonal en (t,f).
    chirp = np.sin(2 * np.pi * (200 * t + 0.5 * 1500 * t ** 2))
    tone = 0.6 * np.sin(2 * np.pi * 800 * t)
    x = chirp + tone

    tt, ff, W = mk.wigner_ville(x, fs=fs)
    pos = ff >= 0
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.pcolormesh(tt * 1e3, ff[pos], W[pos, :],
                       cmap="turbo", shading="auto")
    ax.set_title("Wigner-Ville: densidad de energia en el espacio de fases")
    ax.set_xlabel("t [ms]"); ax.set_ylabel("f [Hz]")
    ax.set_ylim(0, 1800)
    fig.colorbar(im, label="W(t, omega)")
    fig.tight_layout()
    fig.savefig(_p("04_wigner_ville.png"), dpi=110)
    plt.close(fig)
    print("  [fig]  04_wigner_ville.png")


# =============================================================================
# 4. Rotacion 4D con cuaterniones + proyeccion a audio
# =============================================================================
def demo_quaternion_4d(fs=22050.0):
    print("\n[4] Rotacion 4D (cuaterniones) del estado [t, omega, sigma, x]")
    dur = 0.75
    N = int(fs * dur)
    t = np.arange(N) / fs
    f0 = 220.0
    x = np.zeros(N)
    for k in range(1, 7):
        x += (0.6 / k) * np.sin(2 * np.pi * f0 * k * t)
    x *= np.exp(-2.5 * t)                      # envolvente decreciente (sigma real)

    omega_inst = mk.instantaneous_frequency(x, fs)
    sigma_env = -np.gradient(np.log(np.abs(x) + 1e-6)) * fs   # atenuacion instantanea
    V = mk.build_state_vectors(t, omega_inst, sigma_env, x)   # (N,4)

    # Barrido de angulo -> tres timbres distintos por rotacion isoclinica.
    fig = plt.figure(figsize=(13, 4))
    for i, theta_deg in enumerate([0, 45, 90]):
        theta = np.deg2rad(theta_deg)
        Vr = mk.isoclinic_rotation(V, theta,
                                   uL=[0, 1, 1], uR=[1, 0, 1])
        y = mk.project_4d_to_1d(Vr, direction=[0, 0, 0, 1])
        P3 = mk.project_4d_to_3d(Vr)            # nube 3D para visualizar
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.scatter(P3[:, 0], P3[:, 1], P3[:, 2], c=y, cmap="plasma", s=2)
        ax.set_title(f"theta = {theta_deg} grados")
        ax.set_xlabel("t'"); ax.set_ylabel("omega'"); ax.set_zlabel("sigma'")
        if theta_deg == 90:
            save_wav("audio_4d_rot90.wav", y, fs)
        if theta_deg == 45:
            save_wav("audio_4d_rot45.wav", y, fs)
    fig.suptitle("Nube 4D->3D del estado rotado (color = amplitud proyectada)")
    fig.tight_layout()
    fig.savefig(_p("05_quaternion_4d.png"), dpi=110)
    plt.close(fig)
    print("  [fig]  05_quaternion_4d.png")

    save_wav("audio_original.wav", x, fs)


# =============================================================================
# 5. Audio real rotado por FrFT (procesado por bloques OLA)
# =============================================================================
def demo_audio_frft(fs=22050.0):
    print("\n[5] Audio rotado por FrFT (OLA por bloques)")
    dur = 1.5
    N = int(fs * dur)
    t = np.arange(N) / fs
    # motivo: acorde + transitorios periodicos
    x = np.zeros(N)
    for f in (261.63, 329.63, 392.0):          # do-mi-sol
        x += np.sin(2 * np.pi * f * t)
    x *= 0.3
    click = (np.sin(2 * np.pi * 30 * t) > 0.99).astype(float)
    x += 0.5 * click                            # transitorios

    for a in (0.15, 0.5):
        y = mk.frft_process_audio(x, a, frame=1024, hop=256)
        save_wav(f"audio_frft_a{a}.wav", y, fs)

    save_wav("audio_frft_source.wav", x, fs)


# =============================================================================
def main():
    print("=" * 68)
    print(" QUANTUM-LAPLACE-AUDIO-3D  ::  simulacion offline (python_core)")
    print("=" * 68)
    demo_frft()
    demo_laplace()
    demo_wigner()
    demo_quaternion_4d()
    demo_audio_frft()

    # Metadatos de la señal para el frontend.
    with open(_p("signal.json"), "w") as f:
        json.dump({
            "f0": 440.0, "n_harmonics": 5,
            "note": "generado por run_simulation.py",
        }, f)

    print("\n" + "=" * 68)
    print(" LISTO.  Revisa las salidas en python_core/output/:")
    for fn in sorted(os.listdir(OUT)):
        print("   -", fn)
    print("=" * 68)


if __name__ == "__main__":
    main()
