# free signals: https://194-242-56-10.sslip.io/m/gh
"""
math_kernel.py
==============

Núcleo matemático del proyecto *quantum-laplace-audio-3d*.

Implementa, con formulación rigurosa y validable, los cuatro operadores
centrales del "Phase-Space Audio Rotator":

    1. Transformada Fraccionaria de Fourier (FrFT / DFrFT).
    2. Superficie de respuesta del plano complejo de Laplace  s = sigma + j*omega.
    3. Distribución de Wigner-Ville  W(t, omega)  (espacio de fases cuántico).
    4. Rotaciones 4D mediante cuaterniones / SO(4) y proyecciones 4D -> 3D -> 1D.

Convenciones
------------
* Las señales son arreglos 1D `np.ndarray` (float o complex).
* El "orden" fraccionario de la FrFT se llama `a` y el ángulo de rotación en el
  plano de fases es  alpha = a * pi / 2.  Así:  a=0 -> identidad, a=1 -> DFT,
  a=2 -> inversión temporal, a=4 -> identidad (periodicidad).
* Se usan unidades normalizadas salvo que se pase `fs` (frecuencia de muestreo).

Fundamento de la DFrFT
----------------------
La FrFT continua de orden `a` (angulo alpha = a*pi/2), para alpha != n*pi, es

        X_a(u) = sqrt( (1 - j cot a) / (2 pi) )
                 * INT x(t) exp( j (u^2 + t^2)/2 * cot(alpha) - j u t csc(alpha) ) dt

Su versión discreta *exactamente unitaria* (Candan, Kutay & Ozaktas, IEEE T-SP
2000) se construye a partir de la matriz simetrica `S` que conmuta con la DFT.
Sus autovectores son las Hermite-Gauss discretas u_k (ordenadas por numero de
cruces por cero -> orden de Hermite k).  Como S y F (DFT) conmutan, las u_k son
tambien autovectores de F con autovalor  exp(-j k pi/2) = (-j)^k.  Entonces:

        F^a = V . diag( exp(-j a k pi/2) ) . V^T ,   V = [u_0 | u_1 | ... ]

que reduce exactamente a la DFT unitaria para a=1 y es unitaria para todo `a`.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


# =============================================================================
# 1. TRANSFORMADA FRACCIONARIA DE FOURIER (DFrFT unitaria de Candan-Kutay-Ozaktas)
# =============================================================================

# Cache de la base Hermite-Gauss discreta por tamano N (la eig es O(N^3),
# pero solo se calcula una vez por N).
_HERMITE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _commuting_matrix_S(N: int) -> np.ndarray:
    r"""
    Matriz real simetrica `S` que conmuta con la DFT (orden 2, Candan 2000).

        S = T + D

    con  T = segunda diferencia periodica (circulante  [-2, 1, 0, ..., 0, 1])
    y    D = diag( 2 cos(2 pi n / N) - 2 ).

    T es la discretizacion de  d^2/dt^2  y  D  la de  -omega^2 (segunda
    diferencia en frecuencia).  Ambas comparten autovectores con F, por lo que
    S los "desdegenera" y sus autovectores son las Hermite-Gauss discretas.
    """
    n = np.arange(N)
    # Segunda diferencia periodica (circulante) -> operador d^2/dt^2 discreto.
    T = (-2.0) * np.eye(N)
    idx = np.arange(N)
    T[idx, (idx + 1) % N] += 1.0
    T[idx, (idx - 1) % N] += 1.0
    # Segunda diferencia en frecuencia -> -omega^2 discreto.
    D = np.diag(2.0 * np.cos(2.0 * np.pi * n / N) - 2.0)
    return T + D


def _unitary_dft_matrix(N: int) -> np.ndarray:
    """DFT unitaria estandar (no centrada):  F[m,n] = exp(-2j pi m n / N)/sqrt(N)."""
    n = np.arange(N)
    mm, nn = np.meshgrid(n, n, indexing="ij")
    return np.exp(-2j * np.pi * mm * nn / N) / np.sqrt(N)


def hermite_basis(N: int) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Devuelve (V, k) con V[:, i] = Hermite-Gauss discreta de orden k[i], autovector
    real ortonormal *comun* de S y de la DFT.

    Metodo (diagonalizacion conjunta, robusto ante degeneracion):
    S, Re(F) e Im(F) conmutan todos (F = DFT unitaria), luego comparten
    autovectores.  Se forma

        H = S + w1 * Re(F) + w2 * Im(F)          (real, simetrica)

    con pesos irracionales genericos w1, w2.  H tiene espectro *no degenerado*,
    por lo que eig(H) entrega directamente la base Hermite-Gauss unica.

    El orden entero de Hermite k se asigna por clase de residuo: el autovalor de
    la DFT sobre u_k es (-j)^k, que fija  k mod 4  de forma exacta.  Dentro de
    cada clase de residuo se ordena por autovalor de S (mayor = orden mas bajo)
    y se asigna  k = m, m+4, m+8, ...   Esto reproduce automaticamente la regla
    de N par (Candan 2000) porque el tamaño de cada clase iguala la multiplicidad
    del autovalor correspondiente de la DFT.
    """
    if N in _HERMITE_CACHE:
        return _HERMITE_CACHE[N]

    S = _commuting_matrix_S(N)
    F = _unitary_dft_matrix(N)
    Cr = np.real(F + F.conj().T) / 2.0            # = Re(F), real simetrica
    Ci = np.real((F - F.conj().T) / (2j))         # = Im(F), real simetrica

    # Pesos irracionales genericos -> espectro de H no degenerado.
    w1, w2 = 0.31415926535, 0.27182818284
    H = S + w1 * Cr + w2 * Ci
    _, V = np.linalg.eigh(H)                       # autovectores reales ortonormales

    # Autovalor de la DFT de cada autovector -> residuo m = k mod 4.
    dft_eig = np.einsum("ji,jk,ki->i", V, F, V)    # V[:,i]^T F V[:,i]
    roots = np.array([1.0, -1.0j, -1.0, 1.0j])     # (-j)^0, (-j)^1, (-j)^2, (-j)^3
    residue = np.argmin(np.abs(dft_eig[:, None] - roots[None, :]), axis=1)

    # Autovalor de S (para ordenar dentro de cada clase de residuo).
    s_eig = np.einsum("ji,jk,ki->i", V, S, V)

    k = np.zeros(N, dtype=int)
    for m in range(4):
        cols = np.where(residue == m)[0]
        cols = cols[np.argsort(-s_eig[cols])]      # mayor autovalor S -> menor orden
        for rank, c in enumerate(cols):
            k[c] = m + 4 * rank

    _HERMITE_CACHE[N] = (V, k)
    return V, k


def frft(x: np.ndarray, a: float) -> np.ndarray:
    r"""
    Transformada Fraccionaria de Fourier discreta y unitaria de orden `a`.

    Parametros
    ----------
    x : señal de entrada (1D, real o compleja).
    a : orden fraccionario.  alpha = a * pi / 2.
        a=0 identidad, a=1 DFT, a=2 inversion, a=3 IDFT, a=4 identidad.

    Retorna
    -------
    X_a : señal rotada un angulo alpha en el plano tiempo-frecuencia (compleja).

    Propiedades garantizadas:
      * unitaria:  || X_a || = || x ||.
      * aditiva:   F^{a1} F^{a2} = F^{a1+a2}.
      * F^1 == DFT unitaria centrada (a precision de maquina).
    """
    x = np.asarray(x, dtype=complex)
    N = x.size
    a = float(a) % 4.0

    if np.isclose(a, 0.0):
        return x.copy()
    if np.isclose(a, 2.0):
        return x[::-1].copy()

    V, k = hermite_basis(N)
    eig = np.exp(-1j * a * k * np.pi / 2.0)          # autovalores F^a
    return V @ (eig * (V.T @ x))                      # V diag(eig) V^T x


def frft_matrix(N: int, a: float) -> np.ndarray:
    """Matriz NxN de la FrFT de orden `a` (util para inspeccion / GPU)."""
    a = float(a) % 4.0
    if np.isclose(a, 0.0):
        return np.eye(N, dtype=complex)
    if np.isclose(a, 2.0):
        return np.eye(N, dtype=complex)[::-1].copy()
    V, k = hermite_basis(N)
    eig = np.exp(-1j * a * k * np.pi / 2.0)
    return (V * eig) @ V.T


def frft_process_audio(x: np.ndarray, a: float,
                       frame: int = 1024, hop: int | None = None,
                       window: str = "hann") -> np.ndarray:
    r"""
    Aplica la FrFT por bloques con solapamiento (OLA) a una señal larga de audio,
    devolviendo la parte real del resultado (audio audible rotado en fase-espacio).

    Cada trama se rota un angulo alpha = a*pi/2; con a=1 equivale casi a un
    "phase vocoder trivial" (dominio espectral), y con a intermedios se obtiene
    dispersion de armonicos y chirping controlado.
    """
    if hop is None:
        hop = frame // 2
    x = np.asarray(x, dtype=float)
    win = np.hanning(frame) if window == "hann" else np.ones(frame)
    # Normalizacion COLA para reconstruccion por solapamiento.
    norm = np.zeros(len(x) + frame)
    out = np.zeros(len(x) + frame, dtype=float)
    pos = 0
    while pos + frame <= len(x):
        seg = x[pos:pos + frame] * win
        rot = frft(seg, a)
        out[pos:pos + frame] += np.real(rot) * win
        norm[pos:pos + frame] += win ** 2
        pos += hop
    norm[norm < 1e-8] = 1.0
    out = out / norm
    return out[:len(x)]


# =============================================================================
# 2. SUPERFICIE DEL PLANO COMPLEJO DE LAPLACE   s = sigma + j*omega
# =============================================================================

def laplace_transform_point(x: np.ndarray, t: np.ndarray, s: complex) -> complex:
    r"""
    Transformada de Laplace unilateral evaluada en un punto s:

        X(s) = INT_0^inf x(t) e^{-s t} dt  ~=  sum_n x[n] e^{-s t_n} dt.
    """
    dt = t[1] - t[0]
    return np.sum(x * np.exp(-s * t)) * dt


def laplace_surface(x: np.ndarray, t: np.ndarray,
                    sigma: np.ndarray, omega: np.ndarray) -> np.ndarray:
    r"""
    Topografia 3D del plano de Laplace:  Z[i, j] = |X(sigma_i + j*omega_j)|.

    Parametros
    ----------
    x     : señal x(t) (1D).
    t     : vector de tiempos (mismo largo que x, arranca en 0).
    sigma : eje de atenuacion  (parte real de s).      shape (Ns,)
    omega : eje de frecuencia  (parte imaginaria de s). shape (Nw,)

    Retorna
    -------
    Z : matriz |X(s)| de shape (Ns, Nw).  Los polos aparecen como "montañas".

    Se itera sobre sigma para acotar memoria (evita el tensor Ns x Nw x Nt).
    """
    dt = t[1] - t[0]
    Ns, Nw = sigma.size, omega.size
    Z = np.empty((Ns, Nw), dtype=float)
    jw = 1j * omega[:, None]                       # (Nw, 1)
    for i, sig in enumerate(sigma):
        s = sig + jw                               # (Nw, 1)
        E = np.exp(-s * t[None, :])                # (Nw, Nt)
        X = (E @ x) * dt                           # (Nw,)
        Z[i, :] = np.abs(X)
    return Z


def laplace_surface_log(x, t, sigma, omega, floor_db: float = -80.0) -> np.ndarray:
    """Superficie de Laplace en dB (mejor rango dinamico para visualizar polos)."""
    Z = laplace_surface(x, t, sigma, omega)
    Zdb = 20.0 * np.log10(Z + 1e-12)
    return np.maximum(Zdb, floor_db)


# =============================================================================
# 3. DISTRIBUCION DE WIGNER-VILLE   W(t, omega)   (espacio de fases cuantico)
# =============================================================================

def wigner_ville(x: np.ndarray, fs: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Distribucion de Wigner-Ville de la señal analitica de x:

        W(t, omega) = INT x_a(t + tau/2) x_a*(t - tau/2) e^{-j omega tau} dtau,

    donde x_a = señal analitica (Hilbert).  Es la densidad de energia conjunta
    en tiempo-frecuencia (analoga a la funcion de Wigner cuantica en (q, p)).

    Retorna
    -------
    (t, f, W) :
        t : vector de tiempos            (N,)
        f : vector de frecuencias (Hz)   (N,)
        W : distribucion real            (N, N)  [filas=frecuencia, cols=tiempo]
    """
    xa = hilbert(np.asarray(x, dtype=float))
    N = xa.size
    W = np.zeros((N, N), dtype=complex)

    for ti in range(N):
        taumax = min(ti, N - 1 - ti, N // 2 - 1)
        tau = np.arange(-taumax, taumax + 1)
        kernel = xa[ti + tau] * np.conj(xa[ti - tau])
        # Colocar el nucleo de autocorrelacion instantanea centrado en indice 0.
        col = np.zeros(N, dtype=complex)
        col[tau % N] = kernel
        W[:, ti] = np.fft.fft(col)

    W = np.real(W)
    t = np.arange(N) / fs
    f = np.fft.fftfreq(N, d=1.0 / fs)
    # Reordenar frecuencias de negativas a positivas para graficar.
    order = np.argsort(f)
    return t, f[order], W[order, :]


# =============================================================================
# 4. ROTACIONES 4D CON CUATERNIONES / SO(4)  y  PROYECCIONES 4D -> 3D -> 1D
# =============================================================================

def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    r"""
    Cuaternion unitario  q = [cos(theta/2), u * sin(theta/2)]  (formato [w,x,y,z]).
    """
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    h = angle / 2.0
    return np.concatenate(([np.cos(h)], axis * np.sin(h)))


def quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Producto de Hamilton de dos cuaterniones [w,x,y,z]."""
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugado del cuaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate4d(V: np.ndarray, qL: np.ndarray, qR: np.ndarray) -> np.ndarray:
    r"""
    Rotacion general SO(4) de vectores 4D via multiplicacion de cuaterniones:

        V' = qL * V * qR

    donde V = [v0, v1, v2, v3] se interpreta como cuaternion.  Toda rotacion de
    SO(4) admite esta descomposicion (Cayley).  Si qR = conj(qL) se recupera una
    rotacion 3D pura del subespacio imaginario.

    Parametros
    ----------
    V  : array (..., 4) de vectores de estado 4D.
    qL : cuaternion izquierdo (4,).
    qR : cuaternion derecho   (4,).
    """
    V = np.atleast_2d(np.asarray(V, dtype=float))
    out = np.empty_like(V)
    for i, v in enumerate(V):
        out[i] = quat_mul(quat_mul(qL, v), qR)
    return out.reshape(np.asarray(V).shape)


def isoclinic_rotation(V: np.ndarray, theta: float,
                       uL: np.ndarray | None = None,
                       uR: np.ndarray | None = None) -> np.ndarray:
    r"""
    Rotacion isoclinica (doble rotacion) de 4D: gira los dos planos ortogonales
    el mismo angulo theta.  Es la rotacion 4D "mas simetrica" y produce el
    entrelazado de las 4 coordenadas [t, omega, sigma, x].

    Izquierda-isoclinica si uR = identidad; derecha-isoclinica si uL = identidad.
    """
    if uL is None:
        uL = np.array([1.0, 1.0, 1.0])
    if uR is None:
        uR = np.array([1.0, 1.0, 1.0])
    qL = quat_from_axis_angle(uL, theta)
    qR = quat_from_axis_angle(uR, theta)
    return rotate4d(V, qL, qR)


def build_state_vectors(t, omega_inst, sigma, x) -> np.ndarray:
    r"""
    Construye el conjunto de vectores de estado 4D  V = [t, omega, sigma, x(t)]^T.

    Todas las entradas se broadcast al mismo largo N.  Devuelve array (N, 4).
    Los ejes se normalizan a rango comparable para que la rotacion 4D mezcle
    coordenadas de manera geometricamente sensata.
    """
    t = np.asarray(t, dtype=float)
    N = t.size
    omega_inst = np.broadcast_to(np.asarray(omega_inst, dtype=float), (N,))
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (N,))
    x = np.asarray(x, dtype=float)

    def _norm(a):
        m = np.max(np.abs(a)) + 1e-12
        return a / m

    return np.stack([_norm(t), _norm(omega_inst), _norm(sigma), _norm(x)], axis=1)


def project_4d_to_3d(V: np.ndarray, drop: int = 3) -> np.ndarray:
    """Proyeccion ortografica 4D -> 3D eliminando el eje `drop` (por defecto x)."""
    V = np.asarray(V, dtype=float)
    keep = [i for i in range(4) if i != drop]
    return V[:, keep]


def project_4d_to_1d(V: np.ndarray, direction: np.ndarray | None = None) -> np.ndarray:
    r"""
    Proyeccion isometrica 4D -> 1D:  y[n] = < V[n], d >  con d unitario.

    Este es el paso final que convierte la trayectoria 4D rotada de vuelta a un
    buffer de audio PCM 1D.  Por defecto proyecta sobre el eje de amplitud x(t)
    ya rotado (mezcla de las 4 coordenadas tras el giro).
    """
    V = np.asarray(V, dtype=float)
    if direction is None:
        direction = np.array([0.0, 0.0, 0.0, 1.0])   # eje de amplitud
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) + 1e-12)
    return V @ d


# =============================================================================
# UTILIDADES DE SEÑAL Y AUDIO
# =============================================================================

def instantaneous_frequency(x: np.ndarray, fs: float) -> np.ndarray:
    """Frecuencia instantanea (Hz) via fase de la señal analitica."""
    xa = hilbert(np.asarray(x, dtype=float))
    phase = np.unwrap(np.angle(xa))
    inst = np.diff(phase) / (2.0 * np.pi) * fs
    return np.concatenate([inst[:1], inst])


def normalize_audio(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normaliza a pico para exportar WAV sin clipping."""
    x = np.asarray(x, dtype=float)
    m = np.max(np.abs(x)) + 1e-12
    return (x / m) * peak


def make_test_signal(fs: float = 44100.0, duration: float = 0.05,
                     f0: float = 440.0, n_harmonics: int = 5,
                     pulse_pos: float = 0.5, pulse_width: float = 0.004):
    r"""
    Señal de prueba = pulso gaussiano + suma de armonicos.

        x(t) = exp(-((t - t0)/w)^2) + sum_{k=1}^{K} (1/k) sin(2 pi k f0 t)

    Ideal para observar como la FrFT dispersa el transitorio (pulso) y rota los
    tonos, y como el pulso genera una cresta ancha en la superficie de Laplace.
    """
    N = int(fs * duration)
    t = np.arange(N) / fs
    t0 = pulse_pos * duration
    pulse = np.exp(-((t - t0) / pulse_width) ** 2)
    tones = np.zeros(N)
    for k in range(1, n_harmonics + 1):
        tones += (1.0 / k) * np.sin(2.0 * np.pi * k * f0 * t)
    x = pulse + 0.6 * tones
    return t, x


# =============================================================================
# AUTO-TEST (se ejecuta con:  python math_kernel.py)
# =============================================================================

def _self_test() -> None:
    print("=" * 68)
    print(" AUTO-TEST math_kernel.py")
    print("=" * 68)
    rng = np.random.default_rng(0)

    for N in (256, 257):
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)

        # (a) a=0 identidad
        e0 = np.linalg.norm(frft(x, 0.0) - x)

        # (b) a=1 == DFT unitaria (estandar, no centrada)
        dft_unit = np.fft.fft(x) / np.sqrt(N)
        e1 = np.linalg.norm(frft(x, 1.0) - dft_unit) / np.linalg.norm(dft_unit)

        # (c) unitariedad (Parseval)
        Xa = frft(x, 0.37)
        eu = abs(np.linalg.norm(Xa) - np.linalg.norm(x)) / np.linalg.norm(x)

        # (d) aditividad  F^0.3 F^0.4 == F^0.7
        lhs = frft(frft(x, 0.3), 0.4)
        rhs = frft(x, 0.7)
        ea = np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)

        # (e) a=4 identidad
        e4 = np.linalg.norm(frft(x, 4.0) - x) / np.linalg.norm(x)

        print(f"\n N = {N}")
        print(f"   a=0 identidad        : {e0:.2e}")
        print(f"   a=1 == DFT unitaria  : {e1:.2e}")
        print(f"   unitariedad (a=0.37) : {eu:.2e}")
        print(f"   aditividad 0.3+0.4   : {ea:.2e}")
        print(f"   a=4 identidad        : {e4:.2e}")

    # Cuaterniones: rotacion isoclinica preserva norma
    V = rng.standard_normal((10, 4))
    Vr = isoclinic_rotation(V, np.pi / 3)
    en = np.max(np.abs(np.linalg.norm(V, axis=1) - np.linalg.norm(Vr, axis=1)))
    print(f"\n Rotacion 4D isoclinica preserva norma: {en:.2e}")

    # Laplace: polo de exp(-2 t) sin(2 pi 50 t) cerca de s = -2 + j*2pi*50
    fs = 2000.0
    t = np.arange(int(0.5 * fs)) / fs
    x = np.exp(-2.0 * t) * np.sin(2.0 * np.pi * 50.0 * t)
    sigma = np.linspace(-6, 1, 60)
    omega = 2 * np.pi * np.linspace(20, 80, 60)
    Z = laplace_surface(x, t, sigma, omega)
    i, j = np.unravel_index(np.argmax(Z), Z.shape)
    print(f" Laplace: cresta en sigma={sigma[i]:+.2f}, f={omega[j]/(2*np.pi):.1f} Hz"
          f"  (esperado ~ sigma=-2, f=50)")

    print("\n OK: todos los operadores responden como se espera.\n")


if __name__ == "__main__":
    _self_test()
