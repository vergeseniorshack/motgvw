// 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
// signal.ts
// -----------------------------------------------------------------------------
// Genera la señal armonica que alimenta tanto el visor de Wigner-Ville como la
// nube 4D, a partir de los MISMOS parametros del panel (f0, armonicos, sigma,
// alpha). Asi ambas vistas reflejan exactamente el sonido/estado actual.

export interface SignalParams {
  N: number;        // numero de muestras (potencia de 2 para Wigner)
  f0Norm: number;   // fundamental como fraccion de Nyquist (0..1)
  numHarmonics: number;
  sigma: number;    // atenuacion (envolvente + inclinacion espectral)
  alpha: number;    // orden FrFT (fase cuadratica = chirp)
}

const DISP = 0.28; // debe coincidir con phaseSynth.DISP

/** Señal temporal x[n] (real). */
export function harmonicSignal(p: SignalParams): Float64Array {
  const { N, f0Norm, numHarmonics, sigma, alpha } = p;
  const w0 = Math.max(0.01, f0Norm) * Math.PI; // frecuencia digital fundamental
  const decay = 1.5 + Math.max(0, sigma) * 2.5; // envolvente exponencial (eje real s)
  const x = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const env = Math.exp((-decay * n) / N);
    let s = 0;
    for (let k = 1; k <= numHarmonics; k++) {
      const amp = (1 / k) * Math.exp(-sigma * (k - 1));
      const phase = Math.PI * alpha * k * k * DISP;
      s += amp * Math.sin(w0 * k * n + phase);
    }
    x[n] = s * env;
  }
  return x;
}

/**
 * Vectores de estado 4D  V = [t, omega, sigma, x]  normalizados a [-1,1].
 * omega se estima por la derivada (velocidad de fase) y sigma por la pendiente
 * de la log-envolvente, replicando build_state_vectors de math_kernel.py.
 */
export function stateVectors4D(p: SignalParams): Float64Array {
  const x = harmonicSignal(p);
  const N = x.length;
  const V = new Float64Array(N * 4);

  // Derivada (proxy de omega) y log-envolvente (proxy de sigma).
  const omega = new Float64Array(N);
  const sig = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const xp = x[Math.min(n + 1, N - 1)];
    const xm = x[Math.max(n - 1, 0)];
    omega[n] = (xp - xm) * 0.5 * N * 0.02;
    const a1 = Math.log(Math.abs(x[Math.min(n + 1, N - 1)]) + 1e-4);
    const a0 = Math.log(Math.abs(xm) + 1e-4);
    sig[n] = -(a1 - a0);
  }

  const norm = (arr: Float64Array): number => {
    let m = 1e-9;
    for (let i = 0; i < arr.length; i++) m = Math.max(m, Math.abs(arr[i]));
    return m;
  };
  const mx = norm(x);
  const mo = norm(omega);
  const ms = norm(sig);

  for (let n = 0; n < N; n++) {
    V[n * 4 + 0] = (n / N) * 2 - 1;   // t en [-1,1]
    V[n * 4 + 1] = omega[n] / mo;     // omega norm
    V[n * 4 + 2] = sig[n] / ms;       // sigma norm
    V[n * 4 + 3] = x[n] / mx;         // amplitud norm
  }
  return V;
}
