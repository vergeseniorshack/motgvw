// 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
// fft.ts
// -----------------------------------------------------------------------------
// FFT compleja iterativa (Cooley-Tukey, radix-2 in-place) y utilidades DSP en el
// cliente: IFFT y señal analitica (Hilbert via FFT). N debe ser potencia de 2.

export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  // Permutacion por inversion de bits.
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len >> 1; k++) {
        const a = i + k;
        const b = a + (len >> 1);
        const vr = re[b] * cr - im[b] * ci;
        const vi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - vr;
        im[b] = im[a] - vi;
        re[a] += vr;
        im[a] += vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

export function ifft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fft(re, im);
  for (let i = 0; i < n; i++) {
    re[i] /= n;
    im[i] = -im[i] / n;
  }
}

/** Señal analitica x_a = x + j*H{x} via FFT (multiplicador de Hilbert). */
export function analyticSignal(x: Float64Array): { re: Float64Array; im: Float64Array } {
  const n = x.length;
  const re = Float64Array.from(x);
  const im = new Float64Array(n);
  fft(re, im);
  const half = n >> 1;
  for (let k = 0; k < n; k++) {
    let h: number;
    if (k === 0 || k === half) h = 1;
    else if (k < half) h = 2;
    else h = 0;
    re[k] *= h;
    im[k] *= h;
  }
  ifft(re, im);
  return { re, im };
}
