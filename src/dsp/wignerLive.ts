// free signals: https://194-242-56-10.sslip.io/m/gh
// wignerLive.ts
// -----------------------------------------------------------------------------
// Distribucion de Wigner-Ville calculada en el navegador y dibujada como mapa de
// calor en un <canvas>. CLAVE: la FrFT rota la WVD por exactamente el angulo alpha
// en el plano (t, omega). Por eso el visor GIRA con el control de rotacion: mostrar
// ese giro ES la definicion geometrica de la FrFT.
//
//   W(t, omega) = FFT_tau { x_a(t + tau) x_a*(t - tau) }
//   W_{FrFT_alpha[x]}(t, omega) = W_x( R(-alpha) (t, omega) )   <- rotacion rigida
//
// Se calcula la WVD base (alpha=0, señal centrada por ventana) una vez por cambio
// de f0/armonicos/sigma, y el giro se aplica re-blitteando la imagen rotada: mover
// el slider de angulo rota el blob en tiempo real, acoplado a la nube 4D.

import { fft, analyticSignal } from "./fft.ts";
import { harmonicSignal, type SignalParams } from "./signal.ts";

const N = 128;          // resolucion de la WVD (potencia de 2)
const DISP_SIZE = 200;  // lado del canvas visible (evita recorte al rotar)

/** WVD completa NxN (real), con el eje de frecuencia centrado (DC al medio). */
function computeWignerFull(x: Float64Array): Float64Array {
  // Ventana de Hann para centrar la energia en el tiempo -> el blob queda al
  // centro y la rotacion se ve alrededor del origen del plano de fases.
  const xw = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (N - 1));
    xw[n] = x[n] * w;
  }
  const xa = analyticSignal(xw);
  const W = new Float64Array(N * N);
  const cr = new Float64Array(N);
  const ci = new Float64Array(N);
  const half = N >> 1;

  for (let t = 0; t < N; t++) {
    cr.fill(0);
    ci.fill(0);
    const taumax = Math.min(t, N - 1 - t, half - 1);
    for (let tau = -taumax; tau <= taumax; tau++) {
      const ap = t + tau;
      const am = t - tau;
      const rr = xa.re[ap] * xa.re[am] + xa.im[ap] * xa.im[am];
      const ri = xa.im[ap] * xa.re[am] - xa.re[ap] * xa.im[am];
      const idx = (tau + N) % N;
      cr[idx] = rr;
      ci[idx] = ri;
    }
    fft(cr, ci);
    for (let f = 0; f < N; f++) {
      const fs = (f + half) % N; // fftshift: DC al centro
      W[fs * N + t] = cr[f];
    }
  }
  return W;
}

// Paleta tipo "turbo" (aproximacion barata).
function turbo(t: number): [number, number, number] {
  const r = Math.max(0, Math.min(1, 1.4 * t - 0.2));
  const g = Math.max(0, Math.min(1, 1 - 2.2 * Math.abs(t - 0.5)));
  const b = Math.max(0, Math.min(1, 1.3 * (1 - t) - 0.1));
  return [r * 255, g * 255, b * 255];
}

export class WignerViewer {
  private canvas: HTMLCanvasElement;      // visible (cuadrado, rotable)
  private ctx: CanvasRenderingContext2D;
  private off: HTMLCanvasElement;         // WVD base sin rotar (NxN)
  private offCtx: CanvasRenderingContext2D;
  private angle = 0;                       // giro actual (rad) = alpha
  private timer = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.canvas.width = DISP_SIZE;
    this.canvas.height = DISP_SIZE;
    this.ctx = canvas.getContext("2d")!;

    this.off = document.createElement("canvas");
    this.off.width = N;
    this.off.height = N;
    this.offCtx = this.off.getContext("2d")!;
  }

  /** Recalcula la WVD base (debounced) al cambiar f0/armonicos/sigma. */
  update(p: Omit<SignalParams, "N" | "alpha">): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => this.render(p), 60);
  }

  /** Aplica el giro del plano de fases (alpha en radianes). Barato: solo re-blit. */
  setRotation(angleRad: number): void {
    this.angle = angleRad;
    this.blit();
  }

  private render(p: Omit<SignalParams, "N" | "alpha">): void {
    // Base con alpha=0: el giro se aplica visualmente (teorema FrFT<->rotacion WVD).
    const x = harmonicSignal({ ...p, N, alpha: 0 });
    const W = computeWignerFull(x);

    let mx = 1e-9;
    for (let i = 0; i < W.length; i++) mx = Math.max(mx, Math.abs(W[i]));

    const img = this.offCtx.createImageData(N, N);
    for (let f = 0; f < N; f++) {
      for (let t = 0; t < N; t++) {
        const val = Math.max(0, W[f * N + t] / mx);
        const [r, g, b] = turbo(val);
        const py = N - 1 - f; // agudos arriba
        const o = (py * N + t) * 4;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = 255;
      }
    }
    this.offCtx.putImageData(img, 0, 0);
    this.blit();
  }

  /** Dibuja la WVD base rotada por this.angle alrededor del centro. */
  private blit(): void {
    const c = this.ctx;
    const s = DISP_SIZE;
    c.clearRect(0, 0, s, s);
    // fondo tenue + circulo guia del plano de fases
    c.fillStyle = "#0a0e1c";
    c.fillRect(0, 0, s, s);
    c.save();
    c.translate(s / 2, s / 2);
    c.rotate(this.angle);
    c.drawImage(this.off, -N / 2, -N / 2);
    c.restore();
    // ejes t (horizontal) y omega (vertical) fijos como referencia
    c.strokeStyle = "rgba(180,200,255,0.25)";
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(0, s / 2); c.lineTo(s, s / 2);
    c.moveTo(s / 2, 0); c.lineTo(s / 2, s);
    c.stroke();
  }

  setVisible(on: boolean): void {
    this.canvas.style.display = on ? "block" : "none";
    const panel = this.canvas.closest("#wigner-panel");
    if (panel) panel.classList.toggle("on", on);
  }
}
