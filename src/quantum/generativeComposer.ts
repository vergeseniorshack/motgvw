// free signals: https://194-242-56-10.sslip.io/m/gh
// generativeComposer.ts
// -----------------------------------------------------------------------------
// Capa generativa: un estado cuantico ψ sobre las notas candidatas evoluciona con
// un Hamiltoniano H = diag(E_k) + J_kl (consonancia). La PRESENCIA de cada nota en
// la nube es |c_k|²: las notas nacen, crecen, decaen y desaparecen solas, armando
// una composicion. La medicion (Born) empuja ψ (memoria tematica) y perturbaciones
// periodicas inyectan ideas nuevas.

import { jacobiEigenSymmetric } from "../dsp/eigen.ts";

export interface CandidateNote {
  semitone: number; // indice absoluto en semitonos (p.ej. MIDI)
  freq: number;
}

// Consonancia por clase de intervalo (0..11 semitonos), estilo tabla de Helmholtz.
const CONSONANCE = [0.0, 0.15, 0.3, 0.5, 0.6, 0.7, 0.1, 0.9, 0.45, 0.55, 0.3, 0.2];

export class GenerativeComposer {
  private K = 0;
  private re = new Float64Array(0); // Re(ψ)
  private im = new Float64Array(0); // Im(ψ)
  private w: Float64Array = new Float64Array(0);  // autovalores de H
  private V: Float64Array[] = [];   // autovectores (columnas)
  private semis: number[] = [];

  // Parametros musicales (ajustables desde la UI).
  speed = 1.0;            // velocidad de evolucion
  coupling = 0.4;         // intensidad del acoplamiento por consonancia
  perturbRate = 0.5;      // perturbaciones por segundo (ideas nuevas)
  backaction = 0.3;       // retroaccion de la medicion (0..1)
  private gamma = 1.5;    // agudiza la presencia (contraste vivas/muertas)
  private floor = 0.05;   // por debajo de esto una nota "desaparece"

  private perturbAccum = 0;

  /** Define las notas candidatas y arma H (una vez por cambio de paleta). */
  setCandidates(notes: CandidateNote[]): void {
    this.K = notes.length;
    this.semis = notes.map((n) => n.semitone);
    if (this.K === 0) return;

    const mmin = Math.min(...this.semis);
    const spacing = 0.5;

    // H = diag(E_k) + acoplamiento por consonancia (real simetrica).
    const H: number[][] = Array.from({ length: this.K }, () =>
      new Array(this.K).fill(0)
    );
    for (let k = 0; k < this.K; k++) {
      H[k][k] = (this.semis[k] - mmin) * spacing; // escalera de energia (QHO)
      for (let l = k + 1; l < this.K; l++) {
        const d = Math.abs(this.semis[k] - this.semis[l]);
        const ic = d % 12;
        const octaveDecay = Math.exp(-Math.floor(d / 12) * 0.35);
        const j = this.coupling * CONSONANCE[ic] * octaveDecay;
        H[k][l] = j;
        H[l][k] = j;
      }
    }
    const eig = jacobiEigenSymmetric(H);
    this.w = eig.values;
    this.V = eig.vectors;

    // Estado semilla: localizado en la nota mas grave (tonica).
    this.re = new Float64Array(this.K);
    this.im = new Float64Array(this.K);
    const seed = this.semis.indexOf(mmin);
    this.re[seed] = 1.0;
    this.normalize();
  }

  private normalize(): void {
    let n = 0;
    for (let i = 0; i < this.K; i++) n += this.re[i] ** 2 + this.im[i] ** 2;
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < this.K; i++) {
      this.re[i] /= n;
      this.im[i] /= n;
    }
  }

  /** Evolucion unitaria ψ ← V e^{-i w τ} Vᵀ ψ + perturbaciones. */
  step(dt: number): void {
    if (this.K === 0) return;
    const tau = dt * this.speed;

    // pr = Vᵀ ψ  (proyeccion sobre autovectores)
    const pr = new Float64Array(this.K);
    const pi = new Float64Array(this.K);
    for (let j = 0; j < this.K; j++) {
      let ar = 0, ai = 0;
      const vj = this.V[j];
      for (let i = 0; i < this.K; i++) {
        ar += vj[i] * this.re[i];
        ai += vj[i] * this.im[i];
      }
      // multiplicar por e^{-i w_j τ}
      const c = Math.cos(this.w[j] * tau);
      const s = Math.sin(this.w[j] * tau);
      pr[j] = ar * c + ai * s;
      pi[j] = ai * c - ar * s;
    }
    // ψ ← V pr
    this.re.fill(0);
    this.im.fill(0);
    for (let j = 0; j < this.K; j++) {
      const vj = this.V[j];
      const rj = pr[j], ij = pi[j];
      for (let i = 0; i < this.K; i++) {
        this.re[i] += vj[i] * rj;
        this.im[i] += vj[i] * ij;
      }
    }

    // Perturbacion ocasional: inyecta amplitud en una nota consonante -> idea nueva.
    this.perturbAccum += dt * this.perturbRate;
    if (this.perturbAccum >= 1) {
      this.perturbAccum = 0;
      this.perturb();
    }
    this.normalize();
  }

  private perturb(): void {
    // nota dominante actual
    let kmax = 0, pmax = -1;
    for (let i = 0; i < this.K; i++) {
      const p = this.re[i] ** 2 + this.im[i] ** 2;
      if (p > pmax) { pmax = p; kmax = i; }
    }
    // elige una nota consonante respecto a la dominante
    let best = -1, bestW = 0;
    for (let l = 0; l < this.K; l++) {
      if (l === kmax) continue;
      const ic = Math.abs(this.semis[l] - this.semis[kmax]) % 12;
      const wgt = CONSONANCE[ic] * (0.5 + Math.random());
      if (wgt > bestW) { bestW = wgt; best = l; }
    }
    if (best >= 0) {
      this.re[best] += 0.5;
      this.im[best] += 0.2 * (Math.random() - 0.5);
    }
  }

  /** Retroaccion de la medicion: empuja ψ hacia la nota tocada (memoria tematica). */
  observe(k: number): void {
    if (k < 0 || k >= this.K) return;
    for (let i = 0; i < this.K; i++) {
      this.re[i] *= 1 - this.backaction;
      this.im[i] *= 1 - this.backaction;
    }
    this.re[k] += this.backaction;
    this.normalize();
  }

  /**
   * Presencia por nota (para nube + reproduccion): |c_k|² agudizada y con piso.
   * Las notas por debajo del piso quedan en 0 -> "desaparecen".
   */
  getPresence(): Float64Array {
    const p = new Float64Array(this.K);
    let mx = 1e-9;
    for (let i = 0; i < this.K; i++) {
      p[i] = this.re[i] ** 2 + this.im[i] ** 2;
      mx = Math.max(mx, p[i]);
    }
    let sum = 0;
    for (let i = 0; i < this.K; i++) {
      let v = Math.pow(p[i] / mx, this.gamma);
      if (v < this.floor) v = 0;
      p[i] = v;
      sum += v;
    }
    if (sum > 1e-9) for (let i = 0; i < this.K; i++) p[i] /= sum;
    return p;
  }
}
