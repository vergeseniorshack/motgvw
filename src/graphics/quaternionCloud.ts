// quaternionCloud.ts
// -----------------------------------------------------------------------------
// Nube 4D multi-nota. Cada nota (fuente) genera su propia sub-nube de vectores de
// estado V = [t, omega, sigma, x] a partir de una sinusoide a su frecuencia. La
// nube se rota en SO(4) por una rotacion isoclinica de angulo theta y se proyecta
// 4D -> 3D. Cada punto se colorea por su nota.
//
// Ademas expone getWeights(): al girar, la proyeccion de cada sub-nube sobre el
// eje de amplitud cambia -> ese "peso" alimenta el colapso de Born que TOCA la
// nube (la rotacion se vuelve musica).

import * as THREE from "three";
import { quatFromAxisAngle, rotate4, type Quat } from "../dsp/quaternion.ts";
import { stateVectors4D } from "../dsp/signal.ts";

export interface CloudSource {
  f0Norm: number;              // frecuencia normalizada (fraccion de Nyquist)
  color: [number, number, number];
}

const PTS_PER_SOURCE = 256;

export class QuaternionCloud {
  readonly object: THREE.Points;
  private geometry: THREE.BufferGeometry;

  private base = new Float64Array(0);      // vectores 4D base (total*4)
  private srcColor = new Float32Array(0);  // color base por punto (total*3)
  private srcIndex: Int32Array = new Int32Array(0);
  private nSources = 0;
  private total = 0;
  private weights = new Float64Array(0);   // peso de colapso por fuente
  private ampBright = new Float32Array(0); // brillo por punto (proyeccion amplitud)
  private activation = new Float64Array(0);// glow por fuente (0..1), decae en el tiempo
  private presenceCur = new Float64Array(0);   // presencia actual por fuente (0..1)
  private presenceTarget = new Float64Array(0);// presencia objetivo (generativo)
  private glowEnabled = false;
  private theta = 0;
  private scale = 1.6;

  constructor() {
    this.geometry = new THREE.BufferGeometry();
    const material = new THREE.PointsMaterial({
      size: 0.04,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.object = new THREE.Points(this.geometry, material);
    this.object.visible = false;
  }

  /** Define las fuentes (notas) y regenera la nube. */
  setSources(sources: CloudSource[], sigma: number, alpha: number): void {
    this.nSources = sources.length;
    if (this.nSources === 0) {
      this.total = 0;
      this.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
      this.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
      return;
    }
    const M = PTS_PER_SOURCE;
    this.total = M * this.nSources;
    this.base = new Float64Array(this.total * 4);
    this.srcColor = new Float32Array(this.total * 3);
    this.srcIndex = new Int32Array(this.total);
    this.weights = new Float64Array(this.nSources);
    this.ampBright = new Float32Array(this.total);
    this.activation = new Float64Array(this.nSources);
    this.presenceCur = new Float64Array(this.nSources).fill(1);
    this.presenceTarget = new Float64Array(this.nSources).fill(1);

    for (let s = 0; s < this.nSources; s++) {
      const V = stateVectors4D({
        N: M,
        f0Norm: sources[s].f0Norm,
        numHarmonics: 4,
        sigma,
        alpha,
      });
      const [cr, cg, cb] = sources[s].color;
      for (let i = 0; i < M; i++) {
        const g = (s * M + i);
        this.base[g * 4 + 0] = V[i * 4 + 0];
        this.base[g * 4 + 1] = V[i * 4 + 1];
        this.base[g * 4 + 2] = V[i * 4 + 2];
        this.base[g * 4 + 3] = V[i * 4 + 3];
        this.srcColor[g * 3 + 0] = cr;
        this.srcColor[g * 3 + 1] = cg;
        this.srcColor[g * 3 + 2] = cb;
        this.srcIndex[g] = s;
      }
    }

    this.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.total * 3), 3));
    this.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(this.total * 3), 3));
    this.applyRotation();
  }

  setTheta(theta: number): void {
    this.theta = theta;
    this.applyRotation();
  }

  setVisible(on: boolean): void {
    this.object.visible = on;
  }
  isVisible(): boolean {
    return this.object.visible;
  }

  /** Pesos de colapso por fuente (normalizados) para el instante de rotacion actual. */
  getWeights(): Float64Array {
    const w = this.weights;
    let sum = 0;
    for (let i = 0; i < w.length; i++) sum += w[i];
    const out = new Float64Array(w.length);
    if (sum < 1e-9) {
      out.fill(1 / Math.max(1, w.length));
      return out;
    }
    for (let i = 0; i < w.length; i++) out[i] = w[i] / sum;
    return out;
  }

  /** Enciende el glow de la fuente `s` (la nota que acaba de sonar). */
  trigger(s: number): void {
    if (s >= 0 && s < this.nSources) this.activation[s] = 1.0;
  }

  setGlowEnabled(on: boolean): void {
    this.glowEnabled = on;
    if (!on) this.activation.fill(0);
    this.renderColors();
  }

  /** Presencia objetivo por fuente (modo generativo): notas nacen/mueren. */
  setPresenceTarget(p: Float64Array): void {
    if (p.length !== this.nSources) return;
    this.presenceTarget.set(p);
  }

  /** Restaura la presencia plena (todas las notas visibles). */
  resetPresence(): void {
    this.presenceTarget.fill(1);
  }

  /** Actualizacion por frame: interpola presencia + decae glow. */
  updateFrame(dt: number): void {
    if (this.total === 0) return;
    let changed = false;
    // Fade suave de presencia hacia el objetivo (aparecer/desaparecer).
    const rate = Math.min(1, dt * 3.5);
    for (let s = 0; s < this.nSources; s++) {
      const d = this.presenceTarget[s] - this.presenceCur[s];
      if (Math.abs(d) > 1e-4) {
        this.presenceCur[s] += d * rate;
        changed = true;
      }
      if (this.activation[s] > 0) {
        this.activation[s] = Math.max(0, this.activation[s] - dt * 2.2);
        changed = true;
      }
    }
    if (changed) this.renderColors();
  }

  private applyRotation(): void {
    if (this.total === 0) return;
    const pos = this.geometry.getAttribute("position") as THREE.BufferAttribute;
    const parr = pos.array as Float32Array;

    const qL: Quat = quatFromAxisAngle(0, 1, 1, this.theta);
    const qR: Quat = quatFromAxisAngle(1, 0, 1, this.theta);

    this.weights.fill(0);
    const counts = new Float64Array(this.nSources);

    for (let i = 0; i < this.total; i++) {
      const v: Quat = [
        this.base[i * 4 + 0], this.base[i * 4 + 1],
        this.base[i * 4 + 2], this.base[i * 4 + 3],
      ];
      const r = rotate4(v, qL, qR);
      parr[i * 3 + 0] = r[0] * this.scale;
      parr[i * 3 + 1] = r[2] * this.scale + 0.4; // sigma' -> altura
      parr[i * 3 + 2] = r[1] * this.scale;       // omega' -> profundidad
      this.ampBright[i] = 0.35 + 0.65 * ((r[3] + 1) * 0.5);

      const s = this.srcIndex[i];
      this.weights[s] += Math.max(0, r[3]);       // peso de colapso (Born)
      counts[s] += 1;
    }
    for (let s = 0; s < this.nSources; s++) {
      if (counts[s] > 0) this.weights[s] /= counts[s];
    }
    pos.needsUpdate = true;
    this.renderColors();
  }

  /** Escribe los colores: color de nota * brillo de amplitud (+ glow si activo). */
  private renderColors(): void {
    if (this.total === 0) return;
    const col = this.geometry.getAttribute("color") as THREE.BufferAttribute;
    const carr = col.array as Float32Array;
    for (let i = 0; i < this.total; i++) {
      const s = this.srcIndex[i];
      const pres = this.presenceCur[s];               // 0 => nota desaparecida
      const glow = this.glowEnabled ? this.activation[s] : 0;
      // El glow lleva el punto hacia blanco brillante (aditivo -> destello).
      const b = this.ampBright[i] * (1 + 2.5 * glow) * pres;
      const wob = 1.6 * glow * pres; // mezcla hacia blanco
      carr[i * 3 + 0] = this.srcColor[i * 3 + 0] * b + wob;
      carr[i * 3 + 1] = this.srcColor[i * 3 + 1] * b + wob;
      carr[i * 3 + 2] = this.srcColor[i * 3 + 2] * b + wob;
    }
    col.needsUpdate = true;
  }
}
