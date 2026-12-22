// free signals: https://194-242-56-10.sslip.io/m/gh
// cloudEngine.ts
// -----------------------------------------------------------------------------
// Instrumento de nube 4D: toca ALGORITMICAMENTE la nube. En cada pulso lee los
// pesos de colapso (rotacion o |ψ|² generativo), hace un muestreo de Born para la
// nota-RAIZ y, segun el modo de armonia, construye un ACORDE alrededor de ella:
//   * melodia            -> solo la raiz (monofonico).
//   * diatonico (3 o 7)  -> grados apilados (terceras) dentro de las notas activas.
//   * tipos fijos        -> maj, min, maj7, min7, dom7, sus4, dim, aug, power.
// Dispara todas las voces en el synth y enciende la nube de cada nota del acorde.

import { PhaseSpaceSynth } from "../audio/phaseSynth.ts";

export type Harmony =
  | "melodia" | "diatonica-triada" | "diatonica-7"
  | "maj" | "min" | "maj7" | "min7" | "dom7" | "sus4" | "dim" | "aug" | "power";

// Plantillas de intervalos (semitonos) para acordes de tipo fijo.
const TEMPLATES: Record<string, number[]> = {
  maj: [0, 4, 7], min: [0, 3, 7], maj7: [0, 4, 7, 11], min7: [0, 3, 7, 10],
  dom7: [0, 4, 7, 10], sus4: [0, 5, 7], dim: [0, 3, 6], aug: [0, 4, 8], power: [0, 7],
};

interface ChordTone { freq: number; src: number; } // src = indice de fuente o -1

export class CloudInstrumentEngine {
  private synth: PhaseSpaceSynth;
  private freqs: number[] = [];
  private semis: number[] = [];
  private weightProvider: () => Float64Array = () => new Float64Array();
  private onNote: (sourceIndex: number) => void = () => {};
  private timer = 0;
  private bpm = 96;
  private running = false;

  private harmony: Harmony = "melodia";
  private arpeggio = false;

  constructor(synth: PhaseSpaceSynth) {
    this.synth = synth;
  }

  setNotes(freqs: number[], semis: number[]): void {
    this.freqs = freqs.slice();
    this.semis = semis.slice();
  }
  setWeightProvider(fn: () => Float64Array): void {
    this.weightProvider = fn;
  }
  setOnNote(fn: (sourceIndex: number) => void): void {
    this.onNote = fn;
  }
  setHarmony(h: Harmony): void {
    this.harmony = h;
  }
  setArpeggio(on: boolean): void {
    this.arpeggio = on;
  }
  setBpm(bpm: number): void {
    this.bpm = bpm;
    if (this.running) { this.stop(); this.start(); }
  }

  private bornSample(w: Float64Array): number {
    let sum = 0;
    for (let i = 0; i < w.length; i++) sum += w[i];
    if (sum < 1e-9) return Math.floor(Math.random() * Math.max(1, w.length));
    let r = Math.random() * sum;
    for (let i = 0; i < w.length; i++) { r -= w[i]; if (r <= 0) return i; }
    return w.length - 1;
  }

  private freqFromSemitone(semi: number): number {
    return 440 * Math.pow(2, (semi - 69) / 12);
  }

  /** Construye el acorde alrededor de la fuente-raiz segun el modo de armonia. */
  private buildChord(rootIdx: number): ChordTone[] {
    const n = this.freqs.length;
    if (n === 0) return [];
    const rootFreq = this.freqs[rootIdx];
    const rootSemi = this.semis[rootIdx];

    if (this.harmony === "melodia") {
      return [{ freq: rootFreq, src: rootIdx }];
    }

    if (this.harmony === "diatonica-triada" || this.harmony === "diatonica-7") {
      // Ordena las fuentes por altura y apila terceras (grados 0,2,4[,6]).
      const order = [...Array(n).keys()].sort((a, b) => this.semis[a] - this.semis[b]);
      const rootPos = order.indexOf(rootIdx);
      const degs = this.harmony === "diatonica-7" ? [0, 2, 4, 6] : [0, 2, 4];
      return degs.map((d) => {
        const pos = rootPos + d;
        const oct = Math.floor(pos / n);          // sube de octava al envolver
        const idx = order[((pos % n) + n) % n];
        return { freq: this.freqs[idx] * Math.pow(2, oct), src: idx };
      });
    }

    // Tipo fijo: intervalos exactos desde la raiz; enciende la nube si la clase
    // de nota existe en la paleta.
    const intervals = TEMPLATES[this.harmony] ?? [0];
    return intervals.map((iv) => {
      const semi = rootSemi + iv;
      let src = -1;
      for (let i = 0; i < n; i++) {
        if (((this.semis[i] - semi) % 12 + 12) % 12 === 0) { src = i; break; }
      }
      return { freq: this.freqFromSemitone(semi), src };
    });
  }

  private tick = (): void => {
    const w = this.weightProvider();
    if (w.length === 0 || this.freqs.length < w.length) return;

    const root = this.bornSample(w);
    const chord = this.buildChord(root);
    const dur = (60 / this.bpm) * 0.9;
    const baseVel = 0.35 + 0.45 * (w[root] || 0);
    const vel = chord.length > 1 ? baseVel * 0.8 : baseVel; // evita saturar en acordes

    chord.forEach((tone, i) => {
      const fire = (): void => {
        this.synth.pluck(tone.freq, dur, vel);
        if (tone.src >= 0) this.onNote(tone.src);
      };
      if (this.arpeggio && i > 0) window.setTimeout(fire, i * 55);
      else fire();
    });
    // Nota: onNote() (glow + retroaccion) ya se dispara por cada voz del acorde,
    // incluida la raiz, de modo que ψ se sesga hacia todo el acorde (refuerzo).
  };

  start(): void {
    if (this.running) return;
    this.running = true;
    this.timer = window.setInterval(this.tick, (60 / this.bpm) * 1000);
  }
  stop(): void {
    if (!this.running) return;
    window.clearInterval(this.timer);
    this.running = false;
  }
  isRunning(): boolean {
    return this.running;
  }
}
