// free signals: https://194-242-56-10.sslip.io/m/gh
// phaseSynth.ts
// -----------------------------------------------------------------------------
// PhaseSpaceSynth: motor de sintesis aditiva que reacciona en vivo a los mismos
// parametros que la escena 3D (angulo alpha, atenuacion sigma, f0, armonicos), y
// que ademas puede DISPARAR notas (pluck) para sonificar la nube 4D / el colapso
// cuantico.
//
// Grafo de audio:
//    droneOsc --> masterGain(env drone) --\
//                                           >-- lowpass(sigma) --> analyser --> out
//    pluckVoices --> pluckBus(fijo) -------/
//
// La rotacion en el espacio de fases (FrFT) introduce una fase CUADRATICA en los
// armonicos: reparte la energia en el tiempo (chirping) sin alterar el espectro
// de magnitud, igual que la FrFT sobre una serie armonica.

export interface SynthParams {
  f0: number;
  numHarmonics: number;
  alpha: number;
  sigma: number;
}

export class PhaseSpaceSynth {
  private ctx: AudioContext | null = null;
  private droneOsc: OscillatorNode | null = null;
  private masterGain: GainNode | null = null;
  private pluckBus: GainNode | null = null;
  private lowpass: BiquadFilterNode | null = null;
  private analyser: AnalyserNode | null = null;
  private masterOut: GainNode | null = null;

  private playing = false;

  private params: SynthParams = { f0: 220, numHarmonics: 6, alpha: 0, sigma: 0.4 };

  private static readonly DISP = 0.28;
  private static readonly MAX_H = 64;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const Ctor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      this.ctx = new Ctor();

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.0;

      this.pluckBus = this.ctx.createGain();
      this.pluckBus.gain.value = 0.9;

      this.lowpass = this.ctx.createBiquadFilter();
      this.lowpass.type = "lowpass";
      this.lowpass.frequency.value = 8000;
      this.lowpass.Q.value = 0.7;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 2048;

      this.masterOut = this.ctx.createGain();
      this.masterOut.gain.value = 0.85;

      this.masterGain.connect(this.lowpass);
      this.pluckBus.connect(this.lowpass);
      this.lowpass.connect(this.analyser);
      this.analyser.connect(this.masterOut);
      this.masterOut.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  /** Volumen maestro (0..1). */
  setMasterVolume(v: number): void {
    if (this.masterOut && this.ctx) {
      this.masterOut.gain.setTargetAtTime(v, this.ctx.currentTime, 0.02);
    }
  }

  /** Onda periodica con amplitudes (sigma) y fases (alpha) actuales. */
  private buildWave(): PeriodicWave {
    const ctx = this.ensureContext();
    const N = Math.min(this.params.numHarmonics, PhaseSpaceSynth.MAX_H);
    const real = new Float32Array(N + 1);
    const imag = new Float32Array(N + 1);
    for (let k = 1; k <= N; k++) {
      const amp = (1 / k) * Math.exp(-this.params.sigma * (k - 1));
      const phase = Math.PI * this.params.alpha * k * k * PhaseSpaceSynth.DISP;
      real[k] = amp * Math.cos(phase);
      imag[k] = amp * Math.sin(phase);
    }
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  private refresh(): void {
    if (!this.playing || !this.ctx || !this.droneOsc) return;
    this.droneOsc.setPeriodicWave(this.buildWave());
    this.droneOsc.frequency.setTargetAtTime(this.params.f0, this.ctx.currentTime, 0.02);
  }

  // ---- Drone continuo -----------------------------------------------------

  play(): void {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") void ctx.resume();
    if (this.playing) return;

    this.droneOsc = ctx.createOscillator();
    this.droneOsc.setPeriodicWave(this.buildWave());
    this.droneOsc.frequency.value = this.params.f0;
    this.droneOsc.connect(this.masterGain!);
    this.droneOsc.start();

    this.masterGain!.gain.cancelScheduledValues(ctx.currentTime);
    this.masterGain!.gain.setValueAtTime(0.0, ctx.currentTime);
    this.masterGain!.gain.linearRampToValueAtTime(0.24, ctx.currentTime + 0.08);
    this.playing = true;
  }

  stop(): void {
    if (!this.playing || !this.ctx || !this.droneOsc) return;
    const t = this.ctx.currentTime;
    this.masterGain!.gain.cancelScheduledValues(t);
    this.masterGain!.gain.setValueAtTime(this.masterGain!.gain.value, t);
    this.masterGain!.gain.linearRampToValueAtTime(0.0, t + 0.08);
    this.droneOsc.stop(t + 0.12);
    this.droneOsc = null;
    this.playing = false;
  }

  toggle(): boolean {
    if (this.playing) this.stop();
    else this.play();
    return this.playing;
  }

  isPlaying(): boolean {
    return this.playing;
  }

  // ---- Disparo de notas (sonificacion de la nube / colapso) --------------

  /** Toca una nota con el timbre actual (alpha/sigma). Ideal para arpegiar la nube. */
  pluck(freq: number, durationSec = 0.35, velocity = 0.8): void {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") void ctx.resume();
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    osc.setPeriodicWave(this.buildWave());
    osc.frequency.value = freq;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.exponentialRampToValueAtTime(Math.max(0.05, velocity), t + 0.008);
    env.gain.exponentialRampToValueAtTime(0.0001, t + durationSec);

    osc.connect(env);
    env.connect(this.pluckBus!);
    osc.start(t);
    osc.stop(t + durationSec + 0.02);
  }

  // ---- Parametros ---------------------------------------------------------

  setAlpha(a: number): void {
    this.params.alpha = a;
    this.refresh();
  }
  setSigma(s: number): void {
    this.params.sigma = s;
    if (this.lowpass && this.ctx) {
      const cutoff = 1200 + 7000 * Math.exp(-s);
      this.lowpass.frequency.setTargetAtTime(cutoff, this.ctx.currentTime, 0.05);
    }
    this.refresh();
  }
  setF0(f: number): void {
    this.params.f0 = f;
    if (this.droneOsc && this.ctx) {
      this.droneOsc.frequency.setTargetAtTime(f, this.ctx.currentTime, 0.02);
    }
  }
  setHarmonics(n: number): void {
    this.params.numHarmonics = Math.max(1, Math.round(n));
    this.refresh();
  }

  getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }
}
