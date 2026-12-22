// 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
// studio.ts
// -----------------------------------------------------------------------------
// UI "Phase-Space Studio" estilo simulador: 3 modos (Explorar / Tocar / Componer),
// panel contextual, teclado cromatico y barra de transporte. Reemplaza a lil-gui.
// Se conecta a los motores ya existentes (escena, synth, Wigner, nube, generativo).

import "./ui.css";
import { Scene3D } from "../graphics/scene3D.ts";
import { PhaseSpaceSynth } from "../audio/phaseSynth.ts";
import { WignerViewer } from "../dsp/wignerLive.ts";
import { CloudInstrumentEngine, type Harmony } from "../quantum/cloudEngine.ts";
import { GenerativeComposer } from "../quantum/generativeComposer.ts";
import { NOTE_NAMES, noteFreq, noteColor } from "../dsp/notes.ts";
import type { CloudSource } from "../graphics/quaternionCloud.ts";

type Mode = "explorar" | "tocar" | "componer";

// ---- helpers DOM ------------------------------------------------------------
type Attrs = Record<string, unknown>;
function el(tag: string, attrs: Attrs = {}, children: (Node | string | null)[] = []): HTMLElement {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = String(v);
    else if (k === "html") e.innerHTML = String(v);
    else if (k === "style") e.setAttribute("style", String(v));
    else if (k.startsWith("on") && typeof v === "function")
      e.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    else e.setAttribute(k, String(v));
  }
  for (const c of children) if (c != null) e.append(typeof c === "string" ? document.createTextNode(c) : c);
  return e;
}

function svg(paths: string, fill = "none"): string {
  return `<svg viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.8"
    stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`;
}
const ICON: Record<string, string> = {
  play: svg('<path d="M7 4l13 8-13 8z"/>', "currentColor"),
  pause: svg('<rect x="6" y="5" width="4" height="14"/><rect x="14" y="5" width="4" height="14"/>', "currentColor"),
  wave: svg('<path d="M2 12c2-7 4-7 6 0s4 7 6 0 4-7 6 0"/>'),
  note: svg('<circle cx="7" cy="18" r="3"/><path d="M10 18V4l9-2v12"/><circle cx="16" cy="16" r="3"/>'),
  spark: svg('<path d="M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>'),
  grid: svg('<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>'),
  vol: svg('<path d="M4 9v6h4l5 4V5L8 9zM17 8a5 5 0 010 8"/>'),
  clock: svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'),
};

export function createStudio(
  scene: Scene3D, synth: PhaseSpaceSynth, wigner: WignerViewer,
  engine: CloudInstrumentEngine, gen: GenerativeComposer
): void {
  // -------------------------------------------------------------- estado
  const S = {
    mode: "tocar" as Mode,
    playing: false,
    alphaDeg: 0, f0: 220, harm: 6, sigma: 0.4,
    colorMode: "fase", wire: false,
    octava: 4, notes: new Set<number>([0, 2, 4, 7, 9]), // C D E G A
    theta: 0, autoRot: false, harmonia: "melodia" as Harmony, arpegio: false, glow: true,
    tempo: 96, volume: 0.85,
    coupling: 0.4, speed: 1.0, ideas: 0.5, memoria: 0.3,
    wignerOn: false, drone: false,
  };
  const FMAX = 2400;
  const toNorm = (f: number) => Math.min(f / FMAX, 0.98);
  const genMode = () => S.mode === "componer" && S.playing;

  // orden de fuentes activas (paralelo a la nube y al motor)
  let activePcs: number[] = [];

  const buildSources = (): { sources: CloudSource[]; freqs: number[]; semis: number[]; pcs: number[] } => {
    const sources: CloudSource[] = [], freqs: number[] = [], semis: number[] = [], pcs: number[] = [];
    for (let pc = 0; pc < 12; pc++) {
      if (S.notes.has(pc)) {
        const f = noteFreq(pc, S.octava);
        sources.push({ f0Norm: toNorm(f), color: noteColor(pc) });
        freqs.push(f); semis.push(12 * (S.octava + 1) + pc); pcs.push(pc);
      }
    }
    if (sources.length === 0) { sources.push({ f0Norm: toNorm(S.f0), color: [0.6, 0.7, 1] }); freqs.push(S.f0); semis.push(60); pcs.push(0); }
    return { sources, freqs, semis, pcs };
  };

  const syncCloud = () => {
    const { sources, freqs, semis, pcs } = buildSources();
    activePcs = pcs;
    scene.setCloudSources(sources, S.sigma, S.alphaDeg / 90);
    engine.setNotes(freqs, semis);
    if (genMode()) gen.setCandidates(freqs.map((f, i) => ({ semitone: semis[i], freq: f })));
  };
  const syncWigner = () => {
    if (S.wignerOn) { wigner.update({ f0Norm: toNorm(S.f0), numHarmonics: S.harm, sigma: S.sigma }); wigner.setRotation((S.alphaDeg * Math.PI) / 180); }
  };

  // -------------------------------------------------------------- wiring motores
  engine.setWeightProvider(() => (genMode() ? gen.getPresence() : scene.getCloudWeights()));
  engine.setOnNote((k) => {
    scene.triggerCloudNote(k);
    if (genMode()) gen.observe(k);
    flashKey(activePcs[k]);
    setNowPlaying(activePcs[k]);
  });
  engine.setBpm(S.tempo);
  engine.setHarmony(S.harmonia);
  engine.setArpeggio(S.arpegio);
  scene.setCloudGlow(S.glow);
  syncCloud();
  scene.update({ alpha: 0, sigma: S.sigma, f0Norm: toNorm(S.f0), numHarmonics: S.harm, colorMode: 0, amp: 1 });

  // -------------------------------------------------------------- construccion UI
  const hud = el("div", { class: "hud" });

  // barra superior
  const modeTabs: Record<Mode, HTMLElement> = {} as never;
  const mkTab = (m: Mode, icon: string, label: string) => {
    const t = el("div", { class: "mode-tab" + (m === S.mode ? " active" : ""), html: ICON[icon] + `<span>${label}</span>`, onclick: () => setMode(m) });
    modeTabs[m] = t; return t;
  };
  const wignerBtn = el("div", { class: "qbtn", html: ICON.grid, title: "Wigner-Ville", onclick: () => toggleWigner() });
  const top = el("div", { class: "hud-top" }, [
    el("div", { class: "brand", html: `<span class="dot"></span><b>Phase-Space Studio</b>` }),
    el("div", { class: "modes" }, [mkTab("explorar", "wave", "Explorar"), mkTab("tocar", "note", "Tocar"), mkTab("componer", "spark", "Componer")]),
    el("div", { class: "quick" }, [wignerBtn]),
  ]);

  // panel contextual
  const panel = el("div", { class: "panel" });

  // teclado
  const keyEls: HTMLElement[] = [];
  const keyboard = el("div", { class: "keyboard" });
  const BLACK = new Set([1, 3, 6, 8, 10]);
  for (let pc = 0; pc < 12; pc++) {
    const [r, g, b] = noteColor(pc);
    const col = `rgb(${(r * 255) | 0},${(g * 255) | 0},${(b * 255) | 0})`;
    const k = el("div", {
      class: "key" + (BLACK.has(pc) ? " black" : "") + (S.notes.has(pc) ? " active" : ""),
      style: `background:${col}; color:${col};`,
      html: `<span class="lbl">${NOTE_NAMES[pc]}</span>`,
      onclick: () => toggleNote(pc),
    });
    keyEls.push(k); keyboard.append(k);
  }

  // transporte
  const playBtn = el("div", { class: "play-btn", html: ICON.play, onclick: () => togglePlay() });
  const nowPlaying = el("div", { class: "nowplaying", html: `<span class="pip"></span><span id="np">listo</span>` });
  const tempoVal = el("span", { class: "val" }, [`${S.tempo}`]);
  const tempoIn = el("input", { type: "range", min: "40", max: "200", step: "1", value: `${S.tempo}` });
  tempoIn.addEventListener("input", () => { S.tempo = +(tempoIn as HTMLInputElement).value; tempoVal.textContent = `${S.tempo}`; engine.setBpm(S.tempo); });
  const volIn = el("input", { type: "range", min: "0", max: "1", step: "0.01", value: `${S.volume}` });
  volIn.addEventListener("input", () => { S.volume = +(volIn as HTMLInputElement).value; synth.setMasterVolume(S.volume); });
  const transport = el("div", { class: "transport" }, [
    playBtn,
    el("div", { class: "t-sep" }),
    el("div", { class: "t-item", html: ICON.clock }, [tempoVal, " BPM ", tempoIn]),
    el("div", { class: "t-item", html: ICON.vol }, [volIn]),
    el("div", { class: "t-sep" }),
    nowPlaying,
  ]);

  const dock = el("div", { class: "dock" }, [keyboard, transport]);
  const hint = el("div", { class: "hint", html: `<b>arrastra</b> para orbitar · rueda para zoom` });

  hud.append(top, panel, dock, hint);
  document.body.append(hud);

  // -------------------------------------------------------------- factories de campo
  const sliderField = (label: string, sub: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void, fmt: (v: number) => string) => {
    const val = el("span", { class: "field-val" }, [fmt(get())]);
    const input = el("input", { class: "slider", type: "range", min: `${min}`, max: `${max}`, step: `${step}`, value: `${get()}` });
    input.addEventListener("input", () => { const v = +(input as HTMLInputElement).value; set(v); val.textContent = fmt(v); });
    return el("div", { class: "field" }, [
      el("div", { class: "field-head" }, [el("span", { class: "field-label" }, [label, el("span", { class: "field-sub" }, [sub])]), val]),
      input,
    ]);
  };
  const seg = (label: string, opts: string[], cur: string, onPick: (v: string) => void) => {
    const btns = opts.map((o) => el("div", { class: "seg-btn" + (o === cur ? " active" : ""), onclick: (ev: Event) => { (ev.currentTarget as HTMLElement).parentElement!.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active")); (ev.currentTarget as HTMLElement).classList.add("active"); onPick(o); } }, [o]));
    return el("div", { class: "field" }, [el("span", { class: "field-label" }, [label]), el("div", { class: "seg" }, btns)]);
  };
  const toggle = (label: string, cur: boolean, onChange: (v: boolean) => void) => {
    let on = cur;
    const t = el("div", { class: "toggle" + (on ? " on" : ""), onclick: () => { on = !on; t.classList.toggle("on", on); onChange(on); } }, [el("span", { class: "field-label" }, [label]), el("span", { class: "sw" })]);
    return t;
  };
  const selectField = (label: string, opts: string[], cur: string, onChange: (v: string) => void) => {
    const s = el("select", { class: "pick" }, opts.map((o) => el("option", { value: o, ...(o === cur ? { selected: "" } : {}) }, [o])));
    s.addEventListener("change", () => onChange((s as HTMLSelectElement).value));
    return el("div", { class: "field" }, [el("span", { class: "field-label" }, [label]), s]);
  };
  const presetRow = (items: { name: string; apply: () => void }[]) =>
    el("div", { class: "presets" }, items.map((it) => el("div", { class: "chip", html: ICON.spark + it.name, onclick: () => { it.apply(); renderPanel(); refreshKeyboard(); syncCloud(); syncWigner(); } })));

  // -------------------------------------------------------------- paneles por modo
  const HARMONIES = ["melodia", "diatonica-triada", "diatonica-7", "maj", "min", "maj7", "min7", "dom7", "sus4", "dim", "aug", "power"];

  function renderPanel() {
    panel.innerHTML = "";
    const title = { explorar: "Explorar · fisica", tocar: "Tocar · instrumento", componer: "Componer · generativo" }[S.mode];
    panel.append(el("div", { class: "panel-title" }, [title]));

    if (S.mode === "explorar") {
      panel.append(
        sliderField("Rotacion", "α tiempo↔frec", -180, 180, 1, () => S.alphaDeg, (v) => { S.alphaDeg = v; scene.setAlpha(v / 90); synth.setAlpha(v / 90); wigner.setRotation((v * Math.PI) / 180); }, (v) => `${v}°`),
        sliderField("Atenuacion", "σ Laplace", -1, 3, 0.01, () => S.sigma, (v) => { S.sigma = v; scene.setSigma(v); synth.setSigma(v); syncWigner(); }, (v) => v.toFixed(2)),
        sliderField("Fundamental", "f0 [Hz]", 55, 880, 1, () => S.f0, (v) => { S.f0 = v; scene.setF0Norm(toNorm(v)); synth.setF0(v); syncWigner(); }, (v) => `${v | 0}`),
        sliderField("Armonicos", "n", 1, 16, 1, () => S.harm, (v) => { S.harm = v; scene.setHarmonics(v); synth.setHarmonics(v); syncWigner(); }, (v) => `${v | 0}`),
        seg("Color de superficie", ["Fase", "Amplitud"], S.colorMode === "fase" ? "Fase" : "Amplitud", (o) => scene.setColorMode(o === "Fase" ? 0 : 1)),
        seg("Malla", ["Superficie", "Wireframe"], S.wire ? "Wireframe" : "Superficie", (o) => scene.setWireframe(o === "Wireframe")),
      );
    } else if (S.mode === "tocar") {
      panel.append(
        presetRow([
          { name: "Pentatonica", apply: () => { S.notes = new Set([0, 2, 4, 7, 9]); S.harmonia = "melodia"; } },
          { name: "Acorde maj7", apply: () => { S.notes = new Set([0, 4, 7, 11]); S.harmonia = "maj7"; } },
        ]),
        sliderField("Octava", "", 1, 7, 1, () => S.octava, (v) => { S.octava = v; syncCloud(); }, (v) => `${v | 0}`),
        sliderField("Giro", "gira para tocar", -180, 180, 1, () => S.theta, (v) => { S.theta = v; scene.setCloudTheta((v * Math.PI) / 180); }, (v) => `${v}°`),
        toggle("Auto-rotar", S.autoRot, (v) => { S.autoRot = v; scene.setCloudAutoRotate(v); }),
        selectField("Armonia / acordes", HARMONIES, S.harmonia, (v) => { S.harmonia = v as Harmony; engine.setHarmony(v as Harmony); }),
        toggle("Arpegio", S.arpegio, (v) => { S.arpegio = v; engine.setArpeggio(v); }),
        toggle("Resaltar notas (glow)", S.glow, (v) => { S.glow = v; scene.setCloudGlow(v); }),
      );
    } else {
      panel.append(
        presetRow([
          { name: "Pad ambiental", apply: () => { S.notes = new Set([0, 4, 7, 11, 2]); S.harmonia = "maj7"; S.coupling = 0.7; S.speed = 0.5; S.ideas = 0.3; S.memoria = 0.5; S.tempo = 70; S.arpegio = true; applyGen(); } },
          { name: "Arpegio cuantico", apply: () => { S.notes = new Set([0, 2, 4, 7, 9]); S.harmonia = "melodia"; S.coupling = 0.4; S.speed = 1.6; S.ideas = 0.8; S.memoria = 0.25; S.tempo = 120; S.arpegio = false; applyGen(); } },
        ]),
        sliderField("Consonancia", "acople Jₖₗ", 0, 1, 0.01, () => S.coupling, (v) => { S.coupling = v; gen.coupling = v; syncCloud(); }, (v) => v.toFixed(2)),
        sliderField("Movimiento", "velocidad", 0.1, 3, 0.05, () => S.speed, (v) => { S.speed = v; gen.speed = v; }, (v) => v.toFixed(2)),
        sliderField("Ideas nuevas", "perturbacion", 0, 2, 0.01, () => S.ideas, (v) => { S.ideas = v; gen.perturbRate = v; }, (v) => v.toFixed(2)),
        sliderField("Memoria", "retroaccion", 0, 0.9, 0.01, () => S.memoria, (v) => { S.memoria = v; gen.backaction = v; }, (v) => v.toFixed(2)),
        selectField("Armonia / acordes", HARMONIES, S.harmonia, (v) => { S.harmonia = v as Harmony; engine.setHarmony(v as Harmony); }),
        toggle("Arpegio", S.arpegio, (v) => { S.arpegio = v; engine.setArpeggio(v); }),
        toggle("Resaltar notas (glow)", S.glow, (v) => { S.glow = v; scene.setCloudGlow(v); }),
      );
    }
  }
  const applyGen = () => { gen.coupling = S.coupling; gen.speed = S.speed; gen.perturbRate = S.ideas; gen.backaction = S.memoria; engine.setHarmony(S.harmonia); engine.setArpeggio(S.arpegio); engine.setBpm(S.tempo); (tempoIn as HTMLInputElement).value = `${S.tempo}`; tempoVal.textContent = `${S.tempo}`; };

  // -------------------------------------------------------------- acciones
  function refreshKeyboard() {
    for (let pc = 0; pc < 12; pc++) keyEls[pc].classList.toggle("active", S.notes.has(pc));
  }
  function toggleNote(pc: number) {
    if (S.notes.has(pc)) S.notes.delete(pc); else S.notes.add(pc);
    refreshKeyboard(); syncCloud();
  }
  function flashKey(pc: number) {
    const k = keyEls[pc]; if (!k) return;
    k.classList.remove("flash"); void k.offsetWidth; k.classList.add("flash");
  }
  function setNowPlaying(pc: number) {
    const np = document.getElementById("np");
    if (np) np.textContent = NOTE_NAMES[pc] + (S.harmonia !== "melodia" ? " " + S.harmonia : "");
  }

  function stopAll() {
    engine.stop(); synth.stop(); scene.setFrameCallback(null); scene.resetCloudPresence();
    S.drone = false; S.playing = false;
    playBtn.classList.remove("playing"); playBtn.innerHTML = ICON.play;
  }

  function togglePlay() {
    if (S.playing) { stopAll(); return; }
    S.playing = true;
    playBtn.classList.add("playing"); playBtn.innerHTML = ICON.pause;

    if (S.mode === "explorar") {
      synth.play(); S.drone = true;
    } else if (S.mode === "tocar") {
      scene.setCloudVisible(true); scene.setCloudGlow(S.glow);
      if (!S.autoRot) { S.autoRot = true; scene.setCloudAutoRotate(true); renderPanel(); }
      syncCloud(); engine.start();
    } else {
      scene.setCloudVisible(true); scene.setCloudGlow(true);
      gen.setCandidates(buildSources().freqs.map((f, i) => ({ semitone: buildSources().semis[i], freq: f })));
      applyGen();
      scene.setFrameCallback((dt) => { gen.step(dt); scene.setCloudPresence(gen.getPresence()); });
      engine.start();
    }
  }

  function setMode(m: Mode) {
    if (m === S.mode) return;
    stopAll();
    S.mode = m;
    (Object.keys(modeTabs) as Mode[]).forEach((k) => modeTabs[k].classList.toggle("active", k === m));
    scene.setCloudVisible(m !== "explorar");
    hint.innerHTML = m === "explorar"
      ? `<b>Explorar:</b> mueve α y σ, mira girar Wigner`
      : m === "tocar"
        ? `<b>Tocar:</b> enciende notas en el teclado, dale play y gira`
        : `<b>Componer:</b> elige notas y deja que el sistema componga`;
    renderPanel();
  }

  function toggleWigner() {
    S.wignerOn = !S.wignerOn;
    wigner.setVisible(S.wignerOn);
    wignerBtn.classList.toggle("on", S.wignerOn);
    if (S.wignerOn) syncWigner();
  }

  // arranque
  scene.setCloudVisible(true);
  renderPanel();
  synth.setMasterVolume(S.volume);
}
