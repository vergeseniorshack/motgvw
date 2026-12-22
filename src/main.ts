// main.ts
// -----------------------------------------------------------------------------
// Punto de entrada: escena 3D, sintetizador, visor de Wigner, motor de nube 4D y
// panel de control. Arranca el bucle de render.

import { Scene3D } from "./graphics/scene3D.ts";
import { PhaseSpaceSynth } from "./audio/phaseSynth.ts";
import { WignerViewer } from "./dsp/wignerLive.ts";
import { CloudInstrumentEngine } from "./quantum/cloudEngine.ts";
import { GenerativeComposer } from "./quantum/generativeComposer.ts";
import { createStudio } from "./ui/studio.ts";

function boot(): void {
  const container = document.getElementById("app");
  const wignerCanvas = document.getElementById("wigner") as HTMLCanvasElement | null;
  if (!container || !wignerCanvas) {
    throw new Error("Faltan contenedores (#app / #wigner)");
  }

  const scene = new Scene3D(container);
  const synth = new PhaseSpaceSynth();
  const wigner = new WignerViewer(wignerCanvas);
  const engine = new CloudInstrumentEngine(synth);
  const generative = new GenerativeComposer();

  createStudio(scene, synth, wigner, engine, generative);

  scene.start();
}

boot();
