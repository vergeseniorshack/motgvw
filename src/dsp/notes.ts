// notes.ts
// -----------------------------------------------------------------------------
// Las 12 notas cromaticas elementales, sus frecuencias (temperamento igual, A4=440)
// y un color por clase de nota (rueda cromatica) para la nube 4D.

export const NOTE_NAMES = [
  "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
] as const;

export type NoteName = (typeof NOTE_NAMES)[number];

const A4 = 440;

/** Frecuencia (Hz) de una clase de nota (0=C..11=B) en una octava dada. */
export function noteFreq(pitchClass: number, octave = 4): number {
  // MIDI: C4 = 60. midi = 12*(octave+1) + pitchClass.
  const midi = 12 * (octave + 1) + pitchClass;
  return A4 * Math.pow(2, (midi - 69) / 12);
}

/** Color RGB [0..1] por clase de nota (rueda cromatica -> matiz). */
export function noteColor(pitchClass: number): [number, number, number] {
  const h = pitchClass / 12; // matiz
  const s = 0.75;
  const v = 1.0;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  const r = [v, q, p, p, t, v][i % 6];
  const g = [t, v, v, q, p, p][i % 6];
  const b = [p, p, t, v, v, q][i % 6];
  return [r, g, b];
}

export interface ActiveNote {
  pitchClass: number; // 0..11
  octave: number;
  freq: number;
  name: string;
}

export function makeActiveNote(pitchClass: number, octave: number): ActiveNote {
  return {
    pitchClass,
    octave,
    freq: noteFreq(pitchClass, octave),
    name: `${NOTE_NAMES[pitchClass]}${octave}`,
  };
}
