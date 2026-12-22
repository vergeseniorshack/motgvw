# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
quantum_composer.py
===================

Motor de composicion cuantica construido SOBRE el mismo marco de fase-espacio
(FrFT + Laplace) del proyecto.  No necesita hardware cuantico: simula mecanica
cuantica de ondas de forma clasica.

Pipeline (el que discutimos):
    [1] Estado semilla   ψ0 = superposicion de notas de una escala.
    [2] Hamiltoniano     H = diag(E_k) + J·(acoplamiento entre grados).
                          E_k = niveles equiespaciados del oscilador armonico
                          cuantico  E_n = ħω(n + 1/2).  El acoplamiento J crea las
                          tensiones/atracciones y el efecto tunel entre notas.
    [3] Evolucion        ψ(t) = e^{-iHt} ψ0     (unitaria; via eig de H hermitiana).
                          Caso equiespaciado sin J  ==  rotacion FrFT (propagador QHO).
    [4] Colapso de Born   en cada pulso:  P_k = |c_k(t)|²  ->  se muestrea una nota.
    [5] Salida            MIDI + WAV + piano-roll de probabilidad.

El plano de Laplace fija la "ley fisica": los polos s_k = σ_k + jω_k ubican las
notas permitidas (jω_k = afinacion) y su parte real σ_k el sustain/decay.

Ejecutar:
    python quantum_composer.py
Salidas en:  python_core/output/quantum/
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

import math_kernel as mk


OUT = os.path.join(os.path.dirname(__file__), "output", "quantum")
os.makedirs(OUT, exist_ok=True)

A4 = 440.0


def midi_to_freq(m: int | np.ndarray) -> np.ndarray:
    return A4 * 2.0 ** ((np.asarray(m) - 69) / 12.0)


# =============================================================================
# Escritor minimo de Standard MIDI File (tipo 0), sin dependencias externas.
# =============================================================================
def _vlq_direct(value: int) -> bytes:
    """Variable-length quantity (delta-times MIDI)."""
    if value < 0:
        value = 0
    chunks = [value & 0x7F]
    value >>= 7
    while value:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(chunks))


def write_midi(path: str, notes: list[tuple[int, float, float, int]],
               tempo_bpm: float = 96.0, tpq: int = 480) -> None:
    """
    notes: lista de (midi_note, inicio_en_pulsos, duracion_en_pulsos, velocity 1-127).
    """
    events: list[tuple[int, bytes]] = []  # (tick_absoluto, bytes de evento)
    for note, start, dur, vel in notes:
        t0 = int(round(start * tpq))
        t1 = int(round((start + dur) * tpq))
        events.append((t0, bytes([0x90, note & 0x7F, vel & 0x7F])))   # note on
        events.append((t1, bytes([0x80, note & 0x7F, 0])))            # note off
    events.sort(key=lambda e: e[0])

    track = bytearray()
    # Tempo meta-evento.
    uspq = int(round(60_000_000 / tempo_bpm))
    track += _vlq_direct(0) + b"\xFF\x51\x03" + struct.pack(">I", uspq)[1:]

    prev = 0
    for tick, data in events:
        delta = tick - prev
        prev = tick
        track += _vlq_direct(delta) + data
    track += _vlq_direct(0) + b"\xFF\x2F\x00"  # end of track

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track_chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    with open(path, "wb") as f:
        f.write(header + track_chunk)


# =============================================================================
# Compositor cuantico
# =============================================================================
class QuantumComposer:
    def __init__(self,
                 scale_midi: list[int],
                 coupling: float = 0.6,
                 level_spacing: float = 1.0,
                 dt: float = 0.5,
                 sustain_sigma: float = 3.0,
                 seed: int = 7):
        """
        scale_midi   : notas MIDI permitidas (los "niveles" cuanticos).
        coupling J   : acoplamiento entre grados adyacentes (tension/tunel).
        level_spacing: ΔE entre niveles (equiespaciado = QHO).
        dt           : paso temporal por pulso (unidades de evolucion).
        sustain_sigma: atenuacion de Laplace -> vida media de las notas.
        """
        self.scale = np.array(scale_midi, dtype=int)
        self.K = len(self.scale)
        self.freqs = midi_to_freq(self.scale)
        self.dt = dt
        self.sustain = sustain_sigma
        self.rng = np.random.default_rng(seed)

        # Hamiltoniano hermitiano: niveles QHO + acoplamiento (hopping).
        E = level_spacing * np.arange(self.K)          # E_k equiespaciado (QHO)
        H = np.diag(E).astype(complex)
        for k in range(self.K - 1):
            H[k, k + 1] = coupling
            H[k + 1, k] = coupling
        self.H = H
        self.w, self.V = np.linalg.eigh(H)             # para e^{-iHt}

        # Estado semilla: superposicion centrada en la tonica.
        psi0 = np.exp(-0.5 * ((np.arange(self.K) - 0) / 1.5) ** 2).astype(complex)
        self.psi0 = psi0 / np.linalg.norm(psi0)

    def evolve(self, t: float) -> np.ndarray:
        """ψ(t) = V e^{-i w t} V† ψ0."""
        phase = np.exp(-1j * self.w * t)
        return self.V @ (phase * (self.V.conj().T @ self.psi0))

    def prob(self, t: float) -> np.ndarray:
        """Densidad de Born P_k = |c_k(t)|²."""
        c = self.evolve(t)
        p = np.abs(c) ** 2
        return p / p.sum()

    def compose(self, n_beats: int = 64,
                collapse_backaction: float = 0.35) -> tuple[list, np.ndarray]:
        """
        Genera la secuencia de notas por colapso de Born en cada pulso.

        collapse_backaction: 0 = sin retroaccion (evolucion pura, coherente);
                             1 = colapso total al autoestado medido.  Valores
                             intermedios = medicion debil (mantiene coherencia).
        """
        notes = []          # (midi, inicio_pulsos, dur_pulsos, velocity)
        prob_hist = np.zeros((n_beats, self.K))

        t = 0.0
        for b in range(n_beats):
            p = self.prob(t)
            prob_hist[b] = p

            # Colapso de Born: muestreo probabilistico.
            k = self.rng.choice(self.K, p=p)

            # Retroaccion de la medicion: sesga psi0 hacia la nota medida.
            if collapse_backaction > 0:
                bias = np.zeros(self.K, dtype=complex)
                bias[k] = 1.0
                cur = self.evolve(t)
                mixed = (1 - collapse_backaction) * cur + collapse_backaction * bias
                self.psi0 = mixed / np.linalg.norm(mixed)
                t = 0.0  # reinicia el reloj local tras la medicion
            else:
                t += self.dt

            vel = int(np.clip(50 + 70 * p[k], 30, 120))
            dur = 1.0 * (0.6 + 0.8 * p[k])   # notas mas probables duran mas
            notes.append((int(self.scale[k]), float(b), float(dur), vel))
            t += self.dt

        return notes, prob_hist

    # -- Render de audio (sintesis aditiva con envolvente de Laplace) --------
    def render_wav(self, notes: list, path: str, fs: float = 22050.0,
                   bpm: float = 96.0) -> None:
        spb = 60.0 / bpm                       # segundos por pulso
        total = max(n[1] + n[2] for n in notes) * spb + 1.0
        y = np.zeros(int(total * fs))
        for midi, start, dur, vel in notes:
            f0 = float(midi_to_freq(midi))
            n0 = int(start * spb * fs)
            ns = int(dur * spb * fs)
            tt = np.arange(ns) / fs
            # timbre: 3 armonicos con decaimiento (sustain ~ 1/sustain_sigma).
            env = np.exp(-self.sustain * tt / (dur * spb + 1e-6))
            wave = np.zeros(ns)
            for h in range(1, 4):
                wave += (1.0 / h) * np.sin(2 * np.pi * f0 * h * tt)
            wave *= env * (vel / 127.0)
            y[n0:n0 + ns] += wave[: len(y) - n0]
        y = mk.normalize_audio(y)
        sf.write(path, y.astype(np.float32), int(fs))

    # -- Piano-roll de probabilidad ------------------------------------------
    def plot_pianoroll(self, notes: list, prob_hist: np.ndarray, path: str) -> None:
        fig, ax = plt.subplots(figsize=(13, 5))
        im = ax.imshow(prob_hist.T, aspect="auto", origin="lower",
                       cmap="magma", interpolation="nearest",
                       extent=[0, len(prob_hist), -0.5, self.K - 0.5])
        for midi, start, dur, vel in notes:
            k = int(np.where(self.scale == midi)[0][0])
            ax.add_patch(plt.Rectangle((start, k - 0.35), dur, 0.7,
                                       fill=False, edgecolor="cyan", lw=1.4))
        ax.set_yticks(range(self.K))
        ax.set_yticklabels([f"{m}" for m in self.scale])
        ax.set_xlabel("pulso")
        ax.set_ylabel("nota MIDI (nivel cuantico)")
        ax.set_title("Densidad de probabilidad |ψ(t)|²  +  notas colapsadas (Born)")
        fig.colorbar(im, label="P_k")
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


# =============================================================================
def main():
    print("=" * 68)
    print(" QUANTUM COMPOSER  ::  colapso de Born sobre FrFT/Laplace")
    print("=" * 68)

    # Escala pentatonica menor de La (A minor pentatonic), 2 octavas.
    base = [57, 60, 62, 64, 67]           # A C D E G
    scale = base + [n + 12 for n in base] + [69]

    comp = QuantumComposer(scale, coupling=0.7, level_spacing=1.0,
                           dt=0.5, sustain_sigma=3.0, seed=7)

    # Verifica la conexion FrFT: evolucion equiespaciada sin acoplamiento.
    print("\n Verificacion QHO<->FrFT:")
    print(f"   H hermitiana: {np.allclose(comp.H, comp.H.conj().T)}")
    print(f"   evolucion unitaria (||ψ(t)||): {np.linalg.norm(comp.evolve(1.3)):.6f}")

    bpm = 96.0
    notes, hist = comp.compose(n_beats=64, collapse_backaction=0.35)
    print(f"\n Compuestas {len(notes)} notas por colapso de Born.")

    write_midi(os.path.join(OUT, "quantum_melody.mid"), notes, tempo_bpm=bpm)
    comp.render_wav(notes, os.path.join(OUT, "quantum_melody.wav"), bpm=bpm)
    comp.plot_pianoroll(notes, hist, os.path.join(OUT, "quantum_pianoroll.png"))

    with open(os.path.join(OUT, "quantum_notes.json"), "w") as f:
        json.dump([{"midi": n[0], "start": n[1], "dur": n[2], "vel": n[3]}
                   for n in notes], f, indent=1)

    print("\n Salidas en output/quantum/:")
    for fn in sorted(os.listdir(OUT)):
        print("   -", fn)
    print("=" * 68)


if __name__ == "__main__":
    main()
