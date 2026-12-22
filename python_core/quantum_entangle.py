# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
quantum_entangle.py
===================

Camino 3: POLIFONIA ENTRELAZADA con Qiskit (computacion cuantica real / simulada).

Dos voces (mano izquierda A y mano derecha B), cada una un registro de 3 qubits
(8 grados de escala).  Se entrelazan qubit a qubit (estilo Bell) de modo que al
MEDIR la voz A, la voz B queda determinada al instante y correlacionada
armonicamente — la "accion fantasmal" convertida en contrapunto.

Verificacion de entrelazamiento (rigurosa, no decorativa):
    * El estado global |ψ> es PURO.
    * La matriz densidad reducida ρ_A = Tr_B|ψ><ψ| es MIXTA (pureza < 1).
    Estado global puro + subsistema mixto  <=>  hay entrelazamiento.

Salidas en:  python_core/output/quantum/
Ejecutar:    python quantum_entangle.py
"""

from __future__ import annotations

import os
import numpy as np
import soundfile as sf

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace
from qiskit.primitives import StatevectorSampler

from quantum_composer import write_midi, midi_to_freq
import math_kernel as mk

OUT = os.path.join(os.path.dirname(__file__), "output", "quantum")
os.makedirs(OUT, exist_ok=True)

NQ = 3                       # qubits por voz -> 8 grados
NOTES = 1 << NQ              # 8


def build_entangled_circuit(bias: float = 0.7) -> QuantumCircuit:
    """
    Circuito de 6 qubits: A = [0,1,2], B = [3,4,5].
      * A entra en superposicion (H) con un sesgo Ry (probabilidades no uniformes,
        mas musical que el uniforme plano).
      * CX(A_i, B_i) entrelaza cada qubit -> B refleja a A (correlacion perfecta).
    """
    qc = QuantumCircuit(6)
    for i in range(NQ):
        qc.h(i)
        qc.ry(bias * (i + 1) * 0.3, i)   # sesgo suave por qubit
    for i in range(NQ):
        qc.cx(i, i + NQ)                 # entrelazamiento A_i <-> B_i
    return qc


def verify_entanglement(qc: QuantumCircuit) -> dict:
    sv = Statevector(qc)
    rhoA = partial_trace(sv, [3, 4, 5])          # traza sobre B
    purity = float(np.real(np.trace(rhoA.data @ rhoA.data)))
    global_norm = float(np.real(np.vdot(sv.data, sv.data)))  # <ψ|ψ> = 1 (puro)
    return {
        "global_pure": abs(global_norm - 1.0) < 1e-9,
        "reduced_purity_A": purity,      # < 1 => entrelazado
        "entangled": purity < 0.999,
    }


def sample_chords(qc: QuantumCircuit, shots: int) -> list[tuple[int, int]]:
    """Mide y devuelve pares (indice_A, indice_B) por disparo (un acorde por pulso)."""
    meas = qc.copy()
    meas.measure_all()
    sampler = StatevectorSampler()
    res = sampler.run([(meas,)], shots=shots).result()
    counts = res[0].data.meas.get_counts()

    # Reconstruir la secuencia de disparos a partir de los conteos.
    pairs: list[tuple[int, int]] = []
    for bitstr, c in counts.items():
        bits = bitstr[::-1]              # a little-endian: qubit i en bits[i]
        a = sum(int(bits[i]) << i for i in range(NQ))
        b = sum(int(bits[i + NQ]) << i for i in range(NQ))
        pairs.extend([(a, b)] * c)
    return pairs


def render_two_voices(pairs, scale, path_mid, path_wav,
                      interval_B=2, bpm=88.0, fs=22050.0):
    """
    Mapea cada par (a,b) a dos notas: voz A = scale[a], voz B = scale[(b+interval)].
    El intervalo es una voz clasica sobre la correlacion cuantica a==b.
    """
    K = len(scale)
    notes = []
    for beat, (a, b) in enumerate(pairs):
        na = scale[a % K]
        nb = scale[(b + interval_B) % K]
        notes.append((int(na), float(beat), 1.0, 96))    # voz A
        notes.append((int(nb), float(beat), 1.0, 80))    # voz B
    write_midi(path_mid, notes, tempo_bpm=bpm)

    # Render WAV.
    spb = 60.0 / bpm
    total = (len(pairs) + 1) * spb
    y = np.zeros(int(total * fs))
    for midi, start, dur, vel in notes:
        f0 = float(midi_to_freq(midi))
        n0 = int(start * spb * fs)
        ns = int(dur * spb * fs)
        tt = np.arange(ns) / fs
        env = np.exp(-3.0 * tt / (dur * spb))
        w = (np.sin(2 * np.pi * f0 * tt)
             + 0.4 * np.sin(2 * np.pi * 2 * f0 * tt)) * env * (vel / 127.0)
        y[n0:n0 + ns] += w[: len(y) - n0]
    sf.write(path_wav, mk.normalize_audio(y).astype(np.float32), int(fs))
    return notes


def main():
    print("=" * 68)
    print(" QUANTUM ENTANGLE  ::  polifonia entrelazada (Qiskit)")
    print("=" * 68)

    qc = build_entangled_circuit(bias=0.7)
    info = verify_entanglement(qc)
    print("\n Verificacion de entrelazamiento:")
    print(f"   estado global puro : {info['global_pure']}")
    print(f"   pureza reducida ρ_A: {info['reduced_purity_A']:.4f}  (<1 => entrelazado)")
    print(f"   ENTRELAZADO        : {info['entangled']}")

    pairs = sample_chords(qc, shots=48)

    # Correlacion A<->B: fraccion de disparos con a == b (deberia ser ~1.0).
    corr = np.mean([1 if a == b else 0 for a, b in pairs])
    print(f"\n Correlacion medida  a==b : {corr:.3f}  (entrelazamiento perfecto ~1.0)")

    # Escala pentatonica menor de La, 8 grados (2 octavas aprox).
    scale = [57, 60, 62, 64, 67, 69, 72, 74]

    notes = render_two_voices(
        pairs, scale,
        os.path.join(OUT, "entangled_duet.mid"),
        os.path.join(OUT, "entangled_duet.wav"),
        interval_B=2, bpm=88.0,
    )
    print(f"\n Generado un duo de {len(pairs)} acordes ({len(notes)} notas).")
    print("\n Salidas nuevas en output/quantum/:")
    for fn in ("entangled_duet.mid", "entangled_duet.wav"):
        print("   -", fn)
    print("=" * 68)


if __name__ == "__main__":
    main()
