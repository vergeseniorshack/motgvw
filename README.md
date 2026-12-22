> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Phase-Space Studio — `quantum-laplace-audio-3d`

A real-time **3D/4D simulator and synthesizer** that treats audio as a geometric object living in *phase space*. You can **rotate, warp, and collapse** it, and those transformations are turned back into sound — including a quantum-inspired generative composer.

![Phase-Space Studio](docs/screenshot.png)

It brings together four classical tools from signal processing and quantum mechanics into one interactive instrument:

- **Fractional Fourier Transform (FrFT)** — rotates a signal in the time–frequency plane.
- **Laplace surface** $|X(\sigma + j\omega)|$ — the 3D topography of poles and resonances.
- **Wigner–Ville distribution** — the phase-space energy density.
- **4D quaternion / SO(4) rotations** — spin the state vector $[t,\omega,\sigma,x]$ and project it back to audio.

---

## Why it works (the one idea that ties it all together)

The entire project rests on one rigorous fact:

> **The Fractional Fourier Transform at angle $\alpha$ *is* the time-evolution
> operator of the quantum harmonic oscillator.**

The FrFT kernel is exactly the **Mehler kernel**, which is the propagator (Green's
function) of the quantum harmonic oscillator Hamiltonian $\hat{H}$:

$$
\hat{U}(t) = e^{-i\hat{H}t/\hbar} \quad\Longleftrightarrow\quad \mathcal{F}^{\alpha}, \qquad \alpha = \omega t .
$$

So when you drag the **α** knob, you are not *simulating* quantum evolution — you
are literally **propagating a harmonic-oscillator state in time**. That is what
makes every layer physically consistent rather than decorative:

| Interface object | Physics | Musical role |
|---|---|---|
| Rotation $\alpha$ (FrFT) | time evolution $e^{-i\hat H t/\hbar}$ (Mehler) | tempo / thematic development |
| $\alpha = 0^\circ \to 90^\circ$ | position $x \to$ momentum $p$ | rhythmic pulses $\to$ pure tones |
| Intermediate $\alpha$ | squeezed / coherent state | time and frequency entangled |
| Laplace pole $s = \sigma + j\omega$ | resonance (Gamow state) | $j\omega$ = pitch, $\sigma$ = decay / sustain |
| Surface $|X(s)|$ | potential well | which notes are "allowed" |
| $P(\omega) = \lvert X(\sigma+j\omega,\alpha)\rvert^2$ | Born rule | probability a note sounds |
| Sampling at a beat | wavefunction collapse | the note that actually plays |

Two more rigorous properties are used directly:

1. **The FrFT rotates the Wigner distribution.** Applying $\mathcal{F}^\alpha$ to a
   signal rotates its Wigner–Ville distribution by exactly $\alpha$ in the
   $(t,\omega)$ plane. That is why the on-screen Wigner viewer *turns* when you
   move the α slider — the rotation you see is the definition of the transform.

2. **A chord is a superposition.** In the generative composer, the amplitude of
   each note is a complex number $c_k$; its "presence" is $|c_k|^2$. Notes that are
   simultaneously present sound together — a chord *is* a superposition of notes,
   so harmony emerges from the quantum state instead of being scripted.

### The math core (validated to machine precision)

The Python kernel (`python_core/math_kernel.py`) implements each operator exactly:

- **FrFT** via the unitary **Candan–Kutay–Ozaktas** discrete transform. Instead of
  the fragile "fast" chirp algorithm, it builds the matrix $S$ that commutes with
  the DFT and uses its Hermite–Gauss eigenvectors:

$$
\mathcal{F}^{a} = V \,\mathrm{diag}\!\big(e^{-j\,a\,k\,\pi/2}\big)\, V^{\mathsf T}.
$$

  Integer Hermite orders $k$ are assigned by **joint diagonalization** of $S$,
  $\mathrm{Re}\,F$, and $\mathrm{Im}\,F$ (residue class of the DFT eigenvalue), which
  removes the degeneracy that breaks naive orderings. Result: $a=1$ reproduces the
  DFT to $\sim10^{-12}$, the transform is exactly unitary ($\sim10^{-16}$), and
  additivity $\mathcal F^{a_1}\mathcal F^{a_2}=\mathcal F^{a_1+a_2}$ holds to $\sim10^{-14}$.

- **Laplace surface** $Z=|X(\sigma+j\omega)|$ — ridges are the poles (resonances).
- **Wigner–Ville** $W(t,\omega)=\int x_a(t+\tfrac\tau2)\,x_a^\*(t-\tfrac\tau2)\,e^{-j\omega\tau}\,d\tau$.
- **Quaternion SO(4)** rotation $V' = q_L\,V\,q_R$ of $[t,\omega,\sigma,x]$, with
  isoclinic (double) rotations, verified norm-preserving to $\sim10^{-12}$.

---

## How it visualizes

Everything renders live on the GPU (Three.js + custom GLSL) and in the browser DSP:

- **Laplace topography** — a `PlaneGeometry` is displaced in a **vertex shader** into
  the surface $|X(s)|$. Each harmonic is a resonant peak whose center **rotates with
  α** and **shifts with σ**. A fragment shader colors it by phase or amplitude with
  cheap screen-space normals for lighting.
- **4D quaternion cloud** — each active note becomes its own point cloud of state
  vectors $[t,\omega,\sigma,x]$, colored by a chromatic wheel. An isoclinic SO(4)
  rotation spins it; the 4D→3D projection is what you orbit.
- **Wigner viewer** — the Wigner–Ville distribution is computed *in the browser*
  (own FFT + analytic signal) and drawn as a heat map that **rotates with α**,
  making the phase-space rotation visible in real time.
- **Chromatic keyboard** — the 12 notes; active notes glow in their color and
  **flash when they sound**, cross-linking the audio, the cloud, and the keyboard.

## How it sounds

- **Web Audio synthesis** — `PhaseSpaceSynth` applies the FrFT's quadratic phase to
  a harmonic series in real time (chirp dispersion) via a `PeriodicWave`, plus a
  pluck voice for note triggering. σ tilts the spectrum and opens/closes a filter.
- **Rotate to play** — as you spin the cloud, each note's projected weight changes;
  a Born-rule sample turns those weights into notes, so **rotation becomes music**.
- **Generative composition** — a state $\psi$ over the active notes evolves under
  $H = \mathrm{diag}(E_k) + J_{k\ell}$ (harmonic-oscillator ladder + a
  consonance-weighted coupling). Notes are born, grow, decay, and disappear as
  $|c_k|^2$ crosses thresholds; measurement back-action creates motifs, and periodic
  perturbations inject new ideas. Chords are built around the Born-sampled root
  (diatonic stacked thirds, or fixed qualities: maj, min, maj7, min7, dom7, sus4,
  dim, aug, power).

### Audio examples (`python_core/output/`)

Rendered by the Python core — download and listen:

- [`audio_original.wav`](python_core/output/audio_original.wav) — the seed multi-harmonic signal.
- [`audio_frft_a0.5.wav`](python_core/output/audio_frft_a0.5.wav) — same signal rotated 45° in phase space (chirp dispersion).
- [`audio_4d_rot90.wav`](python_core/output/audio_4d_rot90.wav) — 4D quaternion rotation projected back to audio.
- [`quantum/quantum_melody.wav`](python_core/output/quantum/quantum_melody.wav) — melody composed by Born-rule collapse.
- [`quantum/entangled_duet.wav`](python_core/output/quantum/entangled_duet.wav) — two entangled voices (Qiskit Bell state).

### Gallery (offline validation from the Python core)

| Laplace surface $\lvert X(s)\rvert$ | Wigner–Ville $W(t,\omega)$ | Quantum composition |
|---|---|---|
| ![Laplace surface](docs/laplace_surface.png) | ![Wigner-Ville](docs/wigner_ville.png) | ![Quantum piano-roll](docs/quantum_pianoroll.png) |
| Two ridges = two damped modes (poles). | Chirp diagonal + steady tone + cross-terms. | $\lvert\psi(t)\rvert^2$ flowing; cyan = Born collapses. |

---

## The three modes (UI)

A custom glass HUD ("Phase-Space Studio") organized by intent, not by module:

- **Explorar** (physics) — α rotation, σ attenuation, f0, harmonics, surface color/mesh.
- **Tocar** (instrument) — chromatic keyboard, octave, spin-to-play, harmony/chords, glow.
- **Componer** (generative) — consonance, movement, new-ideas, memory + a big compose button.

A persistent transport bar carries play, tempo, master volume, and a "now playing" chip.

---

## Project structure

```
python_core/
├── math_kernel.py        # FrFT, Laplace, Wigner-Ville, quaternion SO(4)  (validated)
├── run_simulation.py     # offline figures + WAV + JSON export
├── quantum_composer.py   # Born-rule composition -> MIDI + WAV + piano-roll
└── quantum_entangle.py   # entangled two-voice duet (Qiskit)
src/
├── shaders/              # laplace.vert / laplace.frag  (GPU surface)
├── audio/phaseSynth.ts   # Web Audio engine (drone + pluck + master)
├── graphics/             # scene3D.ts, quaternionCloud.ts (Three.js)
├── dsp/                  # fft, wignerLive, quaternion, eigen, signal, notes
├── quantum/              # cloudEngine.ts, generativeComposer.ts
├── ui/                   # studio.ts + ui.css  (the HUD)
└── main.ts
```

## Getting started

**Web app**

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # tsc --noEmit + vite build (0 TS errors)
```

**Python core**

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on Unix
pip install numpy scipy matplotlib librosa sympy qiskit

python python_core/math_kernel.py       # run the validation self-test
python python_core/run_simulation.py    # generate figures + audio + data
python python_core/quantum_composer.py  # quantum melody -> MIDI/WAV/piano-roll
python python_core/quantum_entangle.py  # entangled duet (Qiskit)
```

## Tech stack

Vite · TypeScript · Three.js · GLSL · Web Audio API · NumPy/SciPy · Qiskit.

## Honest notes

- The quantum-wave layer (Schrödinger evolution, Born-rule collapse, FrFT–QHO
  identity) is rigorous and classically simulable — **no quantum hardware needed**.
- True **entanglement** (the Bell-state duet) is the one part that needs a
  state-vector simulator; it uses Qiskit and verifies entanglement directly
  (pure global state + mixed reduced density matrix, correlation $\approx 1$).
- The presence thresholds and consonance weights that shape the generative music
  are *design choices*, not physical law — they are the knobs that control texture.

---

*Built as an experiment in making the mathematics of phase space audible and
playable. Contributions and forks welcome.*


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
