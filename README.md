# Beautiful Music — Symbolic & Continuous Generation

Two music-generation pipelines trained from scratch on solo piano, aiming for a
**Studio Ghibli / Joe Hisaishi** aesthetic — peaceful, nostalgic, impressionist
harmony (maj7s, add9s, slow harmonic rhythm, stepwise melodies).

Built for **CSE 153/253: Machine Learning for Music** (Assignment 2). The task
was "make some beautiful music" by choosing two of four generation problems.
I chose:

1. **Symbolic, unconditioned** — learn a distribution over piano MIDI and sample it
   → [`outputs/symbolic_unconditioned.mid`](outputs/symbolic_unconditioned.mid)
2. **Continuous, unconditioned** — generate a raw audio waveform
   → [`outputs/continuous_unconditioned.mp3`](outputs/continuous_unconditioned.mp3)

 **The full write-up — narrative, code, plots, and embedded audio players — is
in [`workbook.html`](workbook.html).** It's self-contained (all media is inlined),
so download it and open in a browser, or serve it with **GitHub Pages** to get a
shareable live link. ([`workbook.ipynb`](workbook.ipynb) is the same content, but
GitHub may decline to preview it inline because of its size.)

 **~20-minute video walkthrough:**
[Google Drive](https://drive.google.com/file/d/1ygEh9EChzrj52sXWfZzw9FuD2lwvkHRo/view?usp=sharing)

---

## Task 1 — Symbolic, unconditioned (MIDI)

- **Data:** [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro)
  (recorded performance MIDI), filtered to a *style-targeted subset* — pieces
  are selected by **musical statistics** (pitch-class profile, note density,
  interval distribution, harmonic rhythm) that match the calm/impressionist
  target, rather than by composer name alone.
- **Tokenization:** [REMI](https://arxiv.org/abs/2002.00212) via
  [MidiTok](https://github.com/Natooz/MidiTok) — explicit bar/beat structure.
- **Models (3-way comparison on identical tokens):**
  1. **1st-order Markov chain** with linear-interpolation smoothing — baseline.
  2. **LSTM** language model (2-layer, ~1.7M params).
  3. **Decoder-only Transformer** (d=256, 4 heads, 4 layers, ~4.25M params).
- **Evaluation:** held-out perplexity + statistical *fitness functions*
  (pitch-class / interval / density / contour vs. the real impressionist subset)
  + a subjective discussion of *why low perplexity ≠ good music*.
- **Key finding:** on this ~12-hour subset the Transformer is **basically tied
  with the LSTM** despite being ~2.5× larger — a data-bottleneck result, not a
  bug. (Exact perplexities are in the workbook.)

**Code:** [`src/symbolic/`](src/symbolic/)
`style_subset_v5` (corpus selection) → `symbolic_v5_train` (tokenizer + all 3
models) → `symbolic_v5_sample` (sample, score, pick best) → `symbolic_v5_legato`
(rendering pass).

## Task 2 — Continuous, unconditioned (audio)

- **Representation:** [DAC](https://github.com/descript/descript-audio-codec)
  44.1 kHz neural-codec **latents** (pre-quantization, 86 Hz frame rate) — a
  compact continuous space to generate in, decoded back to waveform by DAC.
- **Model:** a **1D-UNet flow-matching** generator over the DAC latents, with
  FiLM-conditioned residual blocks and self-attention at the bottleneck for
  long-range coherence (sustained notes, phrasing).
- **Sampling:** Heun ODE sampler + weight EMA + velocity guidance + a
  candidate-filter to pick the most musical draw.
- **Longer coherent pieces:** *latent stitching* — each new clip is anchored to
  the previous clip's tail via RePaint-style flow-matching inpainting — followed
  by a light polish pass.

**Code:** [`src/continuous/`](src/continuous/)
`continuous_v3_dataset` (build DAC-latent corpus) → `continuous_v2_model`
(the flow-matching UNet) → `continuous_v3_train` → `continuous_v3_sample` /
`continuous_v3_stitch` → `continuous_v3_polish`.

---

## Repository layout

```
.
├── workbook.html          # Full report with embedded audio & plots (self-contained)
├── workbook.ipynb         # Same, as a runnable/renderable notebook
├── outputs/               # The two final generated pieces (graded deliverables)
├── src/
│   ├── symbolic/          # Task 1 pipeline (symbolic v5)
│   └── continuous/        # Task 2 pipeline (continuous v3)
├── figures/               # EDA plots
├── scripts/               # Data-download helper (MAESTRO)
└── README.md
```

> The pipeline modules were developed at the notebook's working directory, so
> the notebook's `import` cells reference them by bare name. The rendered
> `workbook.html`/`.ipynb` already contain all outputs and read correctly as-is;
> to *re-run* the notebook, add `src/symbolic` and `src/continuous` to your path.

## Reproducing

```bash
# 1. Get the data (MAESTRO v3, ~120 GB; see the script for options)
pwsh scripts/download_maestro_full.ps1

# 2. Symbolic task
python src/symbolic/style_subset_v5.py     # build the style-targeted corpus
python src/symbolic/symbolic_v5_train.py   # tokenize + train Markov / LSTM / Transformer
python src/symbolic/symbolic_v5_sample.py  # sample, evaluate, export symbolic_unconditioned.mid

# 3. Continuous task
python src/continuous/continuous_v3_dataset.py  # cache DAC latents
python src/continuous/continuous_v3_train.py    # train the flow-matching UNet
python src/continuous/continuous_v3_stitch.py   # sample + stitch + polish -> continuous_unconditioned.mp3
```

Trained on an NVIDIA RTX 4090 (PyTorch 2.11, CUDA 13). Key dependencies:
`torch`, `torchaudio`, `miditok`, `symusic`, `descript-audio-codec`, `librosa`,
`soundfile`, `pretty_midi`, `music21`, `numpy`, `pandas`, `matplotlib`.

## Acknowledgements

- Dataset: **MAESTRO v3** (Hawthorne et al., 2019).
- Codec: **Descript Audio Codec (DAC)** (Kumar et al., 2023).
- Tokenization: **REMI** (Huang & Yang, 2020) via **MidiTok**.
- Ideas drawn from Music Transformer (Huang et al., 2019), flow matching
  (Lipman et al., 2023), and RePaint inpainting (Lugmayr et al., 2022).

Course project for CSE 153/253, UC San Diego. Models are trained from scratch;
pretrained components (the DAC codec) are used only as fixed encoders/decoders.
