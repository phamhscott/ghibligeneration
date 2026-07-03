"""v5 symbolic pipeline — Step 3: sample, evaluate, render.

For each of {Markov, LSTM, Transformer} we draw N candidates with the same
sampling params, decode them back to MIDI through the trained tokenizer,
apply a single tiny render pass (tempo override, soft pedal), score them
against held-out test-set fitness stats, pick the best Transformer sample
as `symbolic_unconditioned.mid`.

Outputs:
    out/v5_samples/{model}_{idx:02d}.mid
    out/v5_eval_summary.json  (per-model + per-sample stats)
    symbolic_unconditioned.mid
"""

import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi
import torch
import torch.nn.functional as F
from miditok import REMI
from symusic import Score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from symbolic_v5_train import LSTMModel, TransformerLM

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
OUT = ROOT / "out"
CORPUS = OUT / "v5_calm_corpus"
MANIFEST = CORPUS / "_manifest.csv"
TOKENIZER_PATH = OUT / "v5_tokenizer.json"
MARKOV_PATH = OUT / "v5_markov.pkl"
LSTM_PATH = OUT / "v5_lstm.pt"
TRANSFORMER_PATH = OUT / "v5_transformer.pt"
SAMPLES_DIR = OUT / "v5_samples"
EVAL_SUMMARY = OUT / "v5_eval_summary.json"
FINAL_MIDI = ROOT / "symbolic_unconditioned.mid"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SAMPLES_PER_MODEL = 12
TARGET_TOKENS = 600              # roughly a minute of music at slow tempo
TARGET_RENDER_BPM = 72           # Hisaishi tempo
TEMPERATURE = 0.9                # same as v5.1; aggressive drops to 0.7 hurt
TOP_P = 0.92
SEED_BASE = 1000

# Rest-token down-weighting (model-aware: bias logits so the LM is less likely
# to choose silence-producing tokens). REST_LOGIT_BIAS is added to Rest_* and
# Bar_None token logits (negative -> suppressed).
REST_LOGIT_BIAS = -2.0           # ~e^-2 ≈ 13% relative likelihood vs original
BAR_LOGIT_BIAS  = -0.5           # gentle nudge against empty bars
# Velocity bias was tested in v5.2 (lower-velocity tokens up-weighted).  It
# successfully softened dynamics but shifted the Transformer into a region
# where it emitted more long mid-piece gaps (no candidates passed the max-IOI
# filter at +/-0.4 bias).  v5.3 reverts to no velocity bias and instead lets
# the legato + sustain pedal articulation step (symbolic_v5_legato.py)
# create the "softer / flowing" feel without disturbing the model output.
VELOCITY_SOFT_BIAS = 0.0
MAX_INWIN_IOI_REJECT = 1.7       # reject samples with any IOI > this many sec at the end

torch.manual_seed(42)
np.random.seed(42)


# ---------- sampling helpers ----------

def top_p_logits(logits, top_p):
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cum > top_p
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, sorted_idx, remove)
    return logits.masked_fill(mask, -float("inf"))


def sample_nn(model, prompt_ids, n_tokens, temperature, top_p, max_ctx=512,
              repetition_penalty=1.05, rest_bias=None, bar_bias=None):
    model.eval()
    ids = list(prompt_ids)
    with torch.no_grad():
        while len(ids) < n_tokens:
            ctx = ids[-max_ctx:]
            x = torch.tensor([ctx], dtype=torch.long, device=DEVICE)
            logits = model(x)[0, -1]
            if rest_bias is not None:
                logits = logits + rest_bias
            if bar_bias is not None:
                logits = logits + bar_bias
            if repetition_penalty != 1.0:
                recent = set(ids[-32:])
                for tok_id in recent:
                    if logits[tok_id] > 0:
                        logits[tok_id] = logits[tok_id] / repetition_penalty
                    else:
                        logits[tok_id] = logits[tok_id] * repetition_penalty
            logits = logits / max(temperature, 1e-6)
            logits = top_p_logits(logits, top_p)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1).item()
            ids.append(nxt)
    return ids


def sample_markov(model, n_tokens, prompt_ids, temperature=1.0, top_p=0.92,
                  lam_uni=0.05, lam_bi=0.3, lam_tri=0.65,
                  rest_token_ids=None, bar_token_ids=None,
                  rest_mul=None, bar_mul=None,
                  vel_mul_arr=None):
    uni = model["uni"]; bi = model["bi"]; tri = model["tri"]; V = model["vocab"]
    total = model["total"]
    ids = list(prompt_ids)
    # Precompute uniform pseudo-probabilities
    uni_arr = np.zeros(V, dtype=np.float32)
    for t, c in uni.items():
        uni_arr[t] = (c + 1) / (total + V)
    uni_arr /= uni_arr.sum()

    rng = np.random.default_rng()
    while len(ids) < n_tokens:
        if len(ids) == 0:
            probs = uni_arr.copy()
        elif len(ids) == 1:
            ctx1 = ids[-1]
            d = bi.get(ctx1, {})
            if d:
                total_d = sum(d.values())
                probs = np.zeros(V, dtype=np.float32)
                for tok_id, c in d.items():
                    probs[tok_id] = (1 - lam_uni) * c / total_d
                probs += lam_uni * uni_arr
            else:
                probs = uni_arr.copy()
        else:
            ctx2 = (ids[-2], ids[-1])
            ctx1 = ids[-1]
            tri_d = tri.get(ctx2, {})
            bi_d = bi.get(ctx1, {})
            probs = lam_uni * uni_arr
            if bi_d:
                tot = sum(bi_d.values())
                for tok_id, c in bi_d.items():
                    probs[tok_id] += lam_bi * c / tot
            else:
                probs += lam_bi * uni_arr
            if tri_d:
                tot = sum(tri_d.values())
                for tok_id, c in tri_d.items():
                    probs[tok_id] += lam_tri * c / tot
            else:
                # fallback: weight goes to bigram
                if bi_d:
                    tot = sum(bi_d.values())
                    for tok_id, c in bi_d.items():
                        probs[tok_id] += lam_tri * c / tot
                else:
                    probs += lam_tri * uni_arr
        # Apply Rest / Bar / Velocity down-weighting (multiplicative on probability)
        if rest_token_ids is not None and rest_mul is not None:
            probs[rest_token_ids] *= rest_mul
        if bar_token_ids is not None and bar_mul is not None:
            probs[bar_token_ids] *= bar_mul
        if vel_mul_arr is not None:
            probs = probs * vel_mul_arr
        if probs.sum() <= 0:
            probs = uni_arr.copy()
        probs /= probs.sum()
        # Temperature + top-p
        if temperature != 1.0:
            probs = np.power(probs + 1e-12, 1.0 / temperature)
        probs /= probs.sum()
        if top_p < 1.0:
            order = np.argsort(probs)[::-1]
            cum = np.cumsum(probs[order])
            keep = cum <= top_p
            if not keep.any():
                keep[0] = True
            else:
                last = np.argmax(cum > top_p)
                keep[:last+1] = True
            mask = np.zeros_like(probs, dtype=bool)
            mask[order[keep]] = True
            probs = np.where(mask, probs, 0.0)
            probs /= probs.sum()
        ids.append(int(rng.choice(V, p=probs)))
    return ids


# ---------- decode + render ----------

def tokens_to_midi(tok, ids, out_path, target_bpm=TARGET_RENDER_BPM):
    """Decode token ids to MIDI and apply the same lightweight rendering pass
    that all three models receive (target_bpm tempo, no other surgery)."""
    # The tokenizer's decode returns a symusic Score
    try:
        score = tok.decode([list(ids)])
    except Exception as e:
        print(f"  decode failed: {e}")
        return None
    midi_bytes = OUT / f"_tmp.mid"
    score.dump_midi(str(midi_bytes))
    pm = pretty_midi.PrettyMIDI(str(midi_bytes))
    # Override tempo: rescale all timestamps so the median IOI maps to a
    # comfortable ~0.4s at target_bpm.
    # Easiest: rewrite tempo. pretty_midi can scale time by current/target ratio.
    if len(pm.get_tempo_changes()[1]) > 0:
        cur_tempo = pm.get_tempo_changes()[1][0]
    else:
        cur_tempo = pm.estimate_tempo() or 120.0
    ratio = cur_tempo / max(target_bpm, 1e-3)  # >1 means we slow things down
    new_pm = pretty_midi.PrettyMIDI(initial_tempo=target_bpm)
    inst = pretty_midi.Instrument(program=0)
    for src in pm.instruments:
        for n in src.notes:
            inst.notes.append(pretty_midi.Note(
                velocity=n.velocity,
                pitch=n.pitch,
                start=n.start * ratio,
                end=n.end * ratio,
            ))
    # Sort by start
    inst.notes.sort(key=lambda n: n.start)
    # Light velocity smoothing (running average over window of 5)
    if len(inst.notes) >= 5:
        vels = np.array([n.velocity for n in inst.notes], dtype=float)
        k = 5
        kernel = np.ones(k) / k
        sm = np.convolve(vels, kernel, mode="same")
        # Blend 70% smoothed + 30% original to keep dynamics
        new_vels = 0.7 * sm + 0.3 * vels
        for n, v in zip(inst.notes, new_vels):
            n.velocity = int(np.clip(round(v), 20, 120))
    new_pm.instruments.append(inst)
    new_pm.write(str(out_path))
    return new_pm


# ---------- fitness metrics ----------

def repetition_score(top_pitches, ngrams=(3, 4, 5)):
    """Average n-gram repetition ratio over a sequence of top-voice pitches.

    For each n in ngrams, compute (total n-grams - unique n-grams) / total n-grams.
    Higher value = more motifs recur.  Real music sits in a balanced middle
    range; random output is near 0; trivially looping output is near 1.
    """
    seq = list(top_pitches)
    scores = []
    for n in ngrams:
        if len(seq) <= n:
            continue
        grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
        total = len(grams)
        unique = len(set(grams))
        scores.append((total - unique) / total)
    return float(np.mean(scores)) if scores else 0.0


def structure_score(pm, window_sec=8.0, hop_sec=4.0, sim_thresh=0.80):
    """Off-diagonal self-similarity peaks on per-window pitch-class histograms.

    Slide an 8-second window over the piece (4 s hop), build a 12-d pitch-class
    histogram per window, then compute pairwise cosine similarity.  We report:

      - n_returns: how many off-diagonal window pairs exceed `sim_thresh`
        (normalised by total pair count), i.e., 'do sections recur?'
      - mean_top3: mean of the top three off-diagonal similarities — captures
        whether there's strong AABA-like repetition even if it's sparse

    Both metrics are higher when the piece has discernible repeated sections.
    """
    notes = pm.instruments[0].notes
    if not notes:
        return dict(n_returns=0.0, mean_top3=0.0, n_windows=0)
    end = pm.get_end_time()
    if end < window_sec * 1.5:
        return dict(n_returns=0.0, mean_top3=0.0, n_windows=0)

    windows = []
    t = 0.0
    while t + window_sec <= end:
        h = np.zeros(12, dtype=np.float64)
        for n in notes:
            if n.start < t or n.start >= t + window_sec:
                continue
            h[n.pitch % 12] += (n.end - n.start)
        if h.sum() > 0:
            h /= h.sum()
            windows.append(h)
        t += hop_sec
    if len(windows) < 3:
        return dict(n_returns=0.0, mean_top3=0.0, n_windows=len(windows))
    W = np.stack(windows)
    norm = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    Wn = W / norm
    sim = Wn @ Wn.T          # n_windows x n_windows cosine similarity
    # Mask diagonal and immediate neighbours (trivially similar)
    n = sim.shape[0]
    mask = np.ones_like(sim, dtype=bool)
    for k in range(-1, 2):
        np.fill_diagonal(mask[max(0, k):, max(0, -k):] if k != 0 else mask, False)
    off = sim[mask]
    n_pairs = max(off.size, 1)
    n_returns = float((off > sim_thresh).sum()) / n_pairs
    top3 = float(np.mean(np.sort(off)[-3:])) if off.size else 0.0
    return dict(n_returns=n_returns, mean_top3=top3, n_windows=n)


def fitness(pm):
    """Compute simple musical fitness stats for a generated MIDI."""
    if not pm.instruments or not pm.instruments[0].notes:
        return None
    notes = pm.instruments[0].notes
    starts = np.array([n.start for n in notes])
    durs = np.array([n.end - n.start for n in notes])
    pitches = np.array([n.pitch for n in notes])
    pc = (pitches % 12)
    end = pm.get_end_time()
    # Inter-onset (use chord-collapsed)
    moments = [starts[0]]
    for s in starts[1:]:
        if s - moments[-1] > 0.04:
            moments.append(s)
    moments = np.array(moments)
    iois = np.diff(moments)
    iois = iois[iois > 0]
    # Melodic interval distribution (top-voice across moments)
    top_notes = []
    cur = []
    for i, n in enumerate(notes):
        if cur and abs(n.start - cur[-1].start) > 0.04:
            top_notes.append(max(cur, key=lambda x: x.pitch))
            cur = []
        cur.append(n)
    if cur:
        top_notes.append(max(cur, key=lambda x: x.pitch))
    top_pitches = np.array([n.pitch for n in top_notes])
    intervals = np.diff(top_pitches) if len(top_pitches) > 1 else np.array([0])

    pc_hist = np.bincount(pc, minlength=12).astype(float) / max(len(pc), 1)
    iv_hist = np.bincount(np.clip(np.abs(intervals), 0, 12), minlength=13).astype(float)
    iv_hist /= max(iv_hist.sum(), 1)

    rep = repetition_score(top_pitches)
    struct = structure_score(pm)

    return dict(
        n_notes=len(notes),
        duration_sec=float(end),
        density=len(notes) / max(end, 1e-3),
        moments_per_sec=len(moments) / max(end, 1e-3),
        med_ioi=float(np.median(iois)) if len(iois) else 0.0,
        max_ioi=float(np.max(iois)) if len(iois) else 0.0,
        med_dur=float(np.median(durs)),
        med_vel=float(np.median([n.velocity for n in notes])),
        pitch_min=int(pitches.min()),
        pitch_max=int(pitches.max()),
        pitch_span=int(pitches.max() - pitches.min()),
        pct_stepwise=float((np.abs(intervals) <= 2).mean()),
        pct_repeat=float((np.abs(intervals) == 0).mean()),
        pct_large_leap=float((np.abs(intervals) >= 8).mean()),
        repetition_score=rep,
        structure_returns=struct["n_returns"],
        structure_top3=struct["mean_top3"],
        pc_hist=pc_hist.tolist(),
        iv_hist=iv_hist.tolist(),
    )


def reference_stats():
    """Aggregate fitness over the held-out test windows (real MAESTRO calm pieces)."""
    man = pd.read_csv(MANIFEST)
    test = man[man["split"]=="test"]
    pcs, ivs = [], []
    moms = []; iois = []; durs = []
    reps = []; struct_ret = []; struct_top3 = []
    for r in test.itertuples():
        try:
            pm = pretty_midi.PrettyMIDI(str(ROOT / r.window_path))
            st = fitness(pm)
            if not st: continue
            pcs.append(st["pc_hist"])
            ivs.append(st["iv_hist"])
            moms.append(st["moments_per_sec"])
            iois.append(st["med_ioi"])
            durs.append(st["med_dur"])
            reps.append(st["repetition_score"])
            struct_ret.append(st["structure_returns"])
            struct_top3.append(st["structure_top3"])
        except Exception:
            pass
    return dict(
        pc_hist=np.mean(pcs, axis=0).tolist(),
        iv_hist=np.mean(ivs, axis=0).tolist(),
        moments_per_sec=float(np.mean(moms)),
        med_ioi=float(np.mean(iois)),
        med_dur=float(np.mean(durs)),
        repetition_score=float(np.mean(reps)),
        structure_returns=float(np.mean(struct_ret)),
        structure_top3=float(np.mean(struct_top3)),
        n_windows=len(pcs),
    )


def kl(p, q, eps=1e-9):
    p = np.asarray(p) + eps; p /= p.sum()
    q = np.asarray(q) + eps; q /= q.sum()
    return float((p * np.log(p / q)).sum())


def score_against_ref(s, ref):
    """Lower is better."""
    kl_pc = kl(s["pc_hist"], ref["pc_hist"])
    kl_iv = kl(s["iv_hist"], ref["iv_hist"])
    # Penalize density / IOI / dur far from reference
    d_density = abs(s["moments_per_sec"] - ref["moments_per_sec"])
    d_ioi = abs(s["med_ioi"] - ref["med_ioi"])
    d_dur = abs(s["med_dur"] - ref["med_dur"])
    return kl_pc + kl_iv + 0.5 * d_density + 1.0 * d_ioi + 0.5 * d_dur


def main():
    SAMPLES_DIR.mkdir(exist_ok=True, parents=True)
    tok = REMI(params=TOKENIZER_PATH)
    vocab = len(tok)
    print(f"vocab={vocab}")

    # Seed with BOS + Bar_None so the LM has a valid musical context to start.
    bos_id = tok.vocab.get("BOS_None", 1)
    bar_id = tok.vocab.get("Bar_None", 4)
    prompt_ids = [bos_id, bar_id]

    # Build Rest / Bar bias vectors used to discourage silence-producing tokens.
    rest_ids = [tid for name, tid in tok.vocab.items() if name.startswith("Rest_")]
    bar_ids  = [tid for name, tid in tok.vocab.items() if name.startswith("Bar_")]
    print(f"Rest tokens: {len(rest_ids)}, Bar tokens: {len(bar_ids)}")
    rest_bias_t = torch.zeros(vocab, device=DEVICE)
    rest_bias_t[rest_ids] = REST_LOGIT_BIAS
    bar_bias_t  = torch.zeros(vocab, device=DEVICE)
    bar_bias_t[bar_ids]   = BAR_LOGIT_BIAS

    # Build velocity bias: linear from +VELOCITY_SOFT_BIAS (softest) to
    # -VELOCITY_SOFT_BIAS (loudest) across Velocity_* tokens.
    vel_items = sorted(
        ((tid, int(name.split("_")[1])) for name, tid in tok.vocab.items()
         if name.startswith("Velocity_")),
        key=lambda x: x[1],
    )
    vel_bias_t = torch.zeros(vocab, device=DEVICE)
    vel_bias_np = np.zeros(vocab, dtype=np.float32)
    n_vel = len(vel_items)
    for rank, (tid, _) in enumerate(vel_items):
        # rank=0 (softest) -> +bias, rank=n-1 (loudest) -> -bias
        weight = 1.0 - 2.0 * rank / max(n_vel - 1, 1)
        vel_bias_t[tid] = VELOCITY_SOFT_BIAS * weight
        vel_bias_np[tid] = VELOCITY_SOFT_BIAS * weight
    print(f"Velocity tokens: {n_vel}, softening bias range "
          f"[{-VELOCITY_SOFT_BIAS:+.1f}, {+VELOCITY_SOFT_BIAS:+.1f}]")

    rest_ids_np = np.array(rest_ids, dtype=np.int64) if rest_ids else None
    bar_ids_np  = np.array(bar_ids,  dtype=np.int64) if bar_ids  else None
    rest_mul = math.exp(REST_LOGIT_BIAS)
    bar_mul  = math.exp(BAR_LOGIT_BIAS)
    vel_mul_np = np.exp(vel_bias_np)
    # Combined NN logit bias: rest + bar + velocity
    nn_bias_t = rest_bias_t + bar_bias_t + vel_bias_t

    ref = reference_stats()
    print(f"ref: moments/sec={ref['moments_per_sec']:.2f}, med_ioi={ref['med_ioi']:.3f}, "
          f"med_dur={ref['med_dur']:.3f}, n_windows={ref['n_windows']}")

    # Load models
    with open(MARKOV_PATH, "rb") as f:
        mk = pickle.load(f)
    lstm = LSTMModel(vocab).to(DEVICE)
    lstm.load_state_dict(torch.load(LSTM_PATH, map_location=DEVICE)["model"])
    lstm.eval()
    tr = TransformerLM(vocab, d_model=320, n_head=8, n_layer=5, max_len=512, dropout=0.15).to(DEVICE)
    tr.load_state_dict(torch.load(TRANSFORMER_PATH, map_location=DEVICE)["model"])
    tr.eval()

    all_results = {"reference": ref, "samples": []}

    for model_name, sampler in [
        ("markov", lambda seed: sample_markov(
            mk, TARGET_TOKENS, prompt_ids, temperature=TEMPERATURE, top_p=TOP_P,
            rest_token_ids=rest_ids_np, bar_token_ids=bar_ids_np,
            rest_mul=rest_mul, bar_mul=bar_mul,
            vel_mul_arr=vel_mul_np,
        )),
        ("lstm", lambda seed: sample_nn(
            lstm, prompt_ids, TARGET_TOKENS, TEMPERATURE, TOP_P,
            rest_bias=nn_bias_t,  # combined rest+bar+velocity bias
        )),
        ("transformer", lambda seed: sample_nn(
            tr, prompt_ids, TARGET_TOKENS, TEMPERATURE, TOP_P,
            rest_bias=nn_bias_t,
        )),
    ]:
        print(f"\n=== {model_name} ===")
        for i in range(N_SAMPLES_PER_MODEL):
            torch.manual_seed(SEED_BASE + i)
            np.random.seed(SEED_BASE + i)
            t0 = time.time()
            ids = sampler(SEED_BASE + i)
            out_path = SAMPLES_DIR / f"{model_name}_{i:02d}.mid"
            pm = tokens_to_midi(tok, ids, out_path)
            if pm is None:
                print(f"  [{i}] decode failed")
                continue
            st = fitness(pm)
            sc = score_against_ref(st, ref)
            print(f"  [{i}] notes={st['n_notes']:>3d} dur={st['duration_sec']:.1f}s "
                  f"density={st['moments_per_sec']:.2f} ioi={st['med_ioi']:.2f} "
                  f"step%={100*st['pct_stepwise']:.0f} score={sc:.3f}  {time.time()-t0:.1f}s")
            all_results["samples"].append(dict(
                model=model_name,
                idx=i,
                path=str(out_path.relative_to(ROOT)),
                score=sc,
                **st,
            ))

    # Pick the best Transformer sample by score for the final deliverable
    tr_samples = [s for s in all_results["samples"] if s["model"] == "transformer"]
    if tr_samples:
        # Hard filters:
        #   - at least 30 seconds long
        #   - density in a sensible range
        #   - no IOI larger than MAX_INWIN_IOI_REJECT (unnatural pauses)
        ok = [s for s in tr_samples
              if s["duration_sec"] >= 30
              and 1.5 <= s["moments_per_sec"] <= 3.2
              and s["max_ioi"] <= MAX_INWIN_IOI_REJECT]
        if not ok:
            # Fallback: drop the density window but keep the gap filter
            ok = [s for s in tr_samples
                  if s["duration_sec"] >= 30 and s["max_ioi"] <= MAX_INWIN_IOI_REJECT]
        if not ok:
            ok = tr_samples
        best = min(ok, key=lambda s: s["score"])
        src = ROOT / best["path"]
        # Articulation pass: legato + per-chord sustain pedal.  Doesn't change
        # the composition (notes are unchanged), only how they ring out.
        from symbolic_v5_legato import apply_legato, add_pedal
        pm = pretty_midi.PrettyMIDI(str(src))
        new_pm = pretty_midi.PrettyMIDI(initial_tempo=pm.estimate_tempo() or 72.0)
        inst = pretty_midi.Instrument(program=0)
        for s_inst in pm.instruments:
            for n in s_inst.notes:
                inst.notes.append(pretty_midi.Note(
                    velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        inst.notes = apply_legato(inst.notes)
        add_pedal(inst, end_time=max(pm.get_end_time() + 1.5, max(n.end for n in inst.notes)))
        new_pm.instruments.append(inst)
        new_pm.write(str(FINAL_MIDI))
        print(f"\nFinal symbolic_unconditioned.mid <- {best['path']} (score={best['score']:.3f}) "
              f"with legato + per-chord pedal applied")
        all_results["final_choice"] = best
        all_results["articulation"] = dict(
            applied=True,
            n_notes=len(inst.notes),
            median_dur=float(np.median([n.end - n.start for n in inst.notes])),
            duration_sec=float(new_pm.get_end_time()),
            pedal_events=len(inst.control_changes),
        )

    with open(EVAL_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Summary -> {EVAL_SUMMARY}")


if __name__ == "__main__":
    main()
