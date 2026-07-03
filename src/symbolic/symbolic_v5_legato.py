"""Apply legato + sustain-pedal post-processing to a symbolic MIDI.

Two surgical, deterministic edits:

1. Note-duration extension: for each note, extend its end-time so it overlaps
   the next note in the same pitch class (avoiding doubling on repeated
   pitches) by a small amount.  This gives the finger-legato effect — the
   piece sounds like one note flowing into the next, not like a sequence of
   discrete strikes.

2. Sustain pedal events: emit pedal-down (CC 64 = 127) at the start of every
   "chord-moment" and pedal-up just before each new chord-moment.  This is the
   "change pedal on every chord" rule of thumb pianists use — the pedal makes
   the notes within a chord ring together but clears between chord changes so
   it doesn't get muddy.

Neither step adds or removes notes, so the composition is unchanged.
"""

import sys
from pathlib import Path

import pretty_midi
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SRC = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2\out\v5_compare\v51_transformer_chosen.mid")
DST = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2\symbolic_unconditioned.mid")

CHORD_MERGE_SEC = 0.05   # near-simultaneous starts are one chord moment
LEGATO_OVERLAP  = 0.12   # how much the previous note should overhang into the next
LEGATO_MIN_DUR  = 0.25   # never shrink notes below this (preserve articulation on short notes)
LEGATO_MAX_DUR  = 3.5    # cap on how long a single note can ring (final-note tail)
PEDAL_LIFT_LEAD = 0.025  # lift pedal this long before the next chord, then drop again


def apply_legato(notes):
    """Extend each note's end-time so it overhangs into the next note in the
    melodic line (= the next note that isn't already simultaneous with it).
    """
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    # Find each note's "next chord moment" start time
    moments = [notes[0].start]
    for n in notes[1:]:
        if n.start - moments[-1] > CHORD_MERGE_SEC:
            moments.append(n.start)
    moments_arr = np.array(moments)

    for n in notes:
        # Find the first chord-moment strictly later than this note's start
        later = moments_arr[moments_arr > n.start + CHORD_MERGE_SEC]
        if len(later) == 0:
            # Last chord-moment: let it ring out
            new_end = n.start + LEGATO_MAX_DUR
        else:
            next_moment = later[0]
            new_end = next_moment + LEGATO_OVERLAP
        # Don't shorten — only extend.  Respect the absolute cap and minimum.
        new_end = max(new_end, n.start + LEGATO_MIN_DUR)
        new_end = min(new_end, n.start + LEGATO_MAX_DUR)
        if new_end > n.end:
            n.end = new_end
    return notes


def add_pedal(inst, end_time):
    """Add per-chord pedal events: down at each chord-moment, lift right
    before the next one (so the pedal 'changes' on each chord change rather
    than holding everything through, which would smear).
    """
    notes = sorted(inst.notes, key=lambda n: n.start)
    moments = [notes[0].start]
    for n in notes[1:]:
        if n.start - moments[-1] > CHORD_MERGE_SEC:
            moments.append(n.start)
    # Add pedal events
    pedal = 64  # MIDI CC 64 = sustain pedal
    # Pedal down at start of piece, then per-chord change
    inst.control_changes.append(pretty_midi.ControlChange(number=pedal, value=127, time=max(0.0, moments[0] - 0.005)))
    for next_m in moments[1:]:
        # Lift just before the next chord, then drop after.  This is "rhythmic"
        # pedalling rather than full sustain.
        lift = max(0.0, next_m - PEDAL_LIFT_LEAD)
        inst.control_changes.append(pretty_midi.ControlChange(number=pedal, value=0,   time=lift))
        inst.control_changes.append(pretty_midi.ControlChange(number=pedal, value=127, time=next_m))
    # Final pedal lift after the last sustained note has had time to ring
    inst.control_changes.append(pretty_midi.ControlChange(number=pedal, value=0,
                                time=min(end_time, moments[-1] + LEGATO_MAX_DUR)))


def main():
    pm = pretty_midi.PrettyMIDI(str(SRC))
    end = pm.get_end_time()
    new_pm = pretty_midi.PrettyMIDI(initial_tempo=pm.estimate_tempo() or 72.0)
    inst = pretty_midi.Instrument(program=0)
    for src in pm.instruments:
        for n in src.notes:
            inst.notes.append(pretty_midi.Note(
                velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
    inst.notes = apply_legato(inst.notes)
    add_pedal(inst, end_time=max(end + 1.5, max(n.end for n in inst.notes)))
    new_pm.instruments.append(inst)
    new_pm.write(str(DST))

    # Report
    notes = sorted(inst.notes, key=lambda n: n.start)
    durs = np.array([n.end - n.start for n in notes])
    iois = np.diff(sorted({round(n.start, 3) for n in notes}))
    iois = iois[iois > 0]
    print(f"wrote {DST}")
    print(f"  {len(notes)} notes, {pm.get_end_time():.1f}s -> {new_pm.get_end_time():.1f}s")
    print(f"  note durations: median {np.median(durs):.2f}s, mean {durs.mean():.2f}s, max {durs.max():.2f}s")
    print(f"  IOIs: median {np.median(iois):.2f}s, max {iois.max():.2f}s")
    print(f"  pedal events: {len(inst.control_changes)}")


if __name__ == "__main__":
    main()
