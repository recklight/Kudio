"""Make the table under "Where it does not help" on the Denoising page
(docs/guide/enhancement.md and its Chinese page), and the figures in the
sentences under it.

Run it from anywhere; it imports the kudio of the checkout it sits in::

    python tools/validation/enhancement_gains.py

It needs kudio's core install and nothing else, and takes five seconds or so.
I ran it with numpy 2.0.2 and scipy 1.13.1 on Python 3.9.13, and with
numpy 2.5.5 and scipy 1.18.1 on Python 3.13.9; the two print the same.

The clip is the one the guide's examples run on: five seconds at 16 kHz, a
voice of 140 Hz from 0.5 to 2.0 s and one of 170 Hz from 2.8 to 4.5 s, with
pauses before, between and after them. White noise drawn with seed 0 is
mixed in by add_noise_snr(seed=0) at each input SNR, as the guide's first
example does at 5 dB. Every gain rule runs over MCRA, kudio's default
estimator, and the score is delta_snr_db, the SNR gained over the input.

Under the table:

1. logmmse over mcra at 5 dB on the clip, and on the two voices run back to
   back with no pause (140 Hz to 2.5 s, 170 Hz after);
2. the clip with a second of noise alone in front, at 20 dB: the six rules
   other than spectral_gate over mcra, and over initial, which takes the
   noise from the opening frames.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import kudio

SR = 16000
T = np.arange(SR * 5) / SR
SNRS = (-5, 5, 15, 20)


def voice(start, stop, f0):
    """Thirteen harmonics of f0, rising and falling 3.5 times a second, as in
    the guide."""
    span = (T >= start) & (T < stop)
    tone = sum(np.sin(2 * np.pi * f0 * k * T) / k for k in range(1, 14))
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * T)
    return np.where(span, tone * swell / 7, 0.0)


def noisy(clean, snr_db):
    hiss = np.random.default_rng(0).standard_normal(len(clean))
    return kudio.add_noise_snr(clean, hiss, snr_db=snr_db, seed=0)


def gains(clean, snr_db, noises=("mcra",)):
    """{(method, noise): delta_snr_db} for every rule over each estimator."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = kudio.compare_enhancers(noisy(clean, snr_db), SR, reference=clean,
                                       noises=list(noises), metrics=False)
    return {(r.method, r.noise): r.delta_snr_db for r in rows}


def signed(value):
    """+7.5 and -8.2, to one decimal as the guide gives them."""
    return f"{value:+.1f}"


def main():
    print(f"kudio {kudio.__version__} from {Path(kudio.__file__).parent}; "
          f"numpy {np.__version__}")
    clean = (voice(0.5, 2.0, 140) + voice(2.8, 4.5, 170)).astype(np.float32)

    print()
    print("| Input SNR | Best rule | Worst of the other six | `spectral_gate` |")
    print("|---|---|---|---|")
    for snr_db in SNRS:
        got = {m: g for (m, _), g in gains(clean, snr_db).items()}
        gate = got.pop("spectral_gate")
        print(f"| {snr_db} dB | {signed(max(got.values()))} "
              f"| {signed(min(got.values()))} | {signed(gate)} |")

    steady = (voice(0.0, 2.5, 140) + voice(2.5, 5.0, 170)).astype(np.float32)
    with_pauses = gains(clean, 5)[("logmmse", "mcra")]
    without = gains(steady, 5)[("logmmse", "mcra")]
    print()
    print(f"logmmse over mcra at 5 dB: {signed(with_pauses)} dB with the pauses, "
          f"{signed(without)} dB with the voices back to back")

    lead = np.concatenate([np.zeros(SR, np.float32), clean])
    got = gains(lead, 20, noises=("mcra", "initial"))
    print("a second of noise alone in front, 20 dB, the six rules but spectral_gate:")
    for noise in ("mcra", "initial"):
        six = [g for (m, n), g in got.items() if n == noise and m != "spectral_gate"]
        print(f"  over {noise:8} {signed(min(six))} to {signed(max(six))} dB")


if __name__ == "__main__":
    from _exit import run
    run(main)
