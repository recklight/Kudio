# -*- coding: utf-8 -*-
"""Rooms: a synthetic one whose answer is known, and the measurement that has
to recover it."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import kudio
from kudio.exceptions import FeatureError

from conftest import SR, make_speech


# -------------------------------------------------------------- round trips

@pytest.mark.parametrize("want", [0.2, 0.3, 0.5, 0.8, 1.2, 2.0])
def test_the_reverberation_time_asked_for_is_the_one_measured(want):
    """The point of a synthetic room: the answer is known before the
    measurement runs, so the measurement can be wrong and be caught."""
    room = kudio.rt60(kudio.rir(SR, rt60=want, seed=0), SR)

    assert room.t30 == pytest.approx(want, rel=0.05)
    assert room.t20 == pytest.approx(want, rel=0.06)
    assert room.seconds == room.t30
    assert room.reliable()
    assert room.fit > 0.99


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 48000])
def test_the_rate_does_not_change_the_room(sr):
    """Reverberation is a property of the room, not of the sampling."""
    room = kudio.rt60(kudio.rir(sr, rt60=0.6, seed=1), sr)
    assert room.t30 == pytest.approx(0.6, rel=0.06)


@pytest.mark.parametrize("want", [-6.0, -3.0, 0.0, 3.0, 6.0, 12.0, 20.0])
def test_the_direct_to_reverberant_ratio_round_trips(want):
    """`drr_db` is solved for against the same window the measurement uses;
    a knob whose number does not come back out is not a knob."""
    room = kudio.rt60(kudio.rir(SR, rt60=0.5, drr_db=want, seed=0), SR)
    assert room.drr == pytest.approx(want, abs=0.1)


def test_a_closer_microphone_is_a_clearer_one():
    far = kudio.rt60(kudio.rir(SR, rt60=0.6, drr_db=-3.0, seed=2), SR)
    near = kudio.rt60(kudio.rir(SR, rt60=0.6, drr_db=15.0, seed=2), SR)

    assert near.c50 > far.c50
    assert near.c80 > far.c80
    assert near.drr > far.drr
    # the tail itself is a property of the room, not of where you stood
    assert near.t30 == pytest.approx(far.t30, rel=0.05)


def test_the_same_seed_is_the_same_room():
    a = kudio.rir(SR, rt60=0.5, seed=7)
    b = kudio.rir(SR, rt60=0.5, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, kudio.rir(SR, rt60=0.5, seed=8))


# ------------------------------------------------------ the measurement side

def test_the_decay_curve_starts_at_zero_and_falls():
    curve = kudio.schroeder_curve(kudio.rir(SR, rt60=0.5, seed=0))
    assert curve[0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(curve) <= 1e-9), "backward integration cannot rise"
    assert curve[-1] < -40


def test_a_longer_tail_measures_longer():
    short = kudio.rt60(kudio.rir(SR, rt60=0.3, seed=0), SR)
    long = kudio.rt60(kudio.rir(SR, rt60=1.2, seed=0), SR)
    assert long.t30 > short.t30 * 3


def test_a_truncated_impulse_response_is_flagged_not_believed():
    """Backward integration normalises to the energy it was given, so a
    truncated tail still plunges 35 dB -- and reports a T30 that is whatever
    the truncation made it. Cutting a 1 s room to 50 ms reads 0.19 s."""
    ir = kudio.rir(SR, rt60=1.0, seed=0)[:int(0.05 * SR)]
    room = kudio.rt60(ir, SR)

    assert np.isfinite(room.t30)                  # a number comes back
    assert room.t30 < 0.5                         # and it is badly wrong
    assert not room.reliable()                    # which is what has to show


@pytest.mark.parametrize("label,signal", [
    ("speech", make_speech()),
    ("noise", (np.random.default_rng(0)
               .standard_normal(SR * 3)).astype(np.float32)),
])
def test_something_that_is_not_an_impulse_response_is_not_believed(label, signal):
    """Backward integration makes *any* signal decay, and over a long clip
    that decay can fit a straight line well: the speech fixture reaches
    R² 0.94 and claims a 3.9 second room. What gives it away is EDT and T30
    disagreeing by a factor of eleven."""
    room = kudio.rt60(signal, SR)
    assert not room.reliable(), f"{label}: fit {room.fit:.3f}, "                                 f"edt/t30 {room.edt / room.t30:.2f}"


def test_the_straightness_alone_is_not_enough():
    """Stated as its own test: an R² threshold by itself passes the speech
    fixture."""
    room = kudio.rt60(make_speech(), SR)
    assert room.fit > 0.9, "the line really does fit"
    assert room.edt / room.t30 > 5, "and the two spans really do disagree"
    assert not room.reliable()


def test_the_summary_is_plain_numbers():
    room = kudio.rt60(kudio.rir(SR, rt60=0.5, seed=0), SR)
    summary = room.summary()
    assert set(summary) == {'t20', 't30', 'edt', 'c50', 'c80', 'drr', 'fit', 'tail_db'}
    assert summary['t30'] == room.t30


def test_a_reliable_room_prints_without_a_warning():
    room = kudio.rt60(kudio.rir(SR, rt60=0.5, seed=0), SR)
    assert "T30" in str(room) and "C50" in str(room) and "DRR" in str(room)
    assert "⚠" not in str(room)


# ------------------------------------------------------------- applying one

def test_a_room_smears_the_signal_across_the_silence_after_it():
    """The whole difference from additive noise: nothing was added, and yet
    there is now sound where there was none."""
    dry = np.concatenate([make_speech(seconds=6.0),
                          np.zeros(SR, dtype=np.float32)])
    wet = kudio.apply_rir(dry, kudio.rir(SR, rt60=0.8, seed=0),
                          normalise=False)

    quiet = slice(int(6.05 * SR), int(6.5 * SR))
    assert np.max(np.abs(dry[quiet])) == 0.0
    assert np.max(np.abs(wet[quiet])) > 1e-3


def test_the_length_is_kept_by_default():
    dry = make_speech()
    assert len(kudio.apply_rir(dry, kudio.rir(SR, rt60=0.5, seed=0))) == len(dry)

    longer = kudio.apply_rir(dry, kudio.rir(SR, rt60=0.5, seed=0), trim=False)
    assert len(longer) > len(dry)


def test_the_level_is_kept_by_default():
    """A room has a gain, and an augmentation that also changes the level is
    measuring two things at once."""
    dry = make_speech()
    wet = kudio.apply_rir(dry, kudio.rir(SR, rt60=0.5, drr_db=12.0, seed=0))
    assert np.max(np.abs(wet)) == pytest.approx(np.max(np.abs(dry)), rel=1e-5)


def test_a_dry_room_leaves_the_signal_almost_alone():
    """An impulse response that is a single spike is not a room."""
    dry = make_speech()
    spike = np.zeros(128, dtype=np.float32)
    spike[0] = 1.0
    assert np.allclose(kudio.apply_rir(dry, spike), dry, atol=1e-5)


def test_reverberation_is_what_the_denoiser_cannot_touch():
    """Worth stating once: `spectral_enhance` estimates an additive noise
    spectrum, and a room does not add one."""
    dry = make_speech()
    wet = kudio.apply_rir(dry, kudio.rir(SR, rt60=0.8, seed=0))
    cleaned = kudio.spectral_enhance(wet, SR, method="logmmse")

    a, b = kudio.align(dry, wet, SR, min_correlation=0.0)
    before = kudio.si_sdr(a, b)
    a, b = kudio.align(dry, cleaned, SR, min_correlation=0.0)
    assert kudio.si_sdr(a, b) < before + 3.0, "denoising should not fix a room"


# ------------------------------------------------------------ refused input

@pytest.mark.parametrize("kwargs", [{"rt60": 0.0}, {"rt60": -1.0}])
def test_an_impossible_room_is_refused(kwargs):
    with pytest.raises(FeatureError, match="rt60"):
        kudio.rir(SR, **kwargs)


@pytest.mark.parametrize("seconds, samples", [(0.00001, 0), (0.0025, 40), (0.00256, 41)])
def test_a_room_too_short_to_hold_its_own_tail_is_refused(seconds, samples):
    """2.5 ms or less was said to be a drr_db below what the tail carries,
    some 210 dB of it."""
    with pytest.raises(FeatureError) as caught:
        kudio.rir(SR, rt60=0.5, seconds=seconds)
    assert str(caught.value) == (f"rir(): seconds={seconds:g} is {samples} samples at 16000 "
                                 f"Hz, and nothing of it lies past the direct sound's "
                                 f"first 2.5 ms; it takes at least 0.002625 s (42 samples)")
    with pytest.raises(FeatureError, match=r"^rir\(\): rt60=0\.001 makes it 1\.5 times "
                                           r"that, 0\.0015 s, 24 samples .* raise rt60"):
        kudio.rir(SR, rt60=0.001)
    assert kudio.rir(SR, rt60=0.5, seconds=0.002625, drr_db=20.0, seed=0).size == 42


@pytest.mark.parametrize("seconds", [0.0027, 0.003, 0.004])
def test_a_response_too_short_for_its_drr_says_seconds_is_too_short(seconds):
    """Just past the shortest length, the refusal blamed drr_db and advised a
    longer rt60."""
    with pytest.raises(FeatureError, match=rf"^rir\(\): seconds={seconds:g} is too short "
                                           r"for drr_db=0 at rt60=0\.5: .* it takes "
                                           r"about [\d.e-]+ s$"):
        kudio.rir(SR, rt60=0.5, seconds=seconds, seed=0)
    assert kudio.rir(SR, rt60=0.5, seconds=0.02, seed=0).size == 320


def test_a_room_longer_than_there_is_a_use_for_is_refused(monkeypatch):
    """The rate comes from a file's header, and a damaged one says any: 3 to 71 GB."""
    with pytest.raises(FeatureError) as caught:
        kudio.rir(2 ** 31 - 1)
    assert str(caught.value) == (
        "rir(): rt60=0.5 makes it 1.5 times that, 0.75 s, 1610612735 samples at 2147483647 "
        "Hz, and it makes 33554432 at the most. If the rate is right, lower rt60 or pass a "
        "shorter seconds=")
    with pytest.raises(FeatureError, match=r"^rir\(\): seconds=3000 is 48000000 samples at 16000 "
                                           r"Hz, .* right, pass a shorter seconds=$"):
        kudio.rir(SR, seconds=3000)
    with pytest.raises(FeatureError, match=r"^rir\(\): rt60=1e\+308 makes it "):
        kudio.rir(SR, rt60=1e308)
    monkeypatch.setattr("kudio.core.room._MOST_SAMPLES", 8000)
    assert kudio.rir(SR, seconds=0.5, seed=0).size == 8000
    with pytest.raises(FeatureError, match=" is 8001 samples "):
        kudio.rir(SR, seconds=8001 / SR, seed=0)


def test_a_drr_the_tail_cannot_reach_is_refused_rather_than_approximated():
    with pytest.raises(FeatureError, match="drr_db"):
        kudio.rir(SR, rt60=0.5, drr_db=-60.0, seed=0)


def test_what_rounds_to_zero_is_printed_as_plus_zero(tmp_path, capsys):
    """Seed 0 measures a DRR of a hair under 0 dB, which printed as -0.0."""
    from kudio.cli import main
    ir = kudio.rir(SR, rt60=0.6, seed=0)
    said = str(kudio.rt60(ir, SR))
    assert "DRR +0.0 dB" in said and "-0.0" not in said
    path = tmp_path / "room.wav"
    kudio.save_wave(path, ir, SR, subtype="FLOAT")
    main(["room", str(path)])
    out = capsys.readouterr().out
    assert "-0.0" not in out and "DRR            +0.00 dB" in out


@pytest.mark.parametrize("drr", [40.0, 60.0])
def test_a_direct_sound_too_strong_to_fit_says_so(drr):
    """At 40 or 60 dB the decay falls 40 dB right after the direct sound,
    and it was said never to fall 35 dB."""
    said = str(kudio.rt60(kudio.rir(SR, rt60=0.5, drr_db=drr, seed=0), SR))
    assert "the direct sound holds so much of the energy" in said, said
    assert "never" not in said


@pytest.mark.parametrize("drr", [0.0, 3.0, 6.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_band_is_measured_as_the_docstring_says(drr, seed):
    """band_filter's zero phase over a response that starts on its peak put
    a mirror image of that peak back in: an EDT of 0.005 s and 10 dB more
    DRR in the 1 kHz octave of a 0.6 s room."""
    ir = kudio.rir(SR, rt60=0.6, drr_db=drr, seed=seed)
    band = kudio.rt60(ir, SR, band=(707, 1414))
    assert band.drr == pytest.approx(drr, abs=2.0)
    assert band.t30 == pytest.approx(0.6, rel=0.05)
    assert band.edt > 0.5 * band.t30


def test_a_band_that_is_not_one_is_refused():
    ir = kudio.rir(SR, rt60=0.3, seed=0)
    with pytest.raises(FeatureError, match=r"^rt60\(\): band is a \(low, high\) pair"):
        kudio.rt60(ir, SR, band=1000)
    with pytest.raises(FeatureError, match=r"^rt60\(\): bandpass needs 0 < low < high"):
        kudio.rt60(ir, SR, band=(2000, 1000))


def test_a_drr_rt60_does_not_read_back_is_said_with_what_it_reads():
    """8 kHz, 0.1 s, -6 dB: the largest sample was the 24th, and rt60 read
    -0.68 dB where the docstring said exactly -6."""
    import warnings
    with pytest.warns(UserWarning) as caught:
        ir = kudio.rir(8000, rt60=0.1, drr_db=-6.0, seed=1)
    read = kudio.rt60(ir, 8000).drr
    assert abs(read + 6.0) > 0.5
    assert [str(w.message) for w in caught] == [
        f"rir(): a sample of the tail is at least as large as the direct sound, so rt60() "
        f"takes the DRR around it and reads {read:.2f} dB, not the -6 dB asked for; a "
        f"higher drr_db or a longer rt60 keeps the direct sound the largest"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for drr in (-3.0, 0.0, 6.0):
            room = kudio.rt60(kudio.rir(16000, rt60=0.5, drr_db=drr, seed=0), 16000)
            assert room.drr == pytest.approx(drr, abs=0.05)


def test_bad_rates_are_refused():
    with pytest.raises(FeatureError, match="positive sample rate"):
        kudio.rir(0, rt60=0.5)
    with pytest.raises(FeatureError, match="positive sample rate"):
        kudio.rt60(kudio.rir(SR, rt60=0.5, seed=0), 0)


def test_measuring_nothing_is_refused():
    with pytest.raises(FeatureError, match="impulse response"):
        kudio.rt60(np.zeros(1, dtype=np.float32), SR)
    with pytest.raises(FeatureError, match="impulse response"):
        kudio.apply_rir(make_speech(), np.zeros(0, dtype=np.float32))


@pytest.mark.parametrize("normalise", [True, False])
def test_an_impulse_response_of_zeros_is_refused(normalise):
    """It came back as digital silence, with nothing said, while rt60 refuses
    the same response."""
    with pytest.raises(FeatureError, match=r"^apply_rir\(\): the impulse response is "
                                           r"all zeros"):
        kudio.apply_rir(make_speech(), np.zeros(800), normalise=normalise)


# -- rt60(band=): C50 and C80 from the onset, the DRR of the whole band's direct sound

def _octaves(sr=16000, rt=0.6, drr=0.0, seeds=8):
    """Each octave's C50, C80 and DRR minus the whole band's, the mean of
    *seeds* rooms whose tail is white."""
    centres = (125, 250, 500, 1000, 2000, 4000)
    off = {c: np.zeros(3) for c in centres}
    for seed in range(seeds):
        ir = kudio.rir(sr, rt60=rt, drr_db=drr, seed=seed)
        whole = kudio.rt60(ir, sr)
        for c in centres:
            room = kudio.rt60(ir, sr, band=(c / np.sqrt(2), c * np.sqrt(2)))
            off[c] += np.array([room.c50 - whole.c50, room.c80 - whole.c80,
                                room.drr - whole.drr]) / seeds
    return off


@pytest.mark.parametrize("drr", [0.0, 6.0])
def test_an_octave_of_a_white_tail_measures_as_the_whole_band(drr):
    """C50 and C80 were taken from the peak of the filtered response, which
    lies inside the direct sound a band-pass spreads out: 1.7 dB low in the
    1 kHz octave. The DRR took 2.5 ms around that peak, and the 125 Hz
    octave's came out 5.7 dB low. The docstring gives the rest."""
    off = _octaves(drr=drr)
    for c in (1000, 2000, 4000):
        assert abs(off[c][0]) < 1.0 and abs(off[c][1]) < 1.0, (c, off[c])
    for c in (250, 500):
        assert -2.1 < off[c][0] < 0.5, (c, off[c])
    assert -4.0 < off[125][0] < 0.0, off[125]
    for c, (_, _, drr_off) in off.items():
        assert abs(drr_off) < 2.0, (c, drr_off)


def test_the_whole_band_is_measured_as_before():
    """There the onset is the peak, and nothing changed."""
    room = kudio.rt60(kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0), 16000)
    assert str(room) == "T30 0.60 s (EDT 0.55 s)  ·  C50 +11.7 dB  ·  DRR +6.0 dB  ·  fit 1.000"


@pytest.mark.parametrize("drr", [0.0, 6.0])
@pytest.mark.parametrize("rt", [0.3, 0.6, 1.0, 2.0])
def test_a_response_cut_off_while_it_rings_is_not_reliable(rt, drr):
    """Cut at 0.3 of its T60 a 1 s room measured 0.704 s with a fit of 0.95,
    and reliable() said True; 16 of 24 cuts were over 10 % short."""
    import warnings
    ir = kudio.rir(SR, rt60=rt, drr_db=drr, seed=0)
    for frac in (0.3, 0.4, 0.5, 0.6):
        with pytest.warns(UserWarning, match=r"^rt60\(\): the response stops \d+ dB into its "
                                             r"decay by the T30 line, short of the 45 dB"):
            room = kudio.rt60(ir[:int(frac * rt * SR)], SR)
        assert room.tail_db < 45 and not room.reliable(), frac
        assert str(room).endswith("dB into its decay, so T30 is short")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for cut in (ir[:int(0.8 * rt * SR)], ir):
            room = kudio.rt60(cut, SR)
            assert room.tail_db >= 45 and room.reliable()


def test_clarity_counts_from_the_onset_where_it_comes_before_the_peak():
    """ISO 3382-1's t = 0 is the direct sound's arrival. Of a response whose
    direct sound is half a reflection 30 ms after it, C50 and C80 run from the
    direct sound, the onset, not from the reflection, the peak."""
    rng = np.random.default_rng(0)
    t = np.arange(int(0.6 * SR)) / SR
    ir = 0.05 * rng.standard_normal(t.size) * np.exp(-6.9 * t / 0.4)
    ir[0], ir[int(0.030 * SR)] = 0.5, 1.0
    room = kudio.rt60(ir, SR)
    for got, ms in ((room.c50, 50), (room.c80, 80)):
        edge = int(round(ms / 1000 * SR)) + 1
        assert got == pytest.approx(10 * np.log10(np.sum(ir[:edge] ** 2) / np.sum(ir[edge:] ** 2)),
                                    abs=1e-12)
        peak = int(0.030 * SR)
        from_peak = 10 * np.log10(np.sum(ir[peak:peak + edge] ** 2)
                                  / np.sum(ir[peak + edge:] ** 2))
        assert abs(got - from_peak) > 1, (ms, got, from_peak)


def test_the_summary_says_how_far_the_decay_got():
    """A CSV row of summary() could not tell a response cut short from a whole
    one: tail_db was not in it."""
    ir = kudio.rir(SR, rt60=1.0, seed=0)
    whole = kudio.rt60(ir, SR)
    with pytest.warns(UserWarning):
        cut = kudio.rt60(ir[:int(0.3 * SR)], SR)
    for room in (whole, cut):
        assert room.summary()["tail_db"] == room.tail_db
    assert whole.summary()["tail_db"] >= 45 > cut.summary()["tail_db"]


def test_a_response_sunk_in_a_noise_floor_has_a_low_tail_and_a_crooked_fit():
    """What the docstring of tail_db says of it: under MIN_TAIL_DB, a whole
    response over a noise floor as well as one cut short, told apart by the
    fit."""
    tails, fits = [], []
    for rt60 in (0.3, 0.4, 0.6, 1.0):
        for seed in range(4):
            ir = kudio.rir(SR, rt60=rt60, drr_db=3.0, seed=seed)
            padded = np.r_[ir, np.zeros(SR // 2)]
            for floor_db in (-60, -50, -40):
                noise = np.random.default_rng(1).standard_normal(len(padded))
                x = padded + 10 ** (floor_db / 20) * np.max(np.abs(ir)) * noise
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    room = kudio.rt60(x, SR)
                tails.append(room.tail_db)
                fits.append(room.fit)
                assert not room.reliable()
    assert 17.5 < min(tails) and max(tails) < 23.0 < kudio.MIN_TAIL_DB
    assert 0.76 <= min(fits) and max(fits) < 0.9


def test_reliable_refuses_a_bound_under_one():
    room = kudio.rt60(kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0), 16000)
    for bad in (0, 0.5, -1, float("nan"), "2"):
        with pytest.raises(FeatureError, match=r"^Reverberation\.reliable\(\): edt_ratio is a "):
            room.reliable(edt_ratio=bad)
    assert room.reliable(edt_ratio=1.5)


def test_a_loud_clip_in_a_loud_response_is_said_too_loud_and_never_nan():
    """Each finite and each taken alone, the two at 1e155 multiplied past
    float64 and all 32000 samples came back NaN, numpy's overflow warning the
    only word; the check on the room's peak compared a NaN and let it by."""
    y = make_speech().astype(np.float64)
    ir = kudio.rir(SR, rt60=0.3, seed=0).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FeatureError, match=r"^apply_rir\(\): the samples in the room go as "
                                               r"high as \S+, and float32, which it gives back, "
                                               r"holds 3\.4e\+38 at most"):
            kudio.apply_rir(y * 1e155, ir * 1e155)
        with pytest.raises(FeatureError, match=r"^apply_rir\(\): the audio and the response go "
                                               r"as high as \S+ and \S+, and the clip in the room "
                                               r"is past what float64 holds"):
            kudio.apply_rir(y * 1e155, ir * 1e155, normalise=False)
        quiet = kudio.apply_rir(y * 1e-3, ir * 1e300)
    assert np.allclose(quiet, kudio.apply_rir(y * 1e-3, ir), rtol=1e-5, atol=1e-9)
