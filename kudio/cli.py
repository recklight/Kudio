# -*- coding: utf-8 -*-
"""``kudio`` command line: quick audio utilities.

    kudio devices                       # list input/output audio devices
    kudio info  file.wav                # duration / sr / channels / peak
    kudio report file.wav               # reference-free health check
    kudio repeats recordings/           # samples that are there twice
    kudio loudness file.wav             # integrated, range, true peak
    kudio loudness file.wav --target -23   # exit 1 if it misses EBU R 128
    kudio normalize in.wav out.wav --lufs -23
    kudio vad   file.wav                # where the speech is
    kudio pitch file.wav                # f0 contour summary (pYIN)
    kudio align ref.wav deg.wav         # how far apart are these two?
    kudio score enhanced/ --reference clean/   # a test set, and its table
    kudio room ir.wav                   # T30 / EDT / C50 / DRR of a room
    kudio room --make room.wav --rt60 0.6   # ...or synthesise one
    kudio channel in.wav out.wav --telephone   # what the line did to it
    kudio channel in.wav out.wav --loss 0.05 --burst 6   # ...a bad link
    kudio enhance in.wav out.wav --method logmmse --noise mcra
    kudio compare in.wav --reference clean.wav   # rank every method
    kudio convert in.wav out.wav --rate 16000 --subtype PCM_16
    kudio convert in_dir out_dir --rate 16000 --recursive
    kudio synth  --clean C --noise N --out O --snr -5 0 5
    kudio synth  ... --rt60 0.3 0.6    # ...in rooms, too
    kudio synth  ... --channel telephone --targets
    kudio trim  in.wav out.wav --top-db 30
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
import warnings
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Optional, Sequence

from kudio import _textfile
from kudio._paths import EMPTY, empty
from kudio._samples import layout_known
from kudio.exceptions import KudioError

log = logging.getLogger("kudio.cli")

#: the options that name a file or folder, and room's optional file, by
#: command. Given as '' they are refused before the command runs: each is read
#: as `if args.write_to:`, so '' would pass for an option left out, and synth
#: would make --out the folder "mixed" and empty it. A file or folder that has
#: to be given is refused by the call it goes to, but for the folder of repeats:
#: Path('') is the one the shell is in.
_PATH_OPTIONS = {
    "repeats": ("folder",),
    "compare": ("reference", "write_to"),
    "vad": ("split_to",),
    "pitch": ("labels",),
    "align": ("write_to",),
    "score": ("reference", "baseline", "groups", "per_item", "bib"),
    "room": ("file", "make", "apply"),
    "synth": ("clean", "noise", "out", "manifest"),
}


class _Version(argparse.Action):
    """``--version``: kudio's, then a line on kudio-fast. Worked out when it is
    asked for, not when the parser is built: it imports kudio-fast."""

    def __call__(self, parser, namespace, values, option_string=None):
        from kudio._version import __version__
        print(f"kudio {__version__}")
        print(_fast_line())
        parser.exit()


def _fast_line() -> str:
    """``kudio-fast 0.2.0 (auto)``, or why it is not used:
    ``kudio-fast not used: not installed (auto)``. For one that does not
    import, what stopped it follows: --version is answered before the log is
    set up, so the warning that names it goes nowhere."""
    from kudio import _fast
    try:
        info = _fast.fast_info()
    except ValueError as e:                 # a KUDIO_FAST kudio does not know
        return f"kudio-fast: {e}"
    version = f" {info['version']}" if info['version'] else ""
    unused = f" not used: {info['reason']}" if info['reason'] else ""
    line = f"kudio-fast{version}{unused} ({info['mode']})"
    if info['reason'] == 'does not import':
        line += f"; {_fast._missing[1]}"
    return line


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kudio",
        description="kudio's command line, for the jobs that need no script. "
                    "`kudio COMMAND --help` lists a command's options and says "
                    "when it exits 1; exit 2 is an error, and 130 a stop with Ctrl+C")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="DEBUG logging, and the traceback above the one-line "
                        "error; it goes before the command")
    p.add_argument("--version", action=_Version, nargs=0, default=argparse.SUPPRESS,
                   help="kudio's version, and kudio-fast's with whether it is used")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="every audio device with its index, host API "
                                   "and channels; the index is what device= takes "
                                   "(needs kudio[audio])")

    s_info = sub.add_parser("info", help="the header of a file, and its peak")
    s_info.add_argument("file")

    s_report = sub.add_parser(
        "report",
        help="reference-free health check (clipping, level, bandwidth) of each "
             "channel, and where one stops at a value; exits 1 when it has any "
             "finding, so it works in a shell test, and a gap alone is none")
    s_report.add_argument("file")

    s_rep = sub.add_parser(
        "repeats",
        help="the passages that are in the files of a folder twice, sample for "
             "sample (kudio.find_repeats); exits 1 when there is one")
    s_rep.add_argument("folder", help="searched with the folders in it, for every "
                                      "format soundfile reads")
    s_rep.add_argument("--min-seconds", type=float, default=0.5,
                       help="the shortest passage to tell (default: 0.5)")

    s_loud = sub.add_parser(
        "loudness", help="integrated loudness in LUFS (BS.1770), plus range, "
                         "true peak and where the level moved; the channels "
                         "are kept")
    s_loud.add_argument("file")
    s_loud.add_argument("--over-time", action="store_true",
                        help="print the curve too, one line per 100 ms")
    s_loud.add_argument("--momentary", action="store_true",
                        help="use the 400 ms window rather than the 3 s one")
    s_loud.add_argument("--target", type=float, default=None,
                        help="a delivery target in LUFS, e.g. -23 (EBU R 128); "
                             "exits 1 when the file misses it by over 1 LU, or "
                             "never rises above the -70 LUFS gate")

    s_norm = sub.add_parser("normalize", help="bring a file to a loudness or a peak; "
                                              "the channels are kept")
    s_norm.add_argument("src")
    s_norm.add_argument("dst")
    target = s_norm.add_mutually_exclusive_group()
    target.add_argument("--lufs", type=float, default=None,
                        help="loudness target, e.g. -23 (EBU R 128)")
    target.add_argument("--peak", type=float, default=None,
                        help="peak target above 0 and at most 1, e.g. 0.99")
    s_norm.add_argument("--subtype", default=None,
                        help="PCM_16 where the format holds it, else the format's own")

    s_enh = sub.add_parser("enhance", help="denoise a file, or a folder with --recursive "
                                           "(kudio.spectral_enhance)")
    s_enh.add_argument("src")
    s_enh.add_argument("dst")
    s_enh.add_argument("--method", default="logmmse",
                       help="specsub, multiband, wiener, mmse_stsa, logmmse (the "
                            "default), omlsa or spectral_gate")
    s_enh.add_argument("--noise", default="mcra",
                       help="the noise estimator: mcra (the default), quantile, "
                            "initial or minimum")
    s_enh.add_argument("--n-fft", type=int, default=512,
                       help="frame length in samples (default 512)")
    s_enh.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                       help="method parameter, repeatable (e.g. --set q=0.4)")
    s_enh.add_argument("--recursive", action="store_true",
                       help="treat src/dst as folders (kudio.enhance_folder); "
                            "exits 1 when a file failed")
    s_enh.add_argument("--jobs", type=int, default=1,
                       help="with --recursive, files denoised at once, one process each")
    s_enh.add_argument("--rate", type=int, default=None,
                       help="resample on the way in")

    s_cmp = sub.add_parser(
        "compare", help="run every enhancement method over one file and rank "
                        "them, best first with --reference; exits 1 when a "
                        "method failed")
    s_cmp.add_argument("src")
    s_cmp.add_argument("--reference", default=None,
                       help="the clean signal, if you have one")
    s_cmp.add_argument("--noise", default=None,
                       help="hold the noise estimator fixed (default: mcra)")
    s_cmp.add_argument("--noises", nargs="+", default=None,
                       help="sweep these estimators too — usually the wider "
                            "axis; 'all' expands to every one")
    s_cmp.add_argument("--methods", nargs="+", default=None,
                       help="only these methods")
    s_cmp.add_argument("--write-to", default=None,
                       help="write each method's output into this folder")
    s_cmp.add_argument("--no-metrics", action="store_true",
                       help="skip PESQ / STOI even when installed")

    s_vad = sub.add_parser("vad", help="print the speech spans found in a file, in "
                                       "seconds (exits 1 when there is no speech)")
    s_vad.add_argument("file")
    s_vad.add_argument("--threshold-db", type=float, default=8.0,
                       help="how far above the estimated noise floor a frame "
                            "must sit, in dB (default 8)")
    s_vad.add_argument("--split-to", default=None,
                       help="write each span as its own file in this folder")

    s_pitch = sub.add_parser(
        "pitch", help="summarise the f0 contour of a file (kudio.f0); "
                      "exits 1 when nothing is voiced")
    s_pitch.add_argument("file")
    s_pitch.add_argument("--fmin", type=float, default=None,
                         help="bottom of the search range in Hz (default 65)")
    s_pitch.add_argument("--fmax", type=float, default=None,
                         help="top of the search range in Hz (default 400)")
    s_pitch.add_argument("--hop", type=int, default=None,
                         help="samples between frames (default: 10 ms)")
    s_pitch.add_argument("--frame-length", type=int, default=None,
                         help="analysis window in samples (default 2048, longer "
                              "where the rate needs it)")
    s_pitch.add_argument("--segments", action="store_true",
                         help="list the voiced spans as well as the summary")
    s_pitch.add_argument("--labels", default=None,
                         help="write the voiced spans as a label track")

    s_align = sub.add_parser(
        "align", help="measure the delay between two recordings of the same "
                      "thing (kudio.find_delay); exits 1 when they do not "
                      "look like the same recording, a correlation under 0.5")
    s_align.add_argument("ref")
    s_align.add_argument("deg")
    s_align.add_argument("--max-seconds", type=float, default=None,
                         help="bound the search to this much delay either way")
    s_align.add_argument("--write-to", default=None,
                         help="write the aligned pair into this folder")
    s_align.add_argument("--metrics", action="store_true",
                         help="score deg against ref, before and after")

    s_score = sub.add_parser(
        "score", help="score a whole test set (kudio.score_dataset): every "
                      "utterance, then a table of means with confidence "
                      "intervals, the signature and the references; exits 1 "
                      "when some utterance has no score in some column")
    s_score.add_argument("deg", help="the files to score: a folder, a list of "
                                     "`id path` lines, or a .csv with id and "
                                     "path columns")
    s_score.add_argument("--reference", default=None, metavar="REF",
                         help="the clean references, in the same forms; ids "
                              "pair the files up")
    s_score.add_argument("--baseline", default=None, metavar="BASE",
                         help="a third side, the noisy inputs say, scored "
                              "against the same references; the table then "
                              "tests the difference")
    s_score.add_argument("--metrics", nargs="+", default=None, metavar="NAME",
                         help="names as kudio.score takes them, and dnsmos, "
                              "dnsmos_p808, srmr and wada_snr, which need no "
                              "reference (default: kudio.score's set, or srmr "
                              "and wada_snr without --reference)")
    s_score.add_argument("--pesq-mode", default="auto", choices=["auto", "nb", "wb"],
                         help="as mode of kudio.pesq")
    s_score.add_argument("--pesq-scale", default="lqo", choices=["lqo", "raw"],
                         help="as scale of kudio.pesq")
    s_score.add_argument("--sr", type=int, default=None,
                         help="resample every file to this rate as it is read")
    s_score.add_argument("--align", action="store_true",
                         help="line each pair up with kudio.align first")
    s_score.add_argument("--groups", default=None, metavar="FILE|REGEX",
                         help="the speaker of each utterance, for the intervals "
                              "and the test: a file of id and speaker (CSV, or "
                              "`id speaker` lines), or a regular expression "
                              "whose first group takes it from the id")
    s_score.add_argument("--jobs", type=int, default=1,
                         help="utterances scored at once, one process each")
    s_score.add_argument("--per-item", default=None, metavar="PATH",
                         help="write one row per utterance, .csv or .jsonl")
    s_score.add_argument("--format", default="markdown",
                         choices=["markdown", "latex", "json"],
                         help="how the table is printed, markdown by default")
    s_score.add_argument("--bib", default=None, metavar="PATH",
                         help="write the BibTeX for kudio and the metrics here")
    s_score.add_argument("--confidence", type=float, default=0.95,
                         help="the level of every interval (default 0.95)")
    s_score.add_argument("--resamples", type=int, default=10000,
                         help="bootstrap resamples, and sign patterns drawn")
    s_score.add_argument("--seed", type=int, default=0,
                         help="for every interval and test (default 0)")
    s_score.add_argument("--dnsmos-dir", default=None, metavar="DIR",
                         help="where the DNSMOS models are "
                              "(default: $KUDIO_DNSMOS_DIR)")

    s_room = sub.add_parser(
        "room", help="measure a room from its impulse response (ISO 3382-1's "
                     "evaluation ranges, whole band), "
                     "or synthesise one; exits 1 when the decay does not look "
                     "like an impulse response")
    s_room.add_argument("file", nargs="?", default=None,
                        help="an impulse response to measure")
    s_room.add_argument("--make", default=None, metavar="OUT.WAV",
                        help="synthesise an impulse response instead")
    s_room.add_argument("--rt60", type=float, default=0.5,
                        help="reverberation time to build, in seconds")
    s_room.add_argument("--drr", type=float, default=0.0,
                        help="direct-to-reverberant ratio to build, in dB")
    s_room.add_argument("--rate", type=int, default=16000,
                        help="sample rate to build at")
    s_room.add_argument("--seed", type=int, default=None,
                        help="makes the room it builds reproducible")
    s_room.add_argument("--apply", default=None, metavar="OUT.WAV",
                        help="treat `file` as audio, put it through a room "
                             "built from --rt60/--drr, and write it here")

    s_chan = sub.add_parser(
        "channel", help="degrade a file the way a transmission does: "
                        "companding, quantisation, packet loss")
    s_chan.add_argument("src")
    s_chan.add_argument("dst")
    s_chan.add_argument("--telephone", action="store_true",
                        help="the lot: 300-3400 Hz at 8 kHz through G.711")
    s_chan.add_argument("--codec", default=None,
                        choices=["mu_law", "a_law"],
                        help="compand without the band-limiting")
    s_chan.add_argument("--bits", type=int, default=None,
                        help="requantise linearly to this many bits")
    s_chan.add_argument("--loss", type=float, default=None,
                        help="fraction of packets to drop, e.g. 0.05")
    s_chan.add_argument("--packet-ms", type=float, default=20.0,
                        help="packet length in ms (default 20)")
    s_chan.add_argument("--burst", type=float, default=None,
                        help="lose those packets in runs of this many on "
                             "average, the way a real link does. Independent "
                             "loss (the default) already runs to 1/(1-loss)")
    s_chan.add_argument("--conceal", default="silence",
                        choices=["silence", "hold"],
                        help="what fills a lost packet: silence (the default), or "
                             "hold, which repeats the last packet that arrived")
    s_chan.add_argument("--seed", type=int, default=None,
                        help="makes the lost packets reproducible")

    s_conv = sub.add_parser("convert", help="resample or re-encode a file, or a folder "
                                            "with --recursive")
    s_conv.add_argument("src")
    s_conv.add_argument("dst")
    s_conv.add_argument("--rate", type=int, default=None,
                        help="the rate to write at, in Hz")
    s_conv.add_argument("--subtype", default=None,
                        help="PCM_16 where the format holds it, else the format's own")
    s_conv.add_argument("--recursive", action="store_true",
                        help="treat src/dst as folders (kudio.convert_folder); "
                             "exits 1 when a file failed")
    s_conv.add_argument("--lufs", type=float, default=None,
                        help="also loudness-normalise")
    s_conv.add_argument("--trim-db", type=float, default=None,
                        help="also trim the silence off both ends, this many "
                             "dB under the loudest frame")

    s_syn = sub.add_parser("synth", help="a noisy corpus from a clean folder and a "
                                         "noise folder (kudio.Synthesizer)")
    s_syn.add_argument("--clean", required=True,
                       help="the clean speech: a folder, a .wav file or a .txt "
                            "list of paths")
    s_syn.add_argument("--noise", required=True,
                       help="the noises, in the same forms")
    s_syn.add_argument("--out", required=True,
                       help="the output folder, emptied first")
    s_syn.add_argument("--snr", type=float, nargs="+", default=[-5, 0, 5],
                       help="SNRs in dB (default -5 0 5)")
    s_syn.add_argument("--mode", default="inc", choices=["inc", "reg"],
                       help="inc: every clean file with every noise at every "
                            "SNR (the default); reg: one output per clean file")
    s_syn.add_argument("--seed", type=int, default=None,
                       help="base seed; the seed used is printed either way, so "
                            "the corpus can be rebuilt")
    s_syn.add_argument("--rt60", type=float, nargs="+", default=None,
                       help="reverberate the speech in rooms of these "
                            "reverberation times, in seconds. Another axis: "
                            "the output count multiplies by it in either mode")
    s_syn.add_argument("--drr", type=float, default=0.0,
                       help="direct-to-reverberant ratio for those rooms, in "
                            "dB (default 0, about a metre or two away)")
    s_syn.add_argument("--channel", default=None,
                       help="send every mixture down a link: telephone, "
                            "telephone_a, voip, mu_law, a_law or none. "
                            "Constant for the run, not an axis "
                            "-- a corpus is recorded over a phone line or it "
                            "is not")
    s_syn.add_argument("--channel-loss", type=float, default=None,
                       help="override that link's packet loss, e.g. 0.05 "
                            "(needs --channel)")
    s_syn.add_argument("--channel-burst", type=float, default=None,
                       help="...lost in runs of this many packets "
                            "(needs --channel)")
    s_syn.add_argument("--targets", action="store_true",
                       help="also write the reverberant-but-clean signal to "
                            "OUT/TARGETS, for training that should remove the "
                            "noise and leave the room (needs --rt60)")
    s_syn.add_argument("--manifest", default=None, metavar="OUT.JSON",
                       help="write what came from what, rooms and link "
                            "included")

    s_trim = sub.add_parser("trim", help="cut the silence off both ends")
    s_trim.add_argument("src")
    s_trim.add_argument("dst")
    s_trim.add_argument("--top-db", type=float, default=30.0,
                        help="how far under the loudest frame a frame counts as "
                             "silent, in dB (default 30)")
    return p


def _cmd_devices(kudio) -> None:
    # one numbering for record, Recorder and the stream classes; the host API
    # tells apart the same microphone under MME, WASAPI and WDM-KS
    print("Devices — the index is device= of kudio.record, Recorder, StreamRecorder "
          "and LocalStreamReader")
    try:
        for d in kudio.list_devices():
            api = f" ({d['api']})" if d.get('api') else ""
            print(f"  [{d['index']:>2}] in={d['max_input_channels']} "
                  f"out={d['max_output_channels']} "
                  f"fs={int(d['default_samplerate'])}  {_one_line(d['name'])}{api}")
    except Exception as e:
        print(f"  unavailable: {e}")


def _one_line(name) -> str:
    """A device name on one line. Windows names a Bluetooth hands-free
    endpoint with a line break inside, which split its entry in two."""
    return " ".join(str(name).split())


#: The one handler main() puts on the kudio logger, kept so a second call --
#: the test suite makes hundreds -- does not print every line twice.
_HANDLER = logging.StreamHandler()
_HANDLER.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run one command. Exit status: 0 done, 1 a finding (a file that fails
    its check, no speech, nothing voiced, a target missed), 2 an error -- a
    file that cannot be read, an argument that is wrong, memory that runs
    out, anything else that stops it -- reported on one line rather than as
    a traceback (``-v`` shows the traceback above that line, with the same
    exit status), and 130 when it is stopped with Ctrl+C, as shells count
    it."""
    _replace_what_stdout_cannot_write()          # before --help prints
    args = build_parser().parse_args(argv)
    # kudio's loggers only: DEBUG on the root logger is that of every package
    # a command imports
    logger = logging.getLogger("kudio")
    if _HANDLER not in logger.handlers:
        logger.addHandler(_HANDLER)
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    for dest in _PATH_OPTIONS.get(args.command, ()):
        if empty(getattr(args, dest)):
            name = (dest if dest in ("file", "folder") else
                    "--" + dest.replace("_", "-"))
            return _fail(args, f"{name} {EMPTY}")

    with warnings.catch_warnings():
        if not args.verbose:
            warnings.showwarning = _show_warning
        try:
            with layout_known():                 # a command reads files
                return _run(args)
        except KeyboardInterrupt:
            print(f"kudio {args.command}: stopped", file=sys.stderr)
            return 130
        except (KudioError, ValueError, OSError) as e:
            caught, said = e, str(e)
        except MemoryError as e:
            caught = e
            said = f"out of memory{f' ({e})' if str(e) else ''}{_memory_taken(args)}"
        except Exception as e:      # noqa: BLE001 -- an error all the same, not a finding
            caught, said = e, f"{type(e).__name__}: {e}"
        if args.verbose:
            traceback.print_exception(type(caught), caught, caught.__traceback__)
        print(f"kudio {args.command}: {said}", file=sys.stderr)
        return 2


#: peak memory of a command over the size of its file as 32-bit samples, with
#: the default settings: tracemalloc on 10 minutes at 16 kHz and 2 minutes at
#: 44.1 kHz gave the same factors to within 1 (align's is per file of the two).
#: convert's is over what it writes, one channel at --rate, and is most of it
#: save_wave's: 6.5 at the file's rate, 5.5 taken up to 44.1 or 48 kHz, 6.9 a
#: mono file and 8.3 a stereo one taken from 44.1 down to 16 kHz
#: report's is over one channel, and it holds up to _HELD of the others beside it
_MEMORY_FACTOR = {"report": 15, "loudness": 10, "normalize": 10, "enhance": 29,
                  "compare": 41, "vad": 5, "pitch": 4, "align": 12, "convert": 7,
                  "trim": 8}

#: how many bytes of a file's channels ``report`` holds at a time, as 32-bit
#: samples; it reads a file with more of them again for the rest
_HELD = 2 ** 28

#: the gaps ``report`` lists of a channel; a take with a noise gate has thousands
_MOST_GAPS = 10


def _memory_taken(args) -> str:
    """What the file of a command that ran out of memory takes: its samples as
    32-bit floats, and about how much the command holds at its peak."""
    paths = [getattr(args, dest, None) for dest in ("file", "src", "ref", "deg")]
    paths = [p for p in paths if isinstance(p, str) and os.path.isfile(p)]
    if not paths:
        return ""
    try:
        from kudio import audio_info
        infos = [audio_info(p, peak=False) for p in paths]
    except Exception:           # noqa: BLE001 -- the estimate is a courtesy
        return ""
    size = sum(i.frames * i.channels * 4 for i in infos)
    what = " and ".join(f"{p} holds {i.duration:.0f} s of {i.channels} channel(s) at "
                        f"{i.sr} Hz" for p, i in zip(paths, infos))
    said = f". {what}, {_amount(size)} as 32-bit samples"
    if args.command == "convert":
        # 16 kHz taken to 44.1 kHz is 2.76 times the samples the file holds
        info = infos[0]
        rate = args.rate or info.sr
        held = round(info.frames * rate / info.sr) * 4
        if held != size:
            said += f"; at one channel and {rate} Hz, as convert writes it, {_amount(held)}"
        # before any of that it reads every channel as 32-bit samples and
        # mixes them to one beside them: 10 minutes of 44.1 kHz stereo taken
        # to 8 kHz were said to need 128 MiB and took 308
        reading = size + (size // info.channels if info.channels > 1 else 0)
        if reading > _MEMORY_FACTOR["convert"] * held:
            mixed = " and mixes its channels to one" if info.channels > 1 else ""
            return said + (f", and convert takes about {_amount(reading)} at its peak, "
                           f"while it reads the file{mixed}")
        size = held
    factor = _MEMORY_FACTOR.get(args.command)
    if args.command == "report" and infos[0].channels > 1:
        taken = factor * size // infos[0].channels + min(size, _HELD)
        return said + (f", and report, which measures one channel at a time, takes about "
                       f"{_amount(taken)} at its peak")
    if factor:
        said += (f", and {args.command} takes about {factor} times that at its peak, "
                 f"{_amount(factor * size)}")
    return said


def _amount(size: int) -> str:
    if size >= 2**30:
        return f"{size / 2**30:.1f} GiB"
    return f"{size / 2**20:.{0 if size >= 10 * 2**20 else 1}f} MiB"


def _replace_what_stdout_cannot_write() -> None:
    """Redirected to a file or a pipe on Windows, stdout writes the ANSI code
    page, cp1252 on an English system. A character outside it, a device or
    file name in Chinese say, would raise UnicodeEncodeError, a ValueError,
    and end the command with exit 2 halfway through its result; replaced, it
    comes out as '?'. A UTF-8 stream is left alone."""
    encoding = (getattr(sys.stdout, 'encoding', None) or '').lower().replace('-', '')
    if not encoding.startswith('utf8') and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')


def _show_warning(message, category, filename, lineno, file=None, line=None):
    """A warning as a sentence for whoever ran the command. Python's own form
    points into kudio's source and quotes the line under it, which tells a
    shell user nothing; ``-v`` keeps that form."""
    print(f"warning: {message}", file=sys.stderr)


def _fail(args, message: str) -> int:
    """A refusal goes to stderr, so a redirected result stays clean, after the
    command's name, as every error line is: with several commands in one log,
    a line without it said nothing of whose it was."""
    print(f"kudio {args.command}: {message}", file=sys.stderr)
    return 2


def _nothing_to_write(src: str, loaded) -> str:
    """Why no file is written, for a result with no samples in it. The
    destination may be the source itself, and an empty file put over it is the
    recording gone; convert_folder counts the same two cases as failures."""
    return (f"{src} is empty after trimming; nothing was written" if loaded.size
            else f"{src} holds no samples; nothing was written")


def _channels(kudio, path: str, info):
    """The channels of a file, one after the other."""
    import numpy as np

    together = max(1, _HELD // max(4 * info.frames, 1))
    seconds = _HELD / 8 / (4 * info.sr * info.channels)       # blocks of 32 MB
    for first in range(0, info.channels, together):
        held = [[] for _ in range(first, min(first + together, info.channels))]
        # what there is to say of the file was said the first time through
        with warnings.catch_warnings() if first else nullcontext():
            if first:
                warnings.simplefilter("ignore")
            for block in kudio.file_blocks(path, seconds=seconds):
                own = block.own.reshape(-1, info.channels)
                for i in range(len(held)):
                    held[i].append(own[:, first + i].copy())
        block = own = None                          # neither is needed while they are measured
        while held:
            yield np.concatenate(held.pop(0) or [np.zeros(0, np.float32)])


def _cmd_report(kudio, args) -> int:
    """``kudio report``. Each channel is measured on its own: in the mean of two,
    one that clips is a loud one that does not."""
    if os.path.isfile(args.file):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")         # file_blocks says it of the file as well
            info = kudio.audio_info(args.file, peak=False)
        sr, channels, each = info.sr, info.channels, _channels(kudio, args.file, info)
    else:
        # what comes out of a pipe can be read once; a folder and no file at all are refused
        whole, sr = kudio.file_load(args.file, sr=None, mono=False)
        channels = 1 if whole.ndim == 1 else whole.shape[1]
        each = [whole] if channels == 1 else (whole[:, i].copy() for i in range(channels))
    found = clean = 0
    for number, y in enumerate(each, 1):
        with warnings.catch_warnings():
            # the report lists the samples that are not finite itself, first
            warnings.filterwarnings("ignore", message=r"audio_report\(\): \d+ of the")
            report = kudio.audio_report(y, sr)
        problems = report.problems()
        found += bool(problems)
        gaps = ()
        if report.peak_dbfs > float("-inf"):        # nan with samples that are not finite
            # 16 samples are the fewest find_gaps takes, and more than 50 ms under 320 Hz
            with suppress(kudio.FeatureError):      # a sample of 1e20 is past what it squares
                gaps = kudio.find_gaps(y, sr, min_seconds=max(0.05, 16 / sr)).spans
        lines = [f"gap {gap.start:.3f}-{gap.end:.3f} s, held at {gap.value:.6g}"
                 for gap in gaps[:_MOST_GAPS]]
        if len(gaps) > _MOST_GAPS:
            rest = gaps[_MOST_GAPS:]
            lines.append(f"and {len(rest)} more, "
                         f"{sum(gap.end - gap.start for gap in rest):.3f} s of them")
        if channels > 1:
            if number == 1:
                print(f"{report.duration:.2f}s @ {sr} Hz · {channels} channels")
            if problems or lines or channels == 2:
                print(f"channel {number}: {str(report).split(' · ', 1)[1]}")
                for line in [f"· {problem}" for problem in problems] + lines:
                    print(f"  {line}")
            else:
                clean += 1
            continue
        print(report)
        if not problems:
            print("\nNothing wrong that a measurement can see.")
        else:
            print()
            for problem in problems:
                print(f"· {problem}")
        if lines:
            print("\n" + "\n".join(lines))
    if clean:
        print(f"{clean} channel{'s' if clean > 1 else ''} with nothing found")
    if channels == 2 and not found:
        print("\nNothing wrong that a measurement can see.")
    # a technically clean recording is not the same as one that sounds
    # good; say so rather than let the empty list read as a verdict
    print("\n(This is a technical check. A perceptual score with no "
          "reference needs a trained model — see kudio.dnsmos.)")
    return 1 if found else 0


def _cmd_repeats(kudio, args) -> int:
    """``kudio repeats``, a line for each passage."""
    from kudio._progress import tqdm
    from kudio.core.dataset_score import _audio_suffixes

    folder, suffixes = Path(args.folder), _audio_suffixes()
    # by the name in the folder, so that the order is the same on every system
    files = sorted((path for path in folder.rglob("*")
                    if path.suffix.lower() in suffixes and not path.name.startswith(".")
                    and path.is_file()),
                   key=lambda path: path.as_posix()) if folder.is_dir() else []
    if not files:
        return _fail(args, f"{args.folder} " + (
            "holds no audio file in a format soundfile reads" if folder.is_dir()
            else "is not a folder" if folder.exists() else "does not exist"))
    with tqdm(total=len(files), desc="[kudio] Repeats") as bar:
        found = kudio.find_repeats(files, min_seconds=args.min_seconds,
                                   progress=lambda done, *_: bar.update(done - bar.n))
    names = [path.relative_to(folder).as_posix() for path in files]
    for passage in found:
        first, second = passage.first_start, passage.second_start
        print(f"{names[passage.second]} {second:.3f}-{second + passage.duration:.3f} s is "
              f"{names[passage.first]} {first:.3f}-{first + passage.duration:.3f} s")
    if not found:
        print(f"no passage of {args.min_seconds:g} s or longer was found twice in "
              f"{len(files)} file(s)\n"
              f"(Silence, a steady tone and a copy at another rate or level are not listed.)")
    return 1 if found else 0


def _cmd_score(kudio, args) -> int:
    """``kudio score``. Standard output carries the table alone, in the format
    asked for, so that ``> table.tex`` or ``--format json > summary.json``
    gives a file that is only that; what was written where goes to stderr."""
    import re

    if args.per_item and Path(args.per_item).suffix.lower() not in (".csv", ".jsonl"):
        # said before the run rather than after it
        return _fail(args, f"--per-item writes a .csv or a .jsonl file, not "
                           f"{Path(args.per_item).name}")
    groups = args.groups
    if groups is not None and not Path(groups).is_file():
        try:
            groups = re.compile(groups)
        except re.error as e:
            return _fail(args, f"--groups {args.groups!r} is not a file, and as a regular "
                               f"expression it does not compile: {e}")
        if groups.groups < 1:
            # most likely a file name with a typo in it
            return _fail(args, f"--groups {args.groups!r} is not a file, and as a regular "
                               f"expression it has no group in parentheses to take the "
                               f"speaker from")
    result = kudio.score_dataset(
        args.deg, reference=args.reference, baseline=args.baseline,
        metrics=args.metrics, sr=args.sr, pesq_mode=args.pesq_mode,
        pesq_scale=args.pesq_scale, align=args.align, groups=groups, jobs=args.jobs,
        confidence=args.confidence, n_resamples=args.resamples, seed=args.seed,
        dnsmos_dir=args.dnsmos_dir)
    table = {"markdown": result.to_markdown, "latex": result.to_latex,
             "json": result.to_json}[args.format]()
    print(table)
    if args.per_item:
        path = result.save_rows(args.per_item)
        print(f"wrote {len(result.rows)} row(s) to {path}", file=sys.stderr)
    if args.bib:
        bib = Path(args.bib)
        _textfile.write(bib, result.cite(), what='BibTeX file')
        print(f"wrote {len(result.references)} BibTeX entries to {bib}", file=sys.stderr)
    return 1 if result.unscored else 0


#: the options a command writes to, and whether each is a folder or a file
_OUTPUTS = {'write_to': 'folder', 'split_to': 'folder', 'labels': 'file',
            'per_item': 'file', 'manifest': 'file'}


def _wrong_kind(args) -> Optional[str]:
    """What is wrong with an output option that names a path of the other
    kind, before anything is worked out: the operating system's words
    were all there was, after the result had been printed, and a folder
    given for --labels was said to be a matter of permission."""
    for name, kind in _OUTPUTS.items():
        value = getattr(args, name, None)
        if not value:
            continue
        option = '--' + name.replace('_', '-')
        if kind == 'folder' and os.path.exists(value) and not os.path.isdir(value):
            return f"{option} {value} is a file; it needs a folder"
        if kind == 'file' and os.path.isdir(value):
            return f"{option} {value} is a folder; it needs a file"
        from kudio._paths import file_in_the_way
        blocker = file_in_the_way(value if kind == 'folder' else os.path.dirname(value) or '.')
        if blocker is not None:
            return f"{option} {value} cannot be written: {blocker} is a file, not a folder"
    return None


def _run(args) -> int:
    import numpy as np

    import kudio

    wrong = _wrong_kind(args)
    if wrong:
        return _fail(args, wrong)

    if args.command == "devices":
        _cmd_devices(kudio)

    elif args.command == "info":
        info = kudio.audio_info(args.file)
        print(f"file      : {args.file}")
        print(f"samplerate: {info.sr} Hz")
        print(f"channels  : {info.channels}")
        print(f"duration  : {info.duration:.3f} s ({info.frames} samples)")
        print("encoding  : " + (f"{info.format} / {info.subtype}" if info.format
                                else "not read by soundfile, decoded with audioread"))
        print(f"peak      : {info.peak:.4f}")

    elif args.command == "report":
        return _cmd_report(kudio, args)

    elif args.command == "repeats":
        return _cmd_repeats(kudio, args)

    elif args.command == "loudness":
        # the channels as they are: BS.1770 weights and sums them, and the
        # mono mix of a stereo file read 3 LU low
        y, sr = kudio.file_load(args.file, sr=None, mono=False)
        integrated = kudio.loudness(y, sr)
        if np.isnan(integrated):
            return _fail(args, f"{args.file} has samples that are not finite, so its "
                               f"loudness is undefined; repair it first")
        if integrated == float("-inf"):
            peak = float(np.max(np.abs(y)))
            print("integrated      -inf LUFS — " + (
                f"nothing in the file rises above the -70 LUFS gate; its peak "
                f"is {20 * np.log10(peak):.1f} dBFS" if peak
                else "the file is digital silence"))
            return 1 if args.target is not None else 0
        print(f"integrated  {integrated:8.2f} LUFS")
        window = kudio.MOMENTARY if args.momentary else kudio.SHORT_TERM
        try:
            curve = kudio.loudness_over_time(y, sr, window=window)
        except kudio.FeatureError:           # the clip is shorter than a window
            print(f"range       — the clip is shorter than the "
                  f"{window:g} s window")
            curve = None
        else:
            try:
                print(f"range       {kudio.loudness_range(y, sr):8.2f} LU")
            except kudio.FeatureError:       # range needs 3 s, momentary 0.4
                print(f"range       — needs at least {kudio.SHORT_TERM:g} s")
            loud_at, loud = curve.loudest()
            quiet_at, quiet = curve.quietest()
            label = "momentary" if args.momentary else "short-term"
            print(f"{label:<11} {loud:8.2f} LUFS at {loud_at:7.2f}s  (loudest)")
            print(f"{'':<11} {quiet:8.2f} LUFS at {quiet_at:7.2f}s  (quietest)")
        print(f"true peak   {kudio.true_peak(y, sr):8.2f} dBTP")

        if curve is not None and args.over_time:
            print()
            for t, value in zip(curve.times, curve.lufs):
                # one column per 2 LU above a -60 LUFS floor, so the shape of
                # the take is visible without opening anything
                blocks = 0 if not np.isfinite(value) else \
                    max(0, int(round(value + 60)) // 2)
                print(f"  {t:7.2f}s  {value:8.2f}  {'#' * blocks}")

        if args.target is not None:
            gap = integrated - args.target
            if not np.isfinite(gap):
                print(f"\nsilent — nothing to compare against "
                      f"{args.target:g} LUFS")
                return 1
            print(f"\n{abs(gap):.2f} LU {'over' if gap > 0 else 'under'} "
                  f"the {args.target:g} LUFS target")
            if abs(gap) > 1.0:
                return 1

    elif args.command == "normalize":
        # channels kept: a stereo file normalised stays stereo
        y, sr = kudio.file_load(args.src, sr=None, mono=False)
        if not np.any(y):
            return _fail(args, f"{args.src} is digital silence; there is no level "
                               f"to normalise")
        if args.peak is not None:
            if not 0 < args.peak <= 1:
                return _fail(args, f"--peak is a fraction of full scale, above 0 "
                                   f"and at most 1, got {args.peak:g}")
            out = kudio.normalize(y, peak=args.peak)
            what = f"peak {args.peak}"
        else:
            lufs = -23.0 if args.lufs is None else args.lufs
            out = kudio.normalize_lufs(y, sr, lufs=lufs)
            if out is y:                  # handed back: too quiet to have a loudness
                return _fail(args, f"{args.src} was not normalised and nothing was "
                                   f"written; --peak scales it by its peak instead")
            what = f"{lufs} LUFS"
        kudio.save_wave(args.dst, out, sr, subtype=args.subtype)
        print(f"wrote {args.dst} normalised to {what}")

    elif args.command == "enhance":
        # the folder branch is chosen before anything is read: in --recursive
        # mode `src` is a directory, which file_load cannot open
        params = {}
        for item in args.set:
            if "=" not in item:
                return _fail(args, f"--set expects NAME=VALUE, got {item!r}")
            name, value = item.split("=", 1)
            params[name.strip()] = float(value)

        if args.jobs != 1 and not args.recursive:
            return _fail(args, "--jobs is for the files of a folder, so it needs --recursive")
        if args.recursive:
            result = kudio.enhance_folder(
                args.src, args.dst, args.method, noise=args.noise,
                sr=args.rate, n_fft=args.n_fft, report=True, jobs=args.jobs, **params)
            print(f"{result.written}/{result.total} file(s) -> {args.dst}")
            reduction = result.mean_reduction_db()
            if reduction is not None:
                print(f"  noise floor down {reduction:.1f} dB on average")
            for path, reason in result.failed[:10]:
                print(f"  failed: {path.name}: {reason}")
            if len(result.failed) > 10:
                print(f"  … and {len(result.failed) - 10} more")
            return 1 if result.failed else 0

        y, sr = kudio.file_load(args.src, sr=args.rate, mono=True)
        out = kudio.spectral_enhance(y, sr, args.method, noise=args.noise,
                                     n_fft=args.n_fft, **params)
        kudio.save_wave(args.dst, out, sr)
        method = kudio.METHODS[args.method]
        print(f"{method.label} + {args.noise} noise estimate -> {args.dst}")
        print(f"  noise floor {kudio.audio_report(y, sr).noise_floor_dbfs:+.1f} "
              f"-> {kudio.audio_report(out, sr).noise_floor_dbfs:+.1f} dBFS")

    elif args.command == "compare":
        y, sr = kudio.file_load(args.src, sr=None, mono=True)
        reference = None
        if args.reference:
            reference, ref_sr = kudio.file_load(args.reference, sr=sr, mono=True)
        if args.noise and args.noises:
            return _fail(args, "pass --noise to fix the estimator or --noises to "
                               "sweep it, not both")
        sweep = args.noises
        if sweep == ["all"]:
            sweep = list(kudio.NOISE_ESTIMATORS)
        options = {"noises": sweep} if sweep else {"noise": args.noise or "mcra"}
        results = kudio.compare_enhancers(
            y, sr, args.methods, reference=reference,
            metrics=not args.no_metrics, **options)
        # best first when there is something to rank by; a ranking table that
        # opens unranked makes the reader do the sorting
        if reference is not None:
            results = sorted(
                results, key=lambda r: (r.error is not None, -(r.si_sdr_db or 0)))

        header = f"{'method + noise':<28}{'ms':>7}{'floor dBFS':>12}"
        if reference is not None:
            header += f"{'SI-SDR':>10}{'dSNR':>8}{'PESQ':>7}{'STOI':>7}"
        print(header)
        print("-" * len(header))
        for r in results:
            if r.error:
                print(f"{r.label:<28}  failed: {r.error}")
                continue
            row = f"{r.label:<28}{r.seconds * 1000:7.0f}{r.noise_floor_db:12.1f}"
            if reference is not None:
                row += (f"{r.si_sdr_db:10.2f}" if r.si_sdr_db is not None
                        else f"{'—':>10}")
                row += (f"{r.delta_snr_db:8.2f}" if r.delta_snr_db is not None
                        else f"{'—':>8}")
                row += f"{r.pesq:7.2f}" if r.pesq is not None else f"{'—':>7}"
                row += f"{r.stoi:7.2f}" if r.stoi is not None else f"{'—':>7}"
            print(row)

        if reference is not None and results and not results[0].error:
            scored = [r for r in results if r.error is None]
            if not any(r.delta_snr_db is not None and r.delta_snr_db > 0
                       for r in scored):
                print("\nNothing beat leaving the file alone. Either it is "
                      "already clean enough that the distortion costs more "
                      "than the noise removed, or the reference is not clean.")

        if reference is None:
            print("\nNo reference given, so these are residual-noise readings, "
                  "not quality scores. Listen before believing the smallest "
                  "floor is the best result — total suppression sounds worse "
                  "than a quiet noise bed.")
        if args.write_to:
            out_dir = Path(args.write_to)
            stem = Path(args.src).stem
            # the estimator in the name too when it varies: one name per
            # method would let each estimator overwrite the last
            several = len({r.noise for r in results}) > 1
            for r in results:
                if r.error:
                    continue
                name = f"{stem}_{r.method}_{r.noise}" if several else f"{stem}_{r.method}"
                kudio.save_wave(out_dir / f"{name}.wav", r.audio, sr)
            print(f"\nwrote {len([r for r in results if not r.error])} file(s) "
                  f"to {out_dir}")
        # a method that failed is a finding, as a file that failed is one for
        # convert --recursive: every one failing came back as 0
        if any(r.error for r in results):
            return 1

    elif args.command == "vad":
        y, sr = kudio.file_load(args.file, sr=None, mono=True)
        spans = kudio.vad(y, sr, threshold_db=args.threshold_db)
        if not spans:
            print("no speech detected")
            return 1
        total = sum(b - a for a, b in spans)
        for n, (start, end) in enumerate(spans, 1):
            print(f"  {n:>3}  {start:8.3f} - {end:8.3f}  ({end - start:.3f}s)")
        print(f"{len(spans)} span(s), {total:.2f}s of "
              f"{len(y) / sr:.2f}s ({total / (len(y) / sr) * 100:.0f}%)")
        if args.split_to:
            out_dir = Path(args.split_to)
            for n, segment in enumerate(kudio.vad_split(
                    y, sr, threshold_db=args.threshold_db), 1):
                kudio.save_wave(out_dir / f"{Path(args.file).stem}_{n:03d}.wav",
                                segment, sr)
            print(f"wrote {len(spans)} file(s) to {out_dir}")

    elif args.command == "pitch":
        y, sr = kudio.file_load(args.file, sr=None, mono=True)
        kwargs = {}
        if args.frame_length is not None:
            kwargs['frame_length'] = args.frame_length
        if args.fmin is not None:
            kwargs['fmin'] = args.fmin
        if args.fmax is not None:
            kwargs['fmax'] = args.fmax
        if args.hop is not None:
            kwargs['hop_length'] = args.hop
        track = kudio.f0(y, sr, **kwargs)
        print(track)
        if not track.voiced_ratio:
            return 1
        segments = track.voiced_segments()
        if args.segments:
            for n, (start, end) in enumerate(segments, 1):
                print(f"  {n:>3}  {start:8.3f} - {end:8.3f}  ({end - start:.3f}s)")
        if args.labels:
            kudio.save_labels(args.labels, track.to_labels())
            print(f"wrote {len(segments)} label(s) to {args.labels}")

    elif args.command == "align":
        ref, sr = kudio.file_load(args.ref, sr=None, mono=True)
        deg, deg_sr = kudio.file_load(args.deg, sr=None, mono=True)
        if deg_sr != sr:
            # a sample offset is not a quantity yet if the two are not on the
            # same clock; resample first and say so
            print(f"resampling {Path(args.deg).name} from {deg_sr} to {sr} Hz")
            deg = kudio.resample(deg, deg_sr, sr)

        found = kudio.find_delay(ref, deg, sr, max_seconds=args.max_seconds)
        print(found)
        print(f"overlap     {found.overlap / sr:.3f}s of "
              f"{len(ref) / sr:.3f}s / {len(deg) / sr:.3f}s")
        if not found.confident():
            print("\nthese do not look like the same recording — the delay "
                  "above does not mean anything")
            return 1

        a, b = found.apply(ref, deg)
        if args.metrics:
            try:
                before = kudio.si_sdr(ref, deg[:len(ref)]) if len(deg) else float("nan")
                print(f"\nsi_sdr      {before:8.2f} dB  as the files sit")
            except ValueError:
                # too different in length for a score as they sit: the metric
                # refuses, and the aligned figure below still stands
                print("\nsi_sdr          —     as the files sit (too different "
                      "in length to compare)")
            print(f"            {kudio.si_sdr(a, b):8.2f} dB  aligned")
        if args.write_to:
            out_dir = Path(args.write_to)
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, wave in ((Path(args.ref).stem, a), (Path(args.deg).stem, b)):
                kudio.save_wave(out_dir / f"{name}_aligned.wav", wave, sr)
            print(f"\nwrote 2 file(s) to {out_dir}")

    elif args.command == "score":
        return _cmd_score(kudio, args)

    elif args.command == "room":
        if args.make and args.file:
            return _fail(args, f"--make builds a room and does not read {args.file}; "
                               f"use --apply to put that file in a room")
        if args.make:
            ir = kudio.rir(args.rate, rt60=args.rt60, drr_db=args.drr,
                           seed=args.seed)
            kudio.save_wave(args.make, ir, args.rate)
            measured = kudio.rt60(ir, args.rate)
            print(f"wrote {args.make} ({len(ir) / args.rate:.2f}s at "
                  f"{args.rate} Hz)")
            print(measured)
            return 0

        if not args.file:
            return _fail(args, "give an impulse response to measure, audio with "
                               "--apply, or --make a room")

        if args.apply:
            y, sr = kudio.file_load(args.file, sr=None, mono=True)
            room = kudio.rir(sr, rt60=args.rt60, drr_db=args.drr,
                             seed=args.seed)
            kudio.save_wave(args.apply, kudio.apply_rir(y, room), sr)
            print(f"wrote {args.apply} — {args.rt60:g}s room, "
                  f"DRR {args.drr:+g} dB, at {sr} Hz")
            print(kudio.rt60(room, sr))
            return 0

        ir, sr = kudio.file_load(args.file, sr=None, mono=True)
        measured = kudio.rt60(ir, sr)
        print(measured)
        print(f"T20         {measured.t20:8.3f} s")
        print(f"T30         {measured.t30:8.3f} s")
        print(f"EDT         {measured.edt:8.3f} s")
        from kudio.core.room import _signed
        print(f"C50         {_signed(measured.c50, 2, 8)} dB")
        print(f"C80         {_signed(measured.c80, 2, 8)} dB")
        print(f"DRR         {_signed(measured.drr, 2, 8)} dB")
        return 0 if measured.reliable() else 1

    elif args.command == "channel":
        source, sr = kudio.file_load(args.src, sr=None, mono=True)
        y = source
        before = kudio.audio_report(y, sr)
        steps = []

        if args.telephone:
            y = kudio.telephone(y, sr, codec=args.codec or "mu_law")
            steps.append(f"telephone ({args.codec or 'mu_law'})")
        elif args.codec:
            y = (kudio.mu_law if args.codec == "mu_law" else kudio.a_law)(y)
            steps.append(args.codec)
        if args.bits is not None:
            y = kudio.bit_depth(y, args.bits)
            steps.append(f"{args.bits}-bit")
        if args.loss is not None:
            y, gaps = kudio.dropouts(y, sr, loss=args.loss,
                                     packet_ms=args.packet_ms,
                                     conceal=args.conceal, burst=args.burst,
                                     seed=args.seed, return_spans=True)
            lost = sum(b - a for a, b in gaps)
            if gaps:
                runs = 1 + sum(1 for a, b in zip(gaps, gaps[1:])
                               if b[0] - a[1] > 1e-9)
                steps.append(f"{len(gaps)} packet(s) lost in {runs} run(s) of "
                             f"{len(gaps) / runs:.1f}, {lost:.2f}s, "
                             f"{args.conceal}")
            else:
                packets = int(len(y) / (sr * args.packet_ms / 1000.0))
                steps.append(f"nothing lost — {args.loss:g} of {packets} "
                             f"packet(s) rounds to none")

        if not steps:
            return _fail(args, "nothing asked for — try --telephone, --codec, --bits "
                               "or --loss")

        kudio.save_wave(args.dst, y, sr)
        after = kudio.audio_report(y, sr)
        print(f"wrote {args.dst}")
        for step in steps:
            print(f"  · {step}")
        print(f"bandwidth  {before.bandwidth_hz:7.0f} Hz -> "
              f"{after.bandwidth_hz:7.0f} Hz")
        # the channel does not delay anything, so the two already line up;
        # `align` would find a lag of zero and cost a correlation to say so
        print(f"si_sdr     {kudio.si_sdr(source[:len(y)], y):+7.2f} dB "
              f"against the original")

    elif args.command == "convert":
        if args.recursive:
            result = kudio.convert_folder(
                args.src, args.dst, sr=args.rate, subtype=args.subtype or "PCM_16",
                trim_db=args.trim_db, lufs=args.lufs)
            print(f"{result.written}/{result.total} file(s) -> {args.dst}")
            for path, reason in result.failed[:10]:
                print(f"  failed: {path.name}: {reason}")
            if len(result.failed) > 10:
                print(f"  … and {len(result.failed) - 10} more")
            return 1 if result.failed else 0
        loaded, sr = kudio.file_load(args.src, sr=args.rate, mono=True)
        y = loaded
        # the folder options apply to one file too, rather than being dropped
        if args.trim_db is not None:
            y = kudio.trim_silence(y, top_db=args.trim_db)[0]
        if y.size == 0:
            return _fail(args, _nothing_to_write(args.src, loaded))
        if args.lufs is not None:
            y = kudio.normalize_lufs(y, sr, lufs=args.lufs)
        kudio.save_wave(args.dst, y, sr, subtype=args.subtype)
        print(f"wrote {args.dst} ({sr} Hz, {kudio.audio_info(args.dst).subtype})")

    elif args.command == "synth":
        if args.channel is None and (args.channel_loss is not None
                                     or args.channel_burst is not None):
            return _fail(args, "--channel-loss and --channel-burst change a link, "
                               "so they need --channel")
        link = args.channel
        if link is not None and (args.channel_loss is not None
                                 or args.channel_burst is not None):
            link = {"preset": link}
            if args.channel_loss is not None:
                link["loss"] = args.channel_loss
            if args.channel_burst is not None:
                link["burst"] = args.channel_burst
        syx = kudio.Synthesizer(args.clean, args.noise, out_path=args.out,
                                snr_ratio=args.snr, rt60=args.rt60,
                                drr_db=args.drr, channel=link,
                                write_targets=args.targets)
        result = syx.syn(mode=args.mode, seed=args.seed) or []
        print(f"synthesized {len(result)} files -> {args.out} (seed {syx.seed})")
        if args.rt60:
            rooms = ", ".join(f"{v:g}s" for v in args.rt60)
            print(f"rooms: {rooms} at DRR {args.drr:+g} dB — the SNR is "
                  f"against the reverberant speech, and the clean file is "
                  f"still the target")
        if syx.channel_tag:
            print(f"link: {syx.channel_tag} — applied to the mixture, noise "
                  f"and all, and the same for every file. The clean file is "
                  f"still the target, so a model is asked to undo it")
        if syx.targets:
            print(f"targets: {len(syx.targets)} reverberant-clean file(s) -> "
                  f"{args.out}/TARGETS")
        if args.manifest:
            kudio.save_manifest(args.manifest, syx.manifest())
            print(f"manifest -> {args.manifest}")

    elif args.command == "trim":
        y, sr = kudio.file_load(args.src, sr=None, mono=True)
        trimmed, (a, b) = kudio.trim_silence(y, top_db=args.top_db)
        if trimmed.size == 0:
            return _fail(args, _nothing_to_write(args.src, y))
        kudio.save_wave(args.dst, trimmed, sr)
        print(f"trimmed [{a}:{b}] -> {args.dst} ({len(trimmed)} samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
