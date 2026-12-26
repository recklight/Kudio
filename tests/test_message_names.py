# -*- coding: utf-8 -*-
"""Every refusal kudio raises says whose it is.

A check of an argument or a value starts its message with the function that
was called, ``save_wave(): sr must be a positive whole rate, got 0``. A file
that cannot be read or written says which file and why instead, ``Could not
load audio file: take.wav (no such file)``, and a device which device.

This walks every ``raise`` in kudio/ whose message is written out in the
source and holds it to that, so a message added later is held to it as well.
What is left names no function for a reason, and is listed in ALLOWED with it.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

import kudio
import kudio.config

ROOT = Path(kudio.__file__).parent

#: the errors held to it: an argument or a value refused, a wait that ran out,
#: and kudio's own. `error` is the class a helper is handed by its caller.
HELD = {'ValueError', 'TypeError', 'TimeoutError', 'RuntimeError', 'KudioError',
        'AudioIOError', 'UnsupportedFormatError', 'DeviceError', 'FeatureError',
        'SynthesisError', 'error'}
#: helpers that put the name in front of the message themselves
NAMING = {'_refuse', '_reworded'}
#: functions whose refusals are said in their name when they are called
DECORATORS = {'refusals_named', 'refusals_as'}
#: `name(): `, where a name may be a value put in, `{where}(): `
PART = r"([A-Za-z_]\w*|\{[^{}]*\})"
NAMED = re.compile(PART + r"(\." + PART + r")*\(\): ")
#: a file that cannot be read or written, said as which file and why
FILE = re.compile(r"(Could not|could not read) ")

#: (module, function, start of the message, with {} for what is put in): why
#: it starts with no function
ALLOWED = {
    ('config.py', 'Dict.update', 'update expected at most 1 argument'):
        "the words of dict.update, which the class stands in for",
    ('_samples.py', '_array', '{}'):
        "who is '<name>(): ', and every call of real_samples, as_float and to_float in "
        "kudio passes a name",
    ('_samples.py', 'real_samples', '{}'): "as _array",
    ('_samples.py', 'to_float.back', '{}'): "as _array",
    ('_samples.py', 'fits', '{}and '):
        "said is '<name>(): <the samples> go as high as <peak>, '; fits, in_float32 and "
        "times are called with a name everywhere in kudio, and so is to_float, whose name "
        "its narrow passes on",
    ('_fast.py', '_mode', 'KUDIO_FAST={}: '):
        "an environment variable, read by whichever call gets to it first: it names the "
        "variable and the value, which is what has to change",
    ('_threads.py', 'told', 'KUDIO_THREADS={}: '): "as _mode",
    ('core/_policy.py', 'signal', '{}{} '):
        "who is '<name>(): ' whenever a metric calls it. AudioEvaluate passes none for "
        "one file of a run, and the message is then the reason inside its warning, "
        "which names the call",
    ('core/dataset.py', '_json_value', '{}, and JSON has no form'):
        "the reason inside _json_text's message, which names the call and the row",
    ('core/dataset.py', '_read_json', '{} {} is not UTF-8 text'):
        "a file that cannot be read: it names the manifest or label file and why",
    ('core/dataset.py', 'load_manifest', 'manifest '):
        "a file that cannot be read: it names the manifest and the row",
    ('core/dataset.py', '_seconds', '{} has to be'):
        "where is 'save_labels(): label <n>: start', or the label file and its row",
    ('core/dataset.py', '_span', '{} ends at'): "as _seconds",
    ('core/dataset_score.py', '_load.read', '{} is at {} Hz'):
        "the reason an item has no score, kept in its row and said under "
        "score_dataset()'s name",
    ('core/dnsmos.py', '_load_polyfit', '{} is missing coefficients'):
        "a file that cannot be read: it names the polyfit.json beside the model",
    ('core/evaluator.py', '_cut', '{}: comparing them'):
        "counts starts with '<caller>(): ', or names the two files of one item of "
        "AudioEvaluate, whose warning names the call",
    ('core/evaluator.py', 'AudioEvaluate._score_rows', '{} is at {} Hz and its reference'):
        "names the two files: the reason inside the warning that names the call",
    ('core/io.py', '_check_written', ''):
        "the reason inside save_wave's 'Could not write audio file: <path> (...)'",
    ('core/io.py', 'save_wave', 'there is no format to take'): "as _check_written",
    ('core/io.py', 'save_wave', 'refusing to write {}'):
        "names the file it does not write and why",
    ('core/synth.py', '_check_lengths', '{} file is a single sample long'):
        "names the input file that cannot be used and why",
    ('core/synth.py', 'Synthesizer._try_writing', '{} would be a file and the folder of'):
        "names the two outputs that cannot both be written",
    # a folder and why. KudioStudio's Chinese window translates these word for
    # word, "ValueError: No wave files found in clean path: {}", so they stay as
    # they are, their types too
    ('core/synth.py', 'Synthesizer.__init__', 'No wave files found in '):
        "names the folder with no .wav file in it; KudioStudio translates it word for word",
    ('core/synth.py', 'Synthesizer._check_clearable', 'refusing to empty {} before synthesising: '):
        "names the folder it will not empty and why; KudioStudio translates it word for word",
    ('core/synth.py', '_scratch_beside', 'refusing to empty {} before synthesising: '):
        "names the folder it will not empty and why, as _check_clearable does",
    ('core/synth.py', 'Synthesizer._try_writing', 'refusing to empty {} before synthesising: '):
        "names the folder it will not empty and why, as _check_clearable does",
}


def _templates(node):
    """Every message *node* can be: both sides of ``a if c else b``, each as
    :func:`_template` reads it."""
    if isinstance(node, ast.IfExp):
        return _templates(node.body) + _templates(node.orelse)
    text = _template(node)
    return [] if text is None else [text]


def _template(node):
    """The message as written, ``{}`` for what is put into it; None for one
    that is not written out."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value if isinstance(v, ast.Constant) else '{}' for v in node.values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == 'format':
        return _template(node.func.value)
    return None


def _name(func):
    return func.id if isinstance(func, ast.Name) else \
        func.attr if isinstance(func, ast.Attribute) else None


def _decorated(node) -> bool:
    return any(_name(d.func if isinstance(d, ast.Call) else d) in DECORATORS
               for d in node.decorator_list)


class _Raises(ast.NodeVisitor):
    def __init__(self, module: str):
        self.module, self.stack, self.found = module, [], []

    def _scope(self, node, named=False):
        self.stack.append((node.name, named))
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node):
        self._scope(node, _decorated(node))

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self._scope(node)

    def visit_Raise(self, node):
        call = node.exc
        if isinstance(call, ast.Call) and call.args:
            kind = _name(call.func)
            for text in _templates(call.args[0]):
                if kind in HELD or kind in NAMING:
                    where = '.'.join(name for name, _ in self.stack) or '<module>'
                    self.found.append((self.module, where, node.lineno, kind, text,
                                       any(named for _, named in self.stack)))
        self.generic_visit(node)


def _raises():
    found = []
    for path in sorted(ROOT.rglob('*.py')):
        visitor = _Raises(path.relative_to(ROOT).as_posix())
        visitor.visit(ast.parse(path.read_text(encoding='utf-8')))
        found += visitor.found
    return found


def _allowed(module, where, text):
    return [key for key in ALLOWED
            if key[0] == module and key[1] == where and text.startswith(key[2])]


def _said(raised) -> bool:
    module, where, _, kind, text, decorated = raised
    return bool(NAMED.match(text) or kind in NAMING or FILE.match(text)
                or kind == 'DeviceError' or decorated or _allowed(module, where, text))


def test_the_walk_finds_the_raises():
    found = _raises()
    assert len(found) > 500
    assert any(text.startswith('save_wave(): ') for *_, text, _ in found)


def test_every_refusal_names_the_call_or_the_file():
    """Before, 183 of them did not, among them `f0 takes mono audio` and
    `no method here takes colour`."""
    left = [f"kudio/{module}:{line} {where}: {kind}({text[:70]!r})"
            for module, where, line, kind, text, decorated in _raises()
            if not _said((module, where, line, kind, text, decorated))]
    assert not left, "\n".join(left)


def test_the_methods_of_a_result_say_their_own_name(tmp_path):
    """_refuse says score_dataset(), and DatasetScore.save_rows is called on
    the result, not by score_dataset: it said score_dataset() of a path."""
    left = [f"kudio/{module}:{line}" for module, where, line, kind, text, _ in _raises()
            if kind in NAMING and where.startswith('DatasetScore.')]
    assert not left
    with pytest.raises(ValueError) as caught:
        _score(tmp_path).save_rows(tmp_path / "rows.txt")
    assert str(caught.value) == ("save_rows(): the rows go to a .csv or a .jsonl file, not "
                                 "rows.txt")


def test_every_exception_to_the_rule_is_still_raised():
    found = _raises()
    unused = [key for key in ALLOWED
              if not any(key in _allowed(module, where, text)
                         for module, where, _, _, text, _ in found)]
    assert not unused


# -- the system's words ------------------------------------------------------

def _folder(folder):
    """*folder*/d, holding one recording wada_snr scores."""
    import numpy as np
    from conftest import make_speech
    speech = make_speech()
    (folder / "d").mkdir()
    kudio.save_wave(folder / "d" / "a.wav",
                    speech + 0.01 * np.random.default_rng(0).standard_normal(len(speech)), 16000)
    return folder / "d"


def _score(folder):
    """A result to call the methods of. One item is too few for an interval,
    and that is said."""
    with pytest.warns(UserWarning, match=r"bootstrap_ci\(\): there is 1 item"):
        return kudio.score_dataset(_folder(folder), metrics='wada_snr')


def _standardizer():
    import numpy as np
    return kudio.Standardizer().fit(np.arange(12.0).reshape(4, 3) ** 2)


#: what reads or writes a file of its own, and what it calls that file
FILES_OF_ITS_OWN = {
    'save_labels': ('json', 'write', 'label file',
                    lambda p, d: kudio.save_labels(p, [kudio.Label(0.0, 1.0, 'a')])),
    'load_labels': ('json', 'read', 'label file', lambda p, d: kudio.load_labels(p)),
    'load_labels, Audacity': ('txt', 'read', 'label file', lambda p, d: kudio.load_labels(p)),
    'save_manifest': ('json', 'write', 'manifest',
                      lambda p, d: kudio.save_manifest(p, [kudio.Pair('a.wav', 'a.wav')])),
    'load_manifest': ('json', 'read', 'manifest', lambda p, d: kudio.load_manifest(p)),
    'load_rttm': ('rttm', 'read', 'RTTM file', lambda p, d: kudio.load_rttm(p)),
    'Standardizer.save': ('npz', 'write', 'statistics file',
                          lambda p, d: _standardizer().save(p)),
    'Standardizer.load': ('npz', 'read', 'statistics file',
                          lambda p, d: kudio.Standardizer.load(p)),
    'DatasetScore.save_rows': ('csv', 'write', 'row file', lambda p, d: _score(d).save_rows(p)),
    'KudioConfig.write_config': ('yaml', 'write', 'config file',
                                 lambda p, d: kudio.config.KudioConfig({'a': 1}).write_config(
                                     p, exist_ok=True)),
}


@pytest.mark.parametrize("name", FILES_OF_ITS_OWN)
def test_a_folder_is_said_to_be_one(tmp_path, name):
    """Windows said "[Errno 13] Permission denied: 'labels.json'" of a folder."""
    suffix, verb, what, call = FILES_OF_ITS_OWN[name]
    path = tmp_path / f"there.{suffix}"
    path.mkdir()
    with pytest.raises(IsADirectoryError) as caught:
        call(path, tmp_path)
    assert str(caught.value) == f"Could not {verb} {what}: {path} (it is a folder, not a file)"


@pytest.mark.parametrize("name", [n for n, (_, verb, *_) in FILES_OF_ITS_OWN.items()
                                  if verb == 'write'])
def test_a_file_that_may_not_be_written_is_said_to_be_one(tmp_path, name):
    suffix, verb, what, call = FILES_OF_ITS_OWN[name]
    path = tmp_path / f"there.{suffix}"
    path.write_bytes(b"what was there")
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("root writes every file")
        with pytest.raises(PermissionError) as caught:
            call(path, tmp_path)
        assert str(caught.value) == f"Could not write {what}: {path} (Permission denied)"
    finally:
        path.chmod(0o644)
    assert path.read_bytes() == b"what was there"


def test_the_bib_of_kudio_score_is_said_the_same_way(tmp_path, monkeypatch, capsys):
    from kudio.cli import main
    _folder(tmp_path)
    (tmp_path / "refs.bib").mkdir()
    monkeypatch.chdir(tmp_path)
    assert main(["score", "d", "--metrics", "wada_snr", "--bib", "refs.bib"]) == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "kudio score: Could not write BibTeX file: refs.bib (it is a folder, not a file)")


#: a file where a folder is written into: Windows said "[WinError 183]", in the
#: language of the system
A_FILE_FOR_A_FOLDER = {
    'convert_folder': ("convert_folder(): dst={!r} is a file; the files are written into "
                       "a folder", lambda d, f: kudio.convert_folder(d, f)),
    'enhance_folder': ("enhance_folder(): dst={!r} is a file; the files are written into "
                       "a folder", lambda d, f: kudio.enhance_folder(d, f)),
    'Synthesizer.syn': ("Synthesizer.syn(): out_path={!r} is a file; the mixtures are written "
                        "into a folder", lambda d, f: kudio.Synthesizer(
                            d, d, out_path=f, snr_ratio=(5,)).syn(seed=0)),
    'Synthesizer.syn_extra_mode': (
        "Synthesizer.syn_extra_mode(): out_path={!r} is a file; the mixtures are written into "
        "a folder", lambda d, f: kudio.Synthesizer(d, d, out_path=f, snr_ratio=(5,))
        .syn_extra_mode(d, seed=0, is_pool=False)),
}


@pytest.mark.parametrize("name", A_FILE_FOR_A_FOLDER)
def test_a_file_where_a_folder_is_written_is_refused(tmp_path, name):
    said, call = A_FILE_FOR_A_FOLDER[name]
    _folder(tmp_path)
    taken = tmp_path / "taken.wav"
    taken.write_bytes(b"what was there")
    with pytest.raises(ValueError) as caught:
        call(tmp_path / "d", taken)
    assert str(caught.value) == said.format(str(taken))
    assert taken.read_bytes() == b"what was there"


def test_a_folder_to_read_that_is_a_file_is_said_to_be_one(tmp_path):
    _folder(tmp_path)
    with pytest.raises(NotADirectoryError) as caught:
        kudio.LoadAudio(tmp_path / "d" / "a.wav")
    assert str(caught.value) == (f"Folder not found: {tmp_path / 'd' / 'a.wav'} (it is a file, "
                                 f"not a folder)")


def test_labels_that_are_not_labels_are_said_to_be_none(tmp_path):
    """A tuple came back as AttributeError: 'tuple' object has no attribute 'start'."""
    with pytest.raises(TypeError) as caught:
        kudio.save_labels(tmp_path / "l.json", [kudio.Label(0.0, 1.0, 'a'), (1.0, 2.0, 'b')])
    assert str(caught.value) == ("save_labels(): label 2 is a tuple, not a kudio.Label; make it "
                                 "kudio.Label(start, end, text)")
    assert not (tmp_path / "l.json").exists()


# -- RuntimeError, a conditional message, and warnings ------------------------

def test_the_walk_reads_runtime_errors_and_both_sides_of_a_condition():
    """Neither was read: the two RuntimeErrors of AudioBuffer and FetchBuffer
    named no call, and convert_folder's "empty after trimming" no file."""
    assert any(kind == 'RuntimeError' for _, _, _, kind, _, _ in _raises())
    tree = ast.parse("raise ValueError('f(): a' if x else 'b')")
    assert _templates(tree.body[0].exc.args[0]) == ['f(): a', 'b']


#: warnings that name no function, and why
WARNINGS_ALLOWED = {
    ('core/io.py', '_warn_decoded', '{}: soundfile does not recognise'): "names the file",
    ('core/io.py', '_warn_decoded', '{}: {} s could be decoded'): "names the file",
    ('core/io.py', '_warn_zero_length', '{}: its header gives'): "names the file",
    ('core/io.py', '_warn_cut_wav', '{}: the header says'): "names the file",
    ('core/io.py', '_warn_non_finite', '{}: {} of {} sample(s)'): "names the file",
    ('core/io.py', '_undefined_peak', '{}: {} sample(s)'): "names the file",
    ('core/blocks.py', '_warn_first_not_finite', '{}: it has samples'): "names the file",
    ('core/blocks.py', '_Read.warn', '{}: the header says'): "names the file",
    ('core/blocks.py', '_Read.warn_last', '{}: {} s could be read'): "names the file",
    ('core/dataset_score.py', '_load.read', '{} has {} channels'):
        "names the file of an item of score_dataset()",
    ('core/loudness.py', '_corrupt', '{}: {} sample(s)'):
        "where is 'loudness()' or 'true_peak()'",
    ('core/_policy.py', 'faint', '{}{}, under one step'):
        "who is '<name>(): ' whenever a function is called by its user",
    ('core/evaluator.py', '_cut', '{}: only the first'): "counts starts with '<caller>(): '",
    ('core/quality.py', '_composite_silence', '{}. Trim'): "text starts with 'composite(): '",
    ('core/verification.py', 'det_curve', '{}; {} came out nan'):
        "why starts with 'det_curve(): '",
    ('core/verification.py', 'eer', '{}; scored nan'): "why starts with 'eer(): '",
    ('core/verification.py', 'min_dcf', '{}; scored nan'): "why starts with 'min_dcf(): '",
    ('core/verification.py', 'act_dcf', '{}; scored nan'): "why starts with 'act_dcf(): '",
    ('core/verification.py', 'c_primary', '{}; scored nan'):
        "why starts with 'c_primary(): '",
    ('core/verification.py', '_llr_lists', '{}; scored nan'):
        "why starts with the name of its caller",
    ('_samples.py', 'real_samples', '{}the samples are {} and go no further'):
        "who is '<name>(): ', as for its refusals",
    ('core/dataset.py', 'load_manifest', 'manifest {}: ignored unknown key(s)'):
        "names the manifest",
    # KudioStudio's Chinese window translates these word for word, so they
    # stay as they are
    ('core/synth.py', 'Synthesizer.__init__', 'Synthesizer skipped {} input(s)'):
        "names the class; KudioStudio translates it word for word",
    ('core/synth.py', 'Synthesizer.syn', '{} is not empty, so nothing was synthesised'):
        "names the folder; KudioStudio translates it word for word",
    ('core/synth.py', 'Synthesizer._warn_collisions', '{} output(s) share a name'):
        "KudioStudio translates it word for word",
}


class _Warnings(_Raises):
    def visit_Raise(self, node):
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        # give() is warn() for a warning that names a line of its own
        if node.args and (isinstance(func, ast.Name) and func.id in ('warn', 'give')
                          or isinstance(func, ast.Attribute) and func.attr == 'warn'
                          and isinstance(func.value, ast.Name)
                          and func.value.id == 'warnings'):
            where = '.'.join(name for name, _ in self.stack) or '<module>'
            for text in _templates(node.args[0]):
                self.found.append((self.module, where, node.lineno, 'warn', text, False))
        self.generic_visit(node)


def _warnings():
    found = []
    for path in sorted(ROOT.rglob('*.py')):
        visitor = _Warnings(path.relative_to(ROOT).as_posix())
        visitor.visit(ast.parse(path.read_text(encoding='utf-8')))
        found += visitor.found
    return found


def _warning_allowed(module, where, text):
    return [key for key in WARNINGS_ALLOWED
            if key[0] == module and key[1] == where and text.startswith(key[2])]


def test_every_warning_names_the_call_or_the_file():
    """Among those that did not: Synthesizer's list of the files it clipped,
    split_pairs' dropped rows and normalize_lufs' peak, said as
    'normalize_lufs: '."""
    found = _warnings()
    assert len(found) > 60
    left = [f"kudio/{module}:{line} {where}: {text[:70]!r}"
            for module, where, line, _, text, _ in found
            if not (NAMED.match(text) or FILE.match(text)
                    or _warning_allowed(module, where, text))]
    assert not left, "\n".join(left)


def test_every_exception_to_the_warning_rule_is_still_given():
    found = _warnings()
    unused = [key for key in WARNINGS_ALLOWED
              if not any(key in _warning_allowed(module, where, text)
                         for module, where, _, _, text, _ in found)]
    assert not unused


# -- item 1: a public function that calls another speaks in its own name ------

def _spoken(tmp_path):
    """``(call, the start its refusal has to have, the argument it names)``."""
    import numpy as np
    sr = 16000
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    wav = tmp_path / "a.wav"
    kudio.save_wave(wav, y, sr)
    (tmp_path / "src").mkdir()
    kudio.save_wave(tmp_path / "src" / "a.wav", y, sr)
    for side in ("c", "d"):
        (tmp_path / side).mkdir()
        for i in range(3):
            noise = 0.01 * (i + 1) * np.random.default_rng(i).standard_normal(sr)
            kudio.save_wave(tmp_path / side / f"a{i}.wav", y + noise if side == "d" else y, sr)
    manager = kudio.AudioDataManager()

    def save_all():
        m = kudio.AudioDataManager()
        m.add_new_file(name="t", dir=str(tmp_path / "t.wav"), wave=[y], sr=sr, ch=1)
        return m.save_all(tmp_path / "m", down_sample="x")

    return [
        (lambda: kudio.waveform_to_spectrogram(y, forward_backward=-1),
         "waveform_to_spectrogram(): ", "forward_backward"),
        (lambda: kudio.file_to_spectrogram(str(wav), forward_backward=-1),
         "file_to_spectrogram(): ", "forward_backward"),
        (lambda: kudio.file_to_spectrogram(str(wav), hop_length=None),
         "file_to_spectrogram(): ", "hop_length"),
        (lambda: kudio.file_to_spectrogram(str(wav), n_fft=0), "file_to_spectrogram(): ", "n_fft"),
        (lambda: kudio.file_to_spectrogram(str(wav), win_length=0),
         "file_to_spectrogram(): ", "win_length"),
        (lambda: kudio.file_to_spectrogram(str(wav), desired_length=0),
         "file_to_spectrogram(): ", "desired_length"),
        (lambda: kudio.file_to_spectrogram(str(wav), resample_rate=-1),
         "file_to_spectrogram(): ", "resample_rate"),
        (lambda: kudio.file_to_spectrogram(str(wav), window="nope"),
         "file_to_spectrogram(): ", "nope"),
        (lambda: kudio.logspec_from_files([str(wav)], False, -1, False),
         "logspec_from_files(): ", "forward_backward"),
        (lambda: kudio.logspec_from_files([str(wav)], False, 0, False, desired_samples="x"),
         "logspec_from_files(): ", "desired_samples"),
        (lambda: kudio.logspec_from_files([str(wav)], False, 0, False, hop_length=0),
         "logspec_from_files(): ", "hop_length"),
        (lambda: kudio.enhance_folder(tmp_path / "src", tmp_path / "e1", hop_length="x"),
         "enhance_folder(): ", "hop_length"),
        (lambda: kudio.enhance_folder(tmp_path / "src", tmp_path / "e2", window="nope"),
         "enhance_folder(): ", "nope"),
        (lambda: kudio.channel_tag(5), "channel_tag(): ", "preset name"),
        (lambda: kudio.score_dataset(tmp_path / "d", reference=tmp_path / "c",
                                     metrics=["snr"], seed=True),
         "score_dataset(): ", "seed"),
        (lambda: kudio.Standardizer().fit_transform(np.zeros(5)),
         "Standardizer.fit_transform(): ", "frames"),
        (lambda: manager.add_new_file(name="t", dir="t.wav", wave="x", sr=sr),
         "AudioDataManager.add_new_file(): ", "wave"),
        (lambda: manager.add_new_file(name="t", dir="t.wav", wave=[np.stack([y, y], 1)], sr=sr),
         "AudioDataManager.add_new_file(): ", "channels"),
        (lambda: manager.add_sr("t", None), "AudioDataManager.add_sr(): ", "sr"),
        (lambda: manager.set_params(sr, 3), "AudioDataManager.set_params(): ", "ch"),
        (lambda: kudio.STFT(sr=sr).forward(y, context=-1), "STFT.forward(): ", "context"),
        (lambda: kudio.fade(y.astype(np.complex64), sr), "fade(): ", "complex"),
        (lambda: kudio.random_gain(0.5), "random_gain(): ", "shape"),
        (lambda: kudio.f0(y, sr).to_labels(min_seconds=-1),
         "PitchTrack.to_labels(): ", "min_seconds"),
        (save_all, "AudioDataManager.save_all(): ", "down_sample"),
    ]


def test_a_refusal_is_said_in_the_name_and_words_of_the_call_made(tmp_path):
    """Said in the name of the function inside, 21 of these, and some with its
    argument too: forward_backward as context, resample_rate as sr,
    desired_samples as desired_length, down_sample as d_sample."""
    import warnings
    wrong = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call, start, word in _spoken(tmp_path):
            try:
                call()
                wrong.append(f"{start!r}: returned")
            except Exception as e:                       # noqa: BLE001
                text = str(e)
                if not text.startswith(start) or word not in text:
                    wrong.append(f"{start!r} {word!r}: {type(e).__name__}: {text[:100]}")
    assert not wrong, "\n".join(wrong)


# -- item 2: the usual mistakes, in kudio's words ------------------------------

def _mistakes(tmp_path):
    import numpy as np
    sr = 16000
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    (tmp_path / "src").mkdir()
    kudio.save_wave(tmp_path / "src" / "a.wav", y, sr)
    pairs = [kudio.Pair(f"n{i}.wav", f"c{i}.wav", "w", 5) for i in range(10)]
    stats = kudio.save_manifest(tmp_path / "not_stats.json", pairs)
    rows = [{"noisy": "n.wav", "clean": "c.wav"}]
    return [
        (lambda: kudio.save_manifest(tmp_path / "m.json", rows), TypeError,
         "save_manifest(): row 1 is a dict, not a kudio.Pair"),
        (lambda: kudio.split_pairs(rows * 4), TypeError, "split_pairs(): row 1 is a dict"),
        (lambda: kudio.split_pairs(pairs, val_split=None), ValueError,
         "split_pairs(): val_split and test_split"),
        (lambda: kudio.make_gain_rule("logmmse", [("alpha", 0.9)]), kudio.FeatureError,
         "make_gain_rule(): settings is a dict"),
        (lambda: kudio.spectral_enhance(y, sr, noise_kwargs="alpha_d=0.9"), kudio.FeatureError,
         "spectral_enhance(): noise_kwargs is a dict"),
        (lambda: kudio.StreamEnhancer(sr, noise_kwargs="alpha_d=0.9"), kudio.FeatureError,
         "StreamEnhancer(): noise_kwargs is a dict"),
        (lambda: kudio.enhance_folder(tmp_path / "src", tmp_path / "e", noise_kwargs="x"),
         kudio.FeatureError, "enhance_folder(): noise_kwargs is a dict"),
        (lambda: kudio.srmr(y, sr, min_cf=None), ValueError, "srmr(): min_cf and max_cf"),
        (lambda: kudio.Synthesizer(tmp_path / "src", tmp_path / "src",
                                   out_path=str(tmp_path / "mix"), snr_ratio=None),
         ValueError, "Synthesizer(): snr_ratio values must be finite numbers"),
        (lambda: kudio.convert_folder(tmp_path / "src", None), ValueError,
         "convert_folder(): dst is the folder to write into, a path, got NoneType"),
        (lambda: kudio.enhance_folder(tmp_path / "src", None), ValueError,
         "enhance_folder(): dst is the folder to write into, a path, got NoneType"),
        (lambda: kudio.score(y, y, sr, 5), ValueError, "score(): metrics is a name"),
        (lambda: kudio.Standardizer.load(stats), ValueError,
         f"Could not read statistics file: {stats} (it is not an .npz"),
        (lambda: kudio.bss_eval(np.stack([y, y[::-1]]), np.stack([y, y[::-1]]),
                                permutation="ab"),
         ValueError, "bss_eval(): permutation has to hold"),
    ]


def test_the_usual_mistakes_are_said_in_kudios_words(tmp_path):
    """They came out as Python's, numpy's or the system's: 'asdict() should
    be called on dataclass instances', "unhashable type: 'dict'", 'Cannot
    load file containing pickled data'."""
    wrong = []
    for call, kind, start in _mistakes(tmp_path):
        try:
            call()
            wrong.append(f"{start!r}: returned")
        except Exception as e:                           # noqa: BLE001
            if not isinstance(e, kind) or not str(e).startswith(start):
                wrong.append(f"{start!r}: {type(e).__name__}: {str(e)[:100]}")
    assert not wrong, "\n".join(wrong)


def test_a_config_goes_into_a_folder_it_makes(tmp_path):
    """As save_labels does: [Errno 2] came out of open()."""
    path = tmp_path / "no" / "cfg.yaml"
    assert kudio.KudioConfig({"sr": 16000}).write_config(str(path))
    assert path.is_file()


# -- item 3: RuntimeError, and a file with no samples --------------------------

def test_the_buffers_runtime_errors_name_the_call():
    fetch = kudio.FetchBuffer(kudio.AudioBuffer(size=4))
    with pytest.raises(TimeoutError):
        fetch.get_data(1, timeout=0.05)
    with pytest.raises(RuntimeError, match=r"^FetchBuffer\.get_data\(\): runs once per "):
        fetch.get_data(1, timeout=0.05)


def test_a_second_capture_on_one_buffer_names_the_call():
    import threading
    import time
    buffer = kudio.AudioBuffer(size=10)
    first = threading.Thread(target=lambda: pytest.raises(
        TimeoutError, buffer.get_fixed_size_data, 3, timeout=1.0))
    first.start()
    time.sleep(0.2)
    with pytest.raises(RuntimeError, match=r"^AudioBuffer\.get_fixed_size_data\(\): a capture "):
        buffer.get_fixed_size_data(2, timeout=0.5)
    first.join()


def test_a_file_with_no_samples_is_named_and_not_said_to_be_trimmed(tmp_path):
    """It was 'empty after trimming', of no file, and before any trimming."""
    import numpy as np
    (tmp_path / "src").mkdir()
    kudio.save_wave(tmp_path / "src" / "empty.wav", np.zeros(0), 16000)
    kudio.save_wave(tmp_path / "src" / "a.wav", 0.1 * np.ones(1600), 16000)
    for trim_db in (30, None):
        result = kudio.convert_folder(tmp_path / "src", tmp_path / f"out{trim_db}",
                                      trim_db=trim_db)
        assert [(p.name, why) for p, why in result.failed] == [
            ("empty.wav", f"AudioIOError: convert_folder(): "
                          f"{tmp_path / 'src' / 'empty.wav'} holds no samples")]


# -- item 4: warnings in the name of the call made ------------------------------

def test_the_warnings_of_a_call_inside_are_said_in_the_name_of_the_call_made():
    import warnings
    import numpy as np
    sr = 16000
    ref = np.random.default_rng(0).standard_normal(8 * sr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kudio.align(ref, ref[sr:2 * sr], sr, min_correlation=0)
    said = [str(w.message) for w in caught]
    assert said and said[0].startswith("align(): deg is 1 s against 8 s of ref"), said
    pairs = [kudio.Pair("a.wav", "c.wav", "n", 5)] * 3 + [kudio.Pair("b.wav", "c.wav", "n", 5)]
    with pytest.warns(UserWarning, match=r"^split_pairs\(\): 2 of 4 row\(s\) repeat"):
        kudio.split_pairs(pairs, seed=0)
    with pytest.warns(UserWarning, match=r"^normalize_lufs\(\): -1\.0 LUFS puts the peak at"):
        kudio.normalize_lufs(0.5 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr), sr, -1.0)


# -- item 5: a file where a folder has to be made ------------------------------

def test_a_file_where_a_folder_above_has_to_be_made_is_said_to_be_one(tmp_path):
    """The system said [WinError 183] in the language Windows is set to, and
    save_wave's was not an AudioIOError."""
    import numpy as np
    sr = 16000
    y = 0.1 * np.ones(sr)
    notes = tmp_path / "notes"
    notes.write_text("keep me")
    (tmp_path / "src").mkdir()
    kudio.save_wave(tmp_path / "src" / "a.wav", y, sr)
    cases = [
        (lambda: kudio.save_wave(notes / "out.wav", y, sr), kudio.AudioIOError,
         f"Could not write audio file: {notes / 'out.wav'} ({notes} is a file, not a folder)"),
        (lambda: kudio.save_labels(notes / "l.txt", [kudio.Label(0.0, 1.0, "a")]),
         NotADirectoryError, "Could not write label file: "),
        (lambda: kudio.save_manifest(notes / "m.json", []), NotADirectoryError,
         "Could not write manifest: "),
        (lambda: kudio.KudioConfig({"sr": sr}).write_config(str(notes / "cfg.yaml")),
         NotADirectoryError, "Could not write config file: "),
        (lambda: kudio.Standardizer().fit(np.random.default_rng(0).standard_normal((10, 2))).save(
            notes / "stats"),
         NotADirectoryError, "Could not write statistics file: "),
        (lambda: kudio.check_file(notes / "x.wav"), kudio.AudioIOError,
         "Could not write audio file: "),
        (lambda: kudio.copy_waves(notes / "picked", tmp_path / "src"), ValueError,
         "copy_waves(): the folder to copy to, "),
        (lambda: kudio.convert_folder(tmp_path / "src", notes / "out"), ValueError,
         "convert_folder(): dst="),
        (lambda: kudio.enhance_folder(tmp_path / "src", notes / "out"), ValueError,
         "enhance_folder(): dst="),
        (lambda: kudio.Synthesizer(tmp_path / "src", tmp_path / "src",
                                   out_path=str(notes / "mixed")).syn(seed=0, is_pool=False),
         ValueError, "Synthesizer.syn(): out_path="),
    ]
    wrong = []
    for call, kind, start in cases:
        try:
            call()
            wrong.append(f"{start!r}: returned")
        except Exception as e:                           # noqa: BLE001
            text = str(e)
            if not (isinstance(e, kind) and text.startswith(start)
                    and f"{notes} is a file, not a folder" in text):
                wrong.append(f"{start!r}: {type(e).__name__}: {text[:120]}")
    assert not wrong, "\n".join(wrong)
    assert notes.read_text() == "keep me"
