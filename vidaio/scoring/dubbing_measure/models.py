# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""The four models behind the measures, each pinned to one published file.

All of them run on the CPU. Every weight file is checked against the hash
written here before it is used, so two machines that ran this code read
with the same weights or stop. Three are downloaded; the speech detector's
file comes inside the faster-whisper package and is checked where it lies.
UTMOS22's code (not its weights) is fetched by torch.hub at a pinned commit;
a copy of that commit already in torch.hub's folder is used as it is.

    what it measures        model                         licence      size
    words, language         Whisper large-v3              MIT          3.1 GB
                            (faster-whisper conversion)
    where the speech is     Silero VAD v6                 MIT          in faster-whisper
    whose voice             CAM++ speaker embedding       Apache-2.0   28 MB
    how clean the speech    UTMOS22 strong learner        MIT          411 MB

Changing a pin (a revision, a hash, a package version) changes the numbers:
make sample/tos/measures.json again, update the table in README.md ("Models
and licences") and check the new file's licence (AGENTS.md, "Recipes").
"""
import hashlib
import platform
import time
import warnings
from pathlib import Path

import numpy as np

from .sound import SR16

WHISPER = {
    "repo": "Systran/faster-whisper-large-v3",
    "revision": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "licence": "MIT",
    # sha256 of the weights; git blob ids of the small files beside them
    "sha256": {"model.bin": "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"},
    "blob": {"config.json": "75336feae814999bae6ccccdecf177639ffc6f9d",
             "preprocessor_config.json": "931c77a740890c46365c7ae0c9d350ba3cca908f",
             "tokenizer.json": "3a5e2ba63acdcac9a19ba56cf9bd27f185bfff61",
             "vocabulary.json": "0adcd01e7c237205d593b707e66dd5d7bc785d2d"},
}
CAMPPLUS = {
    "repo": "FunAudioLLM/CosyVoice2-0.5B",
    "revision": "eec1ae6c79877dbd9379285cf8789c9e0879293d",
    "file": "campplus.onnx",
    "licence": "Apache-2.0",
    "sha256": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
}
UTMOS = {
    "repo": "tarepan/SpeechMOS",
    "commit": "ed25eacbfa42b99156c36ebec67a733b5dbb9b79",      # the tag v1.2.0
    "entry": "utmos22_strong",
    "licence": "MIT",
    "weights": "utmos22_strong_step7459_v1.pt",
    "url": "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt",
    "sha256": "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff",
}
VAD = {
    "package": "faster-whisper",                # the file is in the package's assets folder
    "file": "silero_vad_v6.onnx",
    "licence": "MIT",
    "sha256": "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2",
}
COMPUTE = ("int8", "float32")


class WrongFile(RuntimeError):
    """A model file whose hash is not the pinned one. The run stops: numbers
    made with other weights are numbers nobody else can reproduce."""


def _sha256(path) -> str:
    """SHA-256 of a file, as hex."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _git_blob(path) -> str:
    """The id git gives a file's content (SHA-1 over a "blob" header and the
    bytes): what Hugging Face lists for a repository's small files."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _check(path, want, how=_sha256):
    """Stop with WrongFile unless the file's hash, taken by `how`, is `want`."""
    got = how(path)
    if got != want:
        raise WrongFile(f"{path} is not the pinned file: its hash is {got}, expected {want}")


def _cpu() -> dict:
    """The machine, for the output's tool block: architecture, CPU model and
    the instruction sets that decide which arithmetic path the libraries take.
    Read from /proc/cpuinfo, so Linux only; elsewhere machine and system."""
    out = {"machine": platform.machine(), "system": platform.system()}
    try:
        with open("/proc/cpuinfo") as f:
            info = f.read()
        for line in info.splitlines():
            if line.startswith("model name"):
                out["model"] = line.split(":", 1)[1].strip()
                break
        flags = next((ln.split(":", 1)[1].split() for ln in info.splitlines() if ln.startswith("flags")), [])
        out["instruction_sets"] = [f for f in ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512_vnni",
                                               "avx_vnni", "amx_int8") if f in flags]
    except OSError:
        pass
    return out


def _versions() -> dict:
    """Python's version and each package's, for the tool block; None for a
    package that is not installed."""
    from importlib import metadata
    out = {"python": platform.python_version()}
    for name in ("faster-whisper", "ctranslate2", "torch", "torchaudio", "onnxruntime", "numpy", "soxr",
                 "soundfile", "pyloudnorm"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


class Models:
    """Loads each model the first time it is asked for.

    compute   how Whisper's weights are held: "int8" (the quicker one: a run
              of the sample peaks at 4.5 GB of memory) or "float32" (8.1 GB,
              about twice the time; it read the same when the CPU's
              instruction set was capped, int8 did not: README.md, "The same
              numbers on every machine")
    threads   CPU threads for every model
    root      a folder that holds the model files; without it they go to the
              usual caches of huggingface_hub and torch.hub
    log       called with one line of text when there is something to say

    Every measure that needs a model is a method here (speech, hear, language,
    embed, quality), so a test can stand in for the whole class
    (tests/test_measure.py, StandIns). `calls` and `seconds` count what each
    measure cost, and describe() puts them in the output.
    """

    def __init__(self, compute="int8", threads=8, root=None, log=None):
        if compute not in COMPUTE:
            raise ValueError(f"compute is one of {COMPUTE}")
        self.compute, self.threads = compute, int(threads)
        self.root = Path(root).expanduser().resolve() if root else None
        self.log = log or (lambda *_a: None)
        self._whisper = self._campplus = self._utmos = None
        self._vad_checked = False
        self.calls = {"hear": 0, "language": 0, "voice": 0, "quality": 0}
        self.seconds = {"hear": 0.0, "language": 0.0, "voice": 0.0, "quality": 0.0, "load": 0.0}

    # ------------------------------------------------------------ files

    def _hf_cache(self):
        """Where huggingface_hub keeps its files: under `root`, or None for its own default."""
        return str(self.root / "huggingface") if self.root else None

    def whisper_dir(self) -> Path:
        """The folder with Whisper's files at the pinned revision: downloaded
        when missing, every file checked each time."""
        from huggingface_hub import snapshot_download
        names = list(WHISPER["sha256"]) + list(WHISPER["blob"])
        d = Path(snapshot_download(WHISPER["repo"], revision=WHISPER["revision"], allow_patterns=names,
                                   cache_dir=self._hf_cache()))
        for name, want in WHISPER["sha256"].items():
            _check(d / name, want)
        for name, want in WHISPER["blob"].items():
            _check(d / name, want, _git_blob)
        return d

    def campplus_file(self) -> Path:
        """The CAM++ file at the pinned revision: downloaded when missing, checked each time."""
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(CAMPPLUS["repo"], CAMPPLUS["file"], revision=CAMPPLUS["revision"],
                                 cache_dir=self._hf_cache()))
        _check(p, CAMPPLUS["sha256"])
        return p

    def vad_file(self) -> Path:
        """Silero VAD's file inside the installed faster-whisper package, checked."""
        from faster_whisper.utils import get_assets_path
        p = Path(get_assets_path()) / VAD["file"]
        if not p.is_file():
            raise WrongFile(f"{p} is missing: this faster-whisper is not the pinned version")
        _check(p, VAD["sha256"])
        self._vad_checked = True
        return p

    def utmos_files(self) -> tuple[str, bool]:
        """(what torch.hub loads, whether it is a local folder); the weights
        are fetched and checked first, so nothing unchecked is unpickled."""
        import torch
        if self.root:
            torch.hub.set_dir(str(self.root / "torch"))
        hub = Path(torch.hub.get_dir())
        weights = hub / "checkpoints" / UTMOS["weights"]
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            self.log(f"fetching {UTMOS['weights']}")
            torch.hub.download_url_to_file(UTMOS["url"], str(weights), progress=False)
        _check(weights, UTMOS["sha256"])
        code = hub / f"{UTMOS['repo'].replace('/', '_')}_{UTMOS['commit']}"
        if code.is_dir():
            return str(code), True
        return f"{UTMOS['repo']}:{UTMOS['commit']}", False

    def fetch(self):
        """Download every file and check it. Run once, with the network."""
        self.whisper_dir()
        self.vad_file()
        self.campplus_file()
        _ = self.utmos          # its code comes with the first load

    # ------------------------------------------------------------ models

    @property
    def whisper(self):
        """The Whisper model (faster-whisper on CTranslate2), loaded on first use."""
        if self._whisper is None:
            t = time.monotonic()
            import ctranslate2
            from faster_whisper import WhisperModel
            ctranslate2.set_random_seed(0)
            self._whisper = WhisperModel(str(self.whisper_dir()), device="cpu", compute_type=self.compute,
                                         cpu_threads=self.threads, num_workers=1)
            self.seconds["load"] += time.monotonic() - t
            self.log(f"Whisper large-v3 loaded ({self.compute}, {self.threads} threads)")
        return self._whisper

    @property
    def campplus(self):
        """The CAM++ session (onnxruntime, CPU provider only), loaded on first use."""
        if self._campplus is None:
            t = time.monotonic()
            import onnxruntime
            opt = onnxruntime.SessionOptions()
            opt.intra_op_num_threads = self.threads
            opt.inter_op_num_threads = 1
            self._campplus = onnxruntime.InferenceSession(str(self.campplus_file()), sess_options=opt,
                                                          providers=["CPUExecutionProvider"])
            self.seconds["load"] += time.monotonic() - t
        return self._campplus

    @property
    def utmos(self):
        """The UTMOS22 model through torch.hub, loaded on first use: from the
        local copy of the pinned commit when there is one, else from GitHub."""
        if self._utmos is None:
            t = time.monotonic()
            import torch
            torch.set_num_threads(self.threads)
            where, local = self.utmos_files()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)      # a deprecation inside the model's code
                if local:
                    m = torch.hub.load(where, UTMOS["entry"], source="local", progress=False)
                else:
                    m = torch.hub.load(where, UTMOS["entry"], trust_repo=True, skip_validation=True,
                                       verbose=False, progress=False)
            self._utmos = m.eval()
            self.seconds["load"] += time.monotonic() - t
        return self._utmos

    # ------------------------------------------------------------ measures

    def speech(self, x16) -> list[tuple[float, float]]:
        """Where there is speech, in seconds (Silero VAD)."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        if len(x16) < int(0.1 * SR16):
            return []
        if not self._vad_checked:
            self.vad_file()
        ts = get_speech_timestamps(np.asarray(x16, dtype=np.float32),
                                   VadOptions(min_silence_duration_ms=150, speech_pad_ms=30,
                                              min_speech_duration_ms=80))
        return [(t["start"] / SR16, t["end"] / SR16) for t in ts]

    def hear(self, x16, lang) -> str:
        """What Whisper reads in one cut, told the language. One pass: beam 5,
        temperature 0 and no retry at a higher temperature, so the same cut
        reads the same every time."""
        if len(x16) < int(0.15 * SR16):
            return ""
        t = time.monotonic()
        segs, _info = self.whisper.transcribe(np.asarray(x16, dtype=np.float32), task="transcribe",
                                              language=lang, beam_size=5, temperature=0.0,
                                              vad_filter=False, condition_on_previous_text=False)
        text = ("" if lang in ("ja", "zh", "th") else " ").join(s.text.strip() for s in segs).strip()
        self.calls["hear"] += 1
        self.seconds["hear"] += time.monotonic() - t
        return text

    def language(self, x16) -> tuple[str, float]:
        """(language Whisper takes the cut for, its probability)."""
        t = time.monotonic()
        lang, p, _all = self.whisper.detect_language(audio=np.asarray(x16, dtype=np.float32))
        self.calls["language"] += 1
        self.seconds["language"] += time.monotonic() - t
        return lang, float(p)

    def embed(self, x16):
        """CAM++ speaker embedding of one cut, unit length (80 mel bins,
        mean-normalised, as the model was trained)."""
        import torch
        import torchaudio.compliance.kaldi as kaldi
        t = time.monotonic()
        wave = torch.from_numpy(np.asarray(x16, dtype=np.float32)).unsqueeze(0)
        feat = kaldi.fbank(wave, num_mel_bins=80, dither=0, sample_frequency=SR16)
        feat = feat - feat.mean(dim=0, keepdim=True)
        session = self.campplus
        e = session.run(None, {session.get_inputs()[0].name: feat.unsqueeze(0).numpy()})[0].flatten()
        e = e.astype(np.float64)
        self.calls["voice"] += 1
        self.seconds["voice"] += time.monotonic() - t
        return e / (np.linalg.norm(e) + 1e-12)

    def quality(self, x16) -> float:
        """UTMOS22's predicted listener rating of one cut, 1 to 5."""
        import torch
        t = time.monotonic()
        model = self.utmos
        with torch.no_grad():
            v = float(model(torch.from_numpy(np.asarray(x16, dtype=np.float32)).unsqueeze(0), SR16))
        self.calls["quality"] += 1
        self.seconds["quality"] += time.monotonic() - t
        return v

    def describe(self) -> dict:
        """What ran, for the output's tool block: precision, threads, the
        pinned models, package versions, the CPU, and how often and for how
        long each measure was called."""
        return {"compute": self.compute, "threads": self.threads,
                "models": {"whisper": {k: WHISPER[k] for k in ("repo", "revision", "licence")},
                           "campplus": {k: CAMPPLUS[k] for k in ("repo", "revision", "file", "sha256", "licence")},
                           "utmos": {k: UTMOS[k] for k in ("repo", "commit", "weights", "sha256", "licence")}},
                "versions": _versions(), "cpu": _cpu(),
                "calls": dict(self.calls), "seconds": {k: round(v, 1) for k, v in self.seconds.items()}}

