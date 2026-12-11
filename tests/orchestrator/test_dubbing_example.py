"""The dubbing example entry: it passes the entry pre-check, its own self-test, and the
validator's pipeline end to end (served bundle in, voice track out, a scored packet).
It writes silence, so the packet's score is 0: the smallest thing that honours the
contract."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scoring_worker.dubbing_support import (
    CLIP_SECONDS,
    RULES,
    dubbing_backends,
    ingest,
    score_params,
    sha256_of,
)
from vidaio.scoring import ScoringConfig
from vidaio.scoring.dubbing_audio import wav_info
from vidaio.scoring_worker import ScoringWorkerConfig
from vidaio.scoring_worker.dubbing_pipeline import FfmpegAudioDecoder
from vidaio.scoring_worker.service import _score_sync
from vidaio.services.protocol import ScoreRequest

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = shutil.which("ffmpeg")
EXAMPLE = ROOT / "examples" / "competition_contenders" / "dubbing_example"

_spec = importlib.util.spec_from_file_location(
    "competition_precheck", ROOT / "scripts" / "competition_precheck.py"
)
precheck = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(precheck)


def test_the_example_passes_the_entry_precheck() -> None:
    assert precheck.main([str(EXAMPLE)]) == 0
    # it carries its licence files, so it is a valid start where they are required
    assert precheck.main([str(EXAMPLE), "--commercial"]) == 0


def test_the_examples_own_self_test_passes() -> None:
    done = subprocess.run([sys.executable, str(EXAMPLE / "test_local.py")],
                          capture_output=True, text=True, timeout=120)  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "contract ok" in done.stdout
    assert "the item was in the form the evaluator mounts" in done.stdout


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")
@pytest.mark.parametrize("shape", [dict(video=True), dict(per_speaker=True)])
def test_the_example_honours_the_contract_and_scores_zero(tmp_path: Path, shape) -> None:
    # an item as the evaluator mounts it: the served bundle, named by its sha256, alone
    # in the input folder. The worker decodes with ffmpeg, as shipped: the example
    # writes 16-bit PCM
    backends = dubbing_backends(tmp_path / "tool", decoder=FfmpegAudioDecoder(FFMPEG, timeout=60.0))
    rules = RULES
    if shape.get("per_speaker"):
        # quiet per-speaker stems: the voice held against the original's own value
        from vidaio.scoring.dubbing_formula import AspectRule, DubbingRules, LineCheck

        rules = DubbingRules(
            aspects=(RULES.aspects[0],
                     AspectRule(name="voice", checks=(LineCheck(value="voice.own", min_vs_original=-0.02,
                                                              original_min=0.0, original_max=1.0),)),
                     RULES.aspects[2]),
            track=RULES.track,
        )  # fmt: skip
    item = ingest(tmp_path / "item", backends.dubbing, rules=rules, **shape).files
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    inputs.mkdir()
    outputs.mkdir()
    shutil.copyfile(item.served_path, inputs / item.served_sha256)
    env = {**os.environ, "CONTENDER_APP_DIR": str(EXAMPLE), "PYTHON": sys.executable}
    done = subprocess.run(["/bin/sh", str(EXAMPLE / "run.sh"), str(inputs), str(outputs)],
                          capture_output=True, text=True, timeout=120, env=env)  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "1 done, 0 failed, 0 skipped" in done.stderr

    # one output under the item's name: a track as long as the clip, and nothing else
    assert [p.name for p in outputs.iterdir()] == [item.served_sha256]
    voice = outputs / item.served_sha256
    info = wav_info(voice)
    assert (info.rate, info.channels, info.seconds) == (48000, 1, CLIP_SECONDS)
    assert oct(voice.stat().st_mode & 0o777) == "0o644"

    # through the validator's pipeline: decoded, measured, scored. Silence is not a
    # refusal and not a failure code: it is measured, and every worded line fails
    config = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "work", request_timeout=60.0)
    request = ScoreRequest(
        track="dubbing", challenge_id="chal-dubbing-example", item_id=item.served_sha256,
        miner_hotkey="hk-example",
        reference_path=str(item.scoring_path), reference_digest=sha256_of(item.scoring_path),
        miner_input_path=str(item.served_path), miner_input_digest=sha256_of(item.served_path),
        output_path=str(voice), output_digest=sha256_of(voice),
        params=score_params(backends, rules=rules),
    )  # fmt: skip
    packet = _score_sync(request, config, ScoringConfig(), backends, "example-scorer")
    assert packet.gate_passed and packet.violations == [] and packet.score == 0.0
    assert packet.breakdown.violations == ()  # the right length, nothing outside the lines
    assert [(a.name, a.applicable, a.passed) for a in packet.breakdown.aspects] == [
        ("words", 3, 0), ("voice", 2, 0), ("cries", 1, 1)
    ]  # fmt: skip


def test_a_bundle_with_anything_else_in_it_is_not_unpacked(tmp_path: Path) -> None:
    # the example takes the plain files a bundle may hold and nothing else: a path that
    # leaves its folder, or a link, stops the item (and only the item)
    import io
    import tarfile

    spec = importlib.util.spec_from_file_location("dubbing_example", EXAMPLE / "dubbing_example.py")
    example = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(example)
    for name, kind in (("../escape.wav", tarfile.REGTYPE), ("script.json", tarfile.SYMTYPE)):
        bundle = tmp_path / f"bad-{kind.decode()}.tar"
        with tarfile.open(bundle, "w:") as archive:
            info = tarfile.TarInfo(name)
            info.type, info.linkname = kind, "/etc/passwd"
            archive.addfile(info, io.BytesIO(b""))
        folder = tmp_path / f"out-{kind.decode()}"
        folder.mkdir()
        with pytest.raises(ValueError, match="unexpected member"):
            example.open_item(str(bundle), str(folder))
        assert list(folder.iterdir()) == [] and not (tmp_path / "escape.wav").exists()
