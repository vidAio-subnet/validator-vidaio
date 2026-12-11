"""The item binding of an audit bundle: the dubbing language beside the other tracks'
parameters, without a byte moving in theirs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vidaio.audit import CompetitionItemBinding

BASE = dict(item_index=0, input_sha256="1" * 64, reference_sha256="2" * 64, item_commitment="3" * 64)


def test_a_dubbing_binding_carries_its_language_and_nothing_of_another_track():
    binding = CompetitionItemBinding(**BASE, dubbing_language="pt")
    assert binding.kind == "dubbing"
    assert binding.model_dump(mode="json") == {**BASE, "dubbing_language": "pt"}
    assert CompetitionItemBinding.model_validate(binding.model_dump(mode="json")) == binding


def test_the_other_tracks_bindings_have_the_bytes_they_had():
    # the canonical shape of each existing kind, key for key: no language key appears
    assert CompetitionItemBinding(**BASE, frame_factor=2).model_dump(mode="json") == {
        **BASE, "frame_factor": 2
    }  # fmt: skip
    assert CompetitionItemBinding(**BASE, mask_stream_index=1).model_dump(mode="json") == {
        **BASE, "mask_stream_index": 1
    }  # fmt: skip
    assert CompetitionItemBinding(**BASE, upscale_factor=4).model_dump(mode="json") == {
        **BASE, "upscale_factor": 4
    }  # fmt: skip
    assert CompetitionItemBinding(
        **BASE, upscale_factor=2, target_width=1920, target_height=1080
    ).model_dump(mode="json") == {**BASE, "upscale_factor": 2, "target_width": 1920, "target_height": 1080}
    assert CompetitionItemBinding(**BASE, frame_factor=2).kind == "interpolation"


def test_a_binding_is_of_exactly_one_track():
    with pytest.raises(ValidationError, match="exactly one"):
        CompetitionItemBinding(**BASE)
    with pytest.raises(ValidationError, match="exactly one"):
        CompetitionItemBinding(**BASE, dubbing_language="es", frame_factor=2)
    with pytest.raises(ValidationError, match="target geometry"):
        CompetitionItemBinding(**BASE, dubbing_language="es", target_width=10, target_height=10)
    with pytest.raises(ValidationError, match="distinct"):
        CompetitionItemBinding(**{**BASE, "reference_sha256": "1" * 64}, dubbing_language="es")
