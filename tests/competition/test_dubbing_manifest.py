"""A dubbing competition as a manifest: the rule set, the languages, the speed term's
unit, and item commitments over an item's two bundles."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from vidaio.competition import (
    CompetitionConfig,
    CompetitionManifest,
    LifecycleEngine,
    dubbing_item_commitment,
    interpolation_item_commitment,
    migrate,
)
from vidaio.competition import repository as repo
from vidaio.competition.economic_result import speed_adjusted_score, speed_score
from vidaio.competition.item_commitment import DUBBING_BUNDLE_VERSION, SEALED_REFERENCE_TRACKS
from vidaio.competition.manifest import ManifestBoundsError, validate_against_config
from vidaio.core import connect
from vidaio.epoch.log import CompetitionAuditItem, CompetitionRulesInput
from vidaio.scoring.dubbing_formula import AUDIT_MAX_FLIPS_CEILING, AUDIT_TOLERANCE_CEILING
from vidaio.scoring.dubbing_item import BUNDLE_VERSION

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
COMPETITION_ID = "comp-dubbing-manifest"
RULES = {
    "aspects": [
        {"name": "words", "checks": [{"value": "words.sim", "min": 0.8}]},
        {"name": "voice", "checks": [{"value": "voice.own", "min": 0.5}]},
    ],
    "track": {"max_length_difference_seconds": 0.05, "max_speech_outside_lines_seconds": 0.5},
}
RUNTIME = "c" * 64
SERVED = ("1" * 64, "3" * 64)
SCORING = ("2" * 64, "4" * 64)
LANGUAGES = ("es", "pt")
RESULT_RULES = {"crown_margin": 0.05, "crown_min_score": 0.7, "podium_min_score": 0.3}
SPEED = {"speed_weight": 0.2, "speed_fast_spf": 1.0, "speed_slow_spf": 30.0, "speed_clip_seconds": 90.5}
RESOURCES = {"cpu": 16.0, "memory_mb": 65536, "batch_timeout_seconds": 3600}


def commitments(languages=LANGUAGES, competition_id=COMPETITION_ID) -> list[str]:
    return [
        dubbing_item_commitment(
            competition_id=competition_id,
            item_index=index,
            input_sha256=SERVED[index],
            reference_sha256=SCORING[index],
            language=language,
        )
        for index, language in enumerate(languages)
    ]


def manifest_payload(**changes) -> dict:
    payload = {
        "competition_id": COMPETITION_ID,
        "track": "dubbing",
        "start_time": T0 + timedelta(hours=1),
        "enrollment_deadline": T0 + timedelta(hours=2),
        "finalization_time": T0 + timedelta(hours=3),
        "end_time": T0 + timedelta(hours=4),
        "minimum_alpha_stake": 1.0,
        "scoring_factors": {"quality": 1.0, "cost_efficiency": 0.0, "length_coverage": 0.0},
        "vmaf_threshold": 90.0,
        "sealed_vmaf_variants": [90.0],
        "allowed_gpus": ["L4"],
        "evaluation_item_commitments": commitments(),
        "evaluation_batch_size": {"min": 1, "max": 1},
        "scoring_seed_commitment": "a" * 64,
        "container_size_limit_gb": 25.0,
        "scoring_version": "scorer-under-test",
        "result_rules": RESULT_RULES,
        "dubbing": dubbing_block(),
    }
    payload.update(changes)
    return payload


def manifest(**changes) -> CompetitionManifest:
    return CompetitionManifest.model_validate(manifest_payload(**changes))


def dubbing_block(**changes) -> dict:
    return {
        "rules": RULES,
        "languages": list(LANGUAGES),
        "measure_runtime": RUNTIME,
        "original_max_failed_share": 0.1,
        **changes,
    }


def rules_with(*checks: dict) -> dict:
    return {**RULES, "aspects": [{"name": "words", "checks": list(checks)}]}


# --- the manifest ---------------------------------------------------------------------


def test_a_dubbing_manifest_anchors_the_rules_the_languages_and_the_runtime():
    m = manifest()
    assert m.track == "dubbing" and m.dubbing is not None
    assert m.dubbing.languages == LANGUAGES
    assert m.dubbing.measure_runtime == RUNTIME
    assert [a.name for a in m.dubbing.rules.aspects] == ["words", "voice"]
    # wordless lines keep the actor's own sound unless the manifest says otherwise
    assert m.dubbing.keep_original_nonverbal is True
    canonical = json.loads(m.canonical_json())
    assert canonical["dubbing"]["keep_original_nonverbal"] is True
    # a check is a value and the limits it is held to: fixed ones, and ones against the
    # item's own original
    assert canonical["dubbing"]["rules"]["aspects"][0]["checks"][0] == {
        "value": "words.sim", "min": 0.8, "max": None,
        "min_vs_original": None, "max_vs_original": None,
        "min_ratio_to_original": None, "max_ratio_to_original": None,
        "original_min": None, "original_max": None, "must_apply": False,
    }  # fmt: skip
    assert canonical["dubbing"]["rules"]["aspects"][0]["gate"] is False
    # what the rules were held to, and how an audit compares: all of it anchored
    assert canonical["dubbing"]["original_max_failed_share"] == 0.1
    assert canonical["dubbing"]["audit_tolerances"] == {} and canonical["dubbing"]["audit_max_flips"] == 0
    # the manifest re-reads from its own canonical bytes to the same digest
    assert CompetitionManifest.model_validate_json(m.canonical_json()).manifest_digest() == m.manifest_digest()


@pytest.mark.parametrize(
    "change",
    [
        dubbing_block(keep_original_nonverbal=False),
        dubbing_block(measure_runtime="d" * 64),
        dubbing_block(original_max_failed_share=0.2),
        dubbing_block(audit_tolerances={"voice.own": 0.001}),
        dubbing_block(audit_max_flips=1),
        dubbing_block(rules=rules_with(
            {"value": "words.sim", "min": 0.8, "min_vs_original": -0.1,
             "original_min": 0.5, "original_max": 1.0}
        )),
        dubbing_block(rules=rules_with({"value": "words.sim", "min": 0.8, "must_apply": True})),
        # a fixed limit read only where the original's own value is believed
        dubbing_block(rules=rules_with(
            {"value": "words.sim", "min": 0.8, "original_min": 0.5, "original_max": 1.0}
        )),
        dubbing_block(rules={**RULES, "aspects": [{**RULES["aspects"][0], "gate": True}, RULES["aspects"][1]]}),
        dubbing_block(rules={**RULES, "track": {**RULES["track"], "max_length_difference_seconds": 0.1}}),
        dubbing_block(
            rules={**RULES, "aspects": [{"name": "words", "checks": [{"value": "words.sim", "min": 0.81}]}]}
        ),
    ],
)
def test_every_value_of_the_dubbing_block_is_under_the_digest(change):
    assert manifest(dubbing=change).manifest_digest() != manifest().manifest_digest()


def test_the_languages_are_under_the_digest_twice():
    # in the clear in the block, and bound into each item's commitment
    other = manifest(
        dubbing=dubbing_block(languages=["es", "fr"]),
        evaluation_item_commitments=commitments(("es", "fr")),
    )
    assert other.manifest_digest() != manifest().manifest_digest()
    assert other.evaluation_item_commitments[0] == manifest().evaluation_item_commitments[0]
    assert other.evaluation_item_commitments[1] != manifest().evaluation_item_commitments[1]


def test_there_are_no_default_rules():
    block = dubbing_block()
    del block["rules"]
    with pytest.raises(ValidationError, match="rules"):
        manifest(dubbing=block)
    with pytest.raises(ValidationError):
        manifest(dubbing=dubbing_block(rules={"aspects": [], "track": RULES["track"]}))
    with pytest.raises(ValidationError):
        manifest(dubbing=dubbing_block(rules={"aspects": RULES["aspects"]}))  # no track limits
    for required in ("measure_runtime", "original_max_failed_share"):
        block = dubbing_block()
        del block[required]
        with pytest.raises(ValidationError, match=required):
            manifest(dubbing=block)
    for share in (1.0, -0.1, float("nan")):
        with pytest.raises(ValidationError):
            manifest(dubbing=dubbing_block(original_max_failed_share=share))


@pytest.mark.parametrize(
    ("check", "message"),
    [
        ({"value": "words.sim"}, "has no limit"),
        # limits no value can break: a check that cannot fail decides nothing
        ({"value": "words.sim", "min": 0.0}, "cannot fail"),
        ({"value": "words.sim", "max": 1.0}, "cannot fail"),
        ({"value": "speech", "min": 0}, "cannot fail"),
        ({"value": "copy", "max": 1}, "cannot fail"),
        ({"value": "words.sim", "min": 0.9, "max": 0.1}, "min"),
        ({"value": "words.sim", "min": 0.8, "missing": "skip"}, "missing"),
        ({"value": "volume", "min": 0.8}, "volume"),
        ({"value": "quality", "min_ratio_to_original": -1.0}, "ratio"),
    ],
)
def test_a_check_that_cannot_decide_anything_is_refused(check, message):
    with pytest.raises(ValidationError, match=message):
        manifest(dubbing=dubbing_block(rules=rules_with(check)))


def test_limits_against_the_original_are_manifest_data_like_the_fixed_ones():
    # a limit against the original states the range the original's own value has to lie
    # in for the comparison to mean anything
    relative = rules_with(
        {"value": "words.sim", "min": 0.5, "min_vs_original": -0.1,
         "original_min": 0.6, "original_max": 1.0},
        {"value": "quality", "min_ratio_to_original": 0.8, "original_min": 1.0, "original_max": 5.0},
        {"value": "hf", "min_vs_original": -6.0, "max_vs_original": 6.0,
         "original_min": -60.0, "original_max": 0.0},
    )  # fmt: skip
    m = manifest(dubbing=dubbing_block(rules=relative))
    checks = m.dubbing.rules.aspects[0].checks
    assert (checks[0].min, checks[0].min_vs_original) == (0.5, -0.1)
    assert (checks[0].original_min, checks[0].original_max) == (0.6, 1.0)
    assert checks[1].min_ratio_to_original == 0.8 and checks[1].min is None
    assert (checks[2].min_vs_original, checks[2].max_vs_original) == (-6.0, 6.0)
    assert CompetitionManifest.model_validate_json(m.canonical_json()).manifest_digest() == m.manifest_digest()
    # the range is under the digest like every limit
    moved = rules_with(
        {"value": "words.sim", "min": 0.5, "min_vs_original": -0.1,
         "original_min": 0.7, "original_max": 1.0},
        *relative["aspects"][0]["checks"][1:],
    )  # fmt: skip
    assert manifest(dubbing=dubbing_block(rules=moved)).manifest_digest() != m.manifest_digest()
    # without the range a limit against the original is refused; so are a range with no
    # limit, one end of a range, and a range no value lies in
    for bad in (
        {"value": "quality", "min_ratio_to_original": 0.8},
        {"value": "quality", "min_ratio_to_original": 0.8, "original_min": 1.0},
        {"value": "quality", "original_min": 1.0, "original_max": 5.0},
        {"value": "quality", "min": 3.0, "original_min": 1.0},
        {"value": "quality", "min": 3.0, "original_min": 5.0, "original_max": 1.0},
    ):
        with pytest.raises(ValidationError):
            manifest(dubbing=dubbing_block(rules=rules_with(bad)))
    # a fixed limit may state the range too: where the original's own value lies outside
    # it the check is left out, and no limit against the original has to be invented
    ranged = manifest(dubbing=dubbing_block(rules=rules_with(
        {"value": "quality", "min": 3.0, "original_min": 1.0, "original_max": 5.0}
    )))  # fmt: skip
    check = ranged.dubbing.rules.aspects[0].checks[0]
    assert (check.min, check.original_min, check.original_max, check.relative) == (3.0, 1.0, 5.0, False)
    assert CompetitionManifest.model_validate_json(ranged.canonical_json()).manifest_digest() == ranged.manifest_digest()


def test_a_gate_aspect_and_a_check_that_must_apply_are_manifest_data():
    gated = {
        **RULES,
        "aspects": [
            {"name": "said", "gate": True, "checks": [
                {"value": "words.sim", "min": 0.8},
                {"value": "language.match", "min": 1.0, "must_apply": True},
            ]},
            {"name": "voice", "checks": [{"value": "voice.own", "min": 0.5}]},
        ],
    }  # fmt: skip
    m = manifest(dubbing=dubbing_block(rules=gated))
    said = m.dubbing.rules.aspects[0]
    assert said.gate is True and said.checks[1].must_apply is True
    assert m.dubbing.rules.aspects[1].gate is False
    assert m.manifest_digest() != manifest().manifest_digest()
    ungated = {**gated, "aspects": [{**gated["aspects"][0], "gate": False}, gated["aspects"][1]]}
    assert manifest(dubbing=dubbing_block(rules=ungated)).manifest_digest() != m.manifest_digest()


def test_audit_tolerances_are_stated_per_value_or_not_at_all():
    stated = manifest(dubbing=dubbing_block(
        audit_tolerances={"voice.own": 0.0015, "track.length_difference_seconds": 0.001},
        audit_max_flips=2,
    ))  # fmt: skip
    assert stated.dubbing.audit_tolerances == {
        "track.length_difference_seconds": 0.001, "voice.own": 0.0015
    }  # fmt: skip
    assert stated.dubbing.audit_max_flips == 2
    for bad in ({"loudness": 0.1}, {"voice.own": -0.1}, {"voice.own": float("inf")},
                {"length_difference_seconds": 0.001}):  # fmt: skip
        with pytest.raises(ValidationError):
            manifest(dubbing=dubbing_block(audit_tolerances=bad))
    with pytest.raises(ValidationError):
        manifest(dubbing=dubbing_block(audit_max_flips=-1))


def test_a_tolerance_and_a_flip_cap_have_ceilings():
    # a tolerance is room for the validator as much as for the auditor: a manifest
    # cannot state one that would let a packet say anything
    manifest(dubbing=dubbing_block(
        audit_tolerances={"voice.own": AUDIT_TOLERANCE_CEILING}, audit_max_flips=AUDIT_MAX_FLIPS_CEILING
    ))  # fmt: skip
    with pytest.raises(ValidationError, match="over the ceiling"):
        manifest(dubbing=dubbing_block(audit_tolerances={"voice.own": AUDIT_TOLERANCE_CEILING * 1.01}))
    with pytest.raises(ValidationError, match="over the ceiling"):
        manifest(dubbing=dubbing_block(audit_tolerances={"quality": 0.5, "voice.own": 0.2}))
    with pytest.raises(ValidationError, match="audit_max_flips"):
        manifest(dubbing=dubbing_block(audit_max_flips=AUDIT_MAX_FLIPS_CEILING + 1))
    with pytest.raises(ValidationError, match="audit_max_flips"):
        manifest(dubbing=dubbing_block(audit_max_flips=50))


# --- the switch -----------------------------------------------------------------------


def test_the_track_is_switched_off_until_the_config_says_otherwise():
    # a manifest of the track is well formed, and no competition can be made of it: the
    # podium is to come from a listening round, and without one a dubbing competition
    # would rank and pay on the automatic score alone
    assert CompetitionConfig().dubbing_enabled is False
    with pytest.raises(ManifestBoundsError, match="dubbing track is switched off"):
        validate_against_config(manifest(), CompetitionConfig())
    validate_against_config(manifest(), CompetitionConfig(dubbing_enabled=True))
    # the switch is about this track only
    commitment = interpolation_item_commitment(
        competition_id=COMPETITION_ID, item_index=0, input_sha256="1" * 64, reference_sha256="2" * 64
    )
    other = manifest(track="interpolation", dubbing=None, evaluation_item_commitments=[commitment])
    validate_against_config(other, CompetitionConfig())


def test_no_dubbing_competition_is_created_while_the_track_is_off():
    conn = connect(":memory:")
    migrate(conn)
    with pytest.raises(ManifestBoundsError, match="dubbing track is switched off"):
        LifecycleEngine().create_competition(conn, manifest(), T0)
    assert repo.get_competition(conn, COMPETITION_ID) is None
    LifecycleEngine(CompetitionConfig(dubbing_enabled=True)).create_competition(conn, manifest(), T0)
    assert repo.get_competition(conn, COMPETITION_ID) is not None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dubbing": None}, "dubbing block is set exactly when"),
        ({"track": "interpolation"}, "dubbing block is set exactly when"),
        ({"dubbing": dubbing_block(languages=["es"])}, "one language per precommitted"),
        ({"dubbing": dubbing_block(languages=["es", "Spanish"])}, "not a language code"),
        # a code of the right form that the tool's speech model does not know
        ({"dubbing": dubbing_block(languages=["es", "pt-BR"])}, "not a language code Whisper large-v3 knows"),
        ({"dubbing": dubbing_block(languages=["es", "xx"])}, "not a language code Whisper large-v3 knows"),
        ({"evaluation_item_commitments": None}, "one language per precommitted"),
        ({"dubbing": dubbing_block(surprise=1)}, "surprise"),
    ],
)
def test_a_dubbing_manifest_that_does_not_hold_together_is_refused(changes, message):
    with pytest.raises(ValidationError, match=message):
        manifest(**changes)


def test_the_speed_terms_unit_is_a_second_of_clip():
    timed = manifest(result_rules={**RESULT_RULES, **SPEED}, sandbox_resources=RESOURCES)
    rules = timed.result_rules
    assert rules.has_speed_term and rules.speed_clip_seconds == 90.5 and rules.speed_units == 90.5
    assert json.loads(timed.canonical_json())["result_rules"]["speed_clip_seconds"] == 90.5
    assert "speed_inserted_frames" not in json.loads(timed.canonical_json())["result_rules"]
    # the committed copy in the epoch log carries the same unit
    committed = CompetitionRulesInput(**rules.model_dump())
    assert committed.speed_units == 90.5 and committed._canonical_obj()["speed_clip_seconds"] == 90.5
    # 181 s of run time over 90.5 s of clip: 2 s per second of clip
    speed = speed_score(181.0, inserted_frames=committed.speed_units, fast_spf=1.0, slow_spf=30.0)
    assert 0 < speed < 1
    assert speed_score(90.5, inserted_frames=90.5, fast_spf=1.0, slow_spf=30.0) == 1.0
    assert speed_adjusted_score(0.8, speed, weight=0.2) == pytest.approx(0.8 * (0.8 + 0.2 * speed))

    frames = {**RESULT_RULES, **SPEED, "speed_inserted_frames": 100}
    del frames["speed_clip_seconds"]
    with pytest.raises(ValidationError, match="per second of clip"):
        manifest(result_rules=frames, sandbox_resources=RESOURCES)
    with pytest.raises(ValidationError, match="one unit"):
        manifest(result_rules={**RESULT_RULES, **SPEED, "speed_inserted_frames": 100},
                 sandbox_resources=RESOURCES)  # fmt: skip
    with pytest.raises(ValidationError, match="sandbox_resources"):
        manifest(result_rules={**RESULT_RULES, **SPEED})
    with pytest.raises(ValidationError):
        manifest(result_rules={**RESULT_RULES, **SPEED, "speed_clip_seconds": 0.0},
                 sandbox_resources=RESOURCES)  # fmt: skip


def test_other_tracks_are_as_they_were():
    # no dubbing key and no dubbing speed unit in a manifest of another track, so every
    # digest anchored before this track existed is what it was
    commitment = interpolation_item_commitment(
        competition_id=COMPETITION_ID, item_index=0, input_sha256="1" * 64, reference_sha256="2" * 64
    )
    frames = {**RESULT_RULES, "speed_weight": 0.4, "speed_fast_spf": 0.03, "speed_slow_spf": 2.0,
              "speed_inserted_frames": 59}  # fmt: skip
    other = manifest(track="interpolation", dubbing=None, evaluation_item_commitments=[commitment],
                     result_rules=frames, sandbox_resources=RESOURCES)  # fmt: skip
    canonical = json.loads(other.canonical_json())
    assert "dubbing" not in canonical
    assert "speed_clip_seconds" not in canonical["result_rules"]
    assert other.result_rules.speed_units == 59.0
    committed = CompetitionRulesInput(**other.result_rules.model_dump())
    assert "speed_clip_seconds" not in committed._canonical_obj()
    with pytest.raises(ValidationError, match="dubbing track's speed unit"):
        manifest(track="interpolation", dubbing=None, evaluation_item_commitments=[commitment],
                 result_rules={**RESULT_RULES, **SPEED}, sandbox_resources=RESOURCES)  # fmt: skip
    # an audit item of another track has no language in its canonical bytes
    item = CompetitionAuditItem(challenge_id="c", item_id="i", threshold_commitment="f" * 64,
                                item_index=0, input_sha256="1" * 64, reference_sha256="2" * 64,
                                item_commitment=commitment, frame_factor=2)  # fmt: skip
    assert "dubbing_language" not in item._canonical_obj()


# --- the item commitment --------------------------------------------------------------


def test_the_item_commitment_covers_both_bundles_the_language_and_the_place():
    base = dict(competition_id="c", item_index=0, input_sha256="1" * 64, reference_sha256="2" * 64,
                language="es")  # fmt: skip
    commitment = dubbing_item_commitment(**base)
    assert len(commitment) == 64 and commitment == dubbing_item_commitment(**base, bundle_version=1)
    for change in (
        {"competition_id": "d"},
        {"item_index": 1},
        {"input_sha256": "3" * 64},  # one file of the served bundle changed: another bundle
        {"reference_sha256": "3" * 64},
        {"language": "fr"},
    ):
        assert dubbing_item_commitment(**{**base, **change}) != commitment
    # its own domain: the same pair is another commitment on another track
    pair = {k: v for k, v in base.items() if k != "language"}
    assert commitment != interpolation_item_commitment(**pair)
    for bad in ({"language": "Spanish"}, {"language": ""}, {"reference_sha256": "1" * 64},
                {"input_sha256": "xyz"}, {"item_index": -1}, {"bundle_version": 2}):  # fmt: skip
        with pytest.raises(ValueError):
            dubbing_item_commitment(**{**base, **bad})
    assert "dubbing" in SEALED_REFERENCE_TRACKS
    # the bundle form an item is committed under is the one the bundle code writes
    assert DUBBING_BUNDLE_VERSION == BUNDLE_VERSION == 1


# --- the item table -------------------------------------------------------------------


def _db():
    conn = connect(":memory:")
    migrate(conn)
    repo.insert_competition(conn, manifest(), T0)
    return conn


def _add(conn, index: int, *, served: str | None = None, scoring: str | None = None):
    return repo.add_evaluation_item(
        conn, COMPETITION_ID, item_index=index,
        input_sha256=served or SERVED[index], input_bytes=10240,
        reference_sha256=scoring or SCORING[index], reference_bytes=10240,
        threshold_commitment="f" * 64, challenge_id="chal-dubbing", now=T0,
    )  # fmt: skip


def test_items_are_registered_against_their_commitments():
    conn = _db()
    _add(conn, 0)
    _add(conn, 1)
    rows = repo.validate_evaluation_item_bindings(conn, COMPETITION_ID)
    assert [row["item_commitment"] for row in rows] == commitments()
    assert [row["reference_sha256"] for row in rows] == list(SCORING)


def test_a_swapped_bundle_or_place_is_refused():
    conn = _db()
    with pytest.raises(ValueError, match="do not match the pre-enrollment manifest commitment"):
        _add(conn, 0, served="5" * 64)  # another served bundle
    with pytest.raises(ValueError, match="do not match the pre-enrollment manifest commitment"):
        _add(conn, 0, scoring="5" * 64)  # another scoring bundle
    with pytest.raises(ValueError, match="do not match the pre-enrollment manifest commitment"):
        # item 1's bundles at place 0: its language there would be "es", not "pt"
        _add(conn, 0, served=SERVED[1], scoring=SCORING[1])
    with pytest.raises(ValueError, match="requires reference_sha256"):
        repo.add_evaluation_item(
            conn, COMPETITION_ID, item_index=0, input_sha256=SERVED[0], input_bytes=1,
            threshold_commitment="f" * 64, challenge_id="chal-dubbing", now=T0,
        )  # fmt: skip


def test_a_row_changed_behind_the_manifest_is_caught_before_scoring():
    conn = _db()
    _add(conn, 0)
    _add(conn, 1)
    conn.execute(
        "UPDATE evaluation_items SET reference_sha256 = ? WHERE item_index = 1", ("9" * 64,)
    )
    with pytest.raises(repo.EvaluationItemBindingError, match="dubbing item 1"):
        repo.validate_evaluation_item_bindings(conn, COMPETITION_ID)


# --- the listening round --------------------------------------------------------------


LISTENING = {"finalists": 5, "aspects": ["voice", "performance", "timing", "sound"], "window_hours": 72}


def test_a_dubbing_manifest_can_anchor_a_listening_round():
    plain = manifest()
    assert plain.dubbing.listening is None
    m = manifest(dubbing=dubbing_block(listening=LISTENING))
    block = m.dubbing.listening
    assert block.finalists == 5 and block.aspects == ("voice", "performance", "timing", "sound")
    # the listeners are a small group of the organiser's own: a round needs three whose
    # ballots are complete on every item, unless the manifest says more
    assert (block.min_listeners, block.window_hours) == (3, 72.0)
    canonical = json.loads(m.canonical_json())
    assert canonical["dubbing"]["listening"] == {
        "finalists": 5, "aspects": ["voice", "performance", "timing", "sound"],
        "min_listeners": 3, "window_hours": 72.0,
    }  # fmt: skip
    assert m.manifest_digest() != plain.manifest_digest()
    assert CompetitionManifest.model_validate_json(m.canonical_json()).manifest_digest() == m.manifest_digest()
    # every value of it is under the digest
    for change in ({"finalists": 4}, {"aspects": ["voice"]}, {"min_listeners": 4},
                   {"window_hours": 48}):  # fmt: skip
        other = manifest(dubbing=dubbing_block(listening={**LISTENING, **change}))
        assert other.manifest_digest() != m.manifest_digest()
    # the block changes nothing about creation: the track is still switched off
    with pytest.raises(ManifestBoundsError, match="dubbing track is switched off"):
        validate_against_config(m, CompetitionConfig())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"finalists": 1}, "finalists"),
        ({"finalists": 11}, "finalists"),
        ({"aspects": []}, "aspects"),
        ({"aspects": ["voice", "voice"]}, "named once each"),
        ({"aspects": ["Voice"]}, "not a listening aspect name"),
        ({"min_listeners": 0}, "min_listeners"),
        # never under three: with fewer a median is one listener's word
        ({"min_listeners": 2}, "min_listeners"),
        # no item can be left out of a round, so there is no number of items to state
        ({"min_items": 1}, "min_items"),
        ({"window_hours": 0}, "window_hours"),
        # a draw hears at least two items of a language: one clip is no listening round
        ({"items_per_language": 1}, "items_per_language"),
        ({"items_per_language": 101}, "items_per_language"),
        ({"items_per_language": 2.5}, "items_per_language"),
    ],
)
def test_a_listening_block_that_does_not_hold_together_is_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        manifest(dubbing=dubbing_block(listening={**LISTENING, **change}))
    block = {key: value for key, value in LISTENING.items() if key not in ("finalists",)}
    with pytest.raises(ValidationError, match="finalists"):
        manifest(dubbing=dubbing_block(listening=block))


def test_finalists_are_taken_by_the_absolute_floor():
    # the floor a finalist clears is the anchored bar on the automatic score; a margin
    # over a baseline run is not something a listening round can read
    relative = {**RESULT_RULES, "podium_min_margin": 0.02}
    with pytest.raises(ValidationError, match="not by podium_min_margin"):
        manifest(dubbing=dubbing_block(listening=LISTENING), result_rules=relative)
    manifest(dubbing=dubbing_block(listening=LISTENING), result_rules=RESULT_RULES)
    manifest(dubbing=dubbing_block(), result_rules=relative)  # without a round, as before


def test_a_listening_round_can_draw_some_items_per_language():
    # the draw's block is the first at or after end_time less window_hours: that instant
    # has to come after the entries are closed (finalization_time, T0 + 3 h)
    late = {"end_time": T0 + timedelta(hours=80)}
    drawn = manifest(dubbing=dubbing_block(listening={**LISTENING, "items_per_language": 2}), **late)
    assert drawn.dubbing.listening.items_per_language == 2
    canonical = json.loads(drawn.canonical_json())
    assert canonical["dubbing"]["listening"]["items_per_language"] == 2
    assert CompetitionManifest.model_validate_json(drawn.canonical_json()).manifest_digest() == drawn.manifest_digest()
    # the number is under the digest, and a round without a draw keeps the bytes it had
    # before draws existed (no key at all)
    every = manifest(dubbing=dubbing_block(listening=LISTENING), **late)
    assert "items_per_language" not in json.loads(every.canonical_json())["dubbing"]["listening"]
    assert every.dubbing.listening.items_per_language is None
    assert drawn.manifest_digest() != every.manifest_digest()
    three = manifest(dubbing=dubbing_block(listening={**LISTENING, "items_per_language": 3}), **late)
    assert three.manifest_digest() != drawn.manifest_digest()
    # exactly at finalization_time is late enough; an hour before is not
    manifest(dubbing=dubbing_block(listening={**LISTENING, "items_per_language": 2}),
             end_time=T0 + timedelta(hours=75))  # fmt: skip
    with pytest.raises(ValidationError, match="has to be at or after finalization_time"):
        manifest(dubbing=dubbing_block(listening={**LISTENING, "items_per_language": 2}),
                 end_time=T0 + timedelta(hours=74))  # fmt: skip
    # without a draw the window may reach back as far as it likes, as before
    manifest(dubbing=dubbing_block(listening=LISTENING))


def test_creation_leaves_time_to_score_before_a_draw():
    # the draw's instant (end_time less window_hours) has to lie at least
    # competition.listening_draw_min_scoring_hours (48 by default) after finalization_time
    # (T0 + 3 h), so that every entry is scored before anybody can know the draw
    config = CompetitionConfig(dubbing_enabled=True)
    assert config.listening_draw_min_scoring_hours == 48.0
    day = {**LISTENING, "window_hours": 24, "items_per_language": 2}
    on_time = manifest(dubbing=dubbing_block(listening=day), end_time=T0 + timedelta(hours=3 + 48 + 24))
    validate_against_config(on_time, config)
    early = manifest(dubbing=dubbing_block(listening=day), end_time=T0 + timedelta(hours=3 + 47 + 24))
    with pytest.raises(ManifestBoundsError, match="47 h after finalization_time.*asks for 48 h"):
        validate_against_config(early, config)
    # the operator's number, and 0 turns the check off
    validate_against_config(early, config.model_copy(update={"listening_draw_min_scoring_hours": 47}))
    validate_against_config(early, config.model_copy(update={"listening_draw_min_scoring_hours": 0}))
    with pytest.raises(ManifestBoundsError, match="asks for 72 h"):
        validate_against_config(on_time, config.model_copy(update={"listening_draw_min_scoring_hours": 72}))
    # a round that hears every item has no draw to wait for
    every = manifest(dubbing=dubbing_block(listening={**LISTENING, "window_hours": 24}))
    validate_against_config(every, config)
    with pytest.raises(ValidationError):
        CompetitionConfig(listening_draw_min_scoring_hours=-1)
