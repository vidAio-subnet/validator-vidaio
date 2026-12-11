"""The stand-in's model pins: the same names and fields as the tool's, for model files
that tests/scoring_worker/dubbing_support.py writes (their hashes are the real hashes of
those few bytes)."""
from importlib import metadata
import platform

WHISPER = {
    "repo": "stand-in/whisper",
    "revision": "0000000000000000000000000000000000000000",
    "licence": "none",
    "sha256": {"model.bin": "533966f06671afcf0930948f2b09ffb48decccaae72286b01380c775da340540"},
}
CAMPPLUS = {
    "repo": "stand-in/campplus",
    "revision": "2222222222222222222222222222222222222222",
    "file": "campplus.onnx",
    "licence": "none",
    "sha256": "fb866a1d17fe67fb826c394e99b2666234214746fd79655328ba6cf9fea175b3",
}
UTMOS = {
    "repo": "stand-in/utmos",
    "commit": "4444444444444444444444444444444444444444",
    "weights": "utmos.pt",
    "licence": "none",
    "sha256": "eabc8259742249e51214d60bb20b43e77da655a89b6b0e98bc33adf76721a30f",
}
VAD = {
    "package": "stand-in",
    "file": "vad.onnx",
    "licence": "none",
    "sha256": "6666666666666666666666666666666666666666666666666666666666666666",
}
COMPUTE = ("int8", "float32")

#: The packages the stand-in "runs with" and reports, as the tool reports its own.
REPORTED = ("numpy", "pydantic")


def versions():
    """Python's version and each reported package's, as the tool's own report has them."""
    out = {"python": platform.python_version()}
    for name in REPORTED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def describe(compute, threads):
    """The part of the output's tool block that says what ran, with the tool's fields."""
    return {"compute": compute, "threads": threads,
            "models": {"whisper": {k: WHISPER[k] for k in ("repo", "revision", "licence")},
                       "campplus": {k: CAMPPLUS[k] for k in ("repo", "revision", "file", "sha256", "licence")},
                       "utmos": {k: UTMOS[k] for k in ("repo", "commit", "weights", "sha256", "licence")}},
            "versions": versions()}
