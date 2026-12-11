"""A stand-in for the dubbing measurement tool, for tests.

It answers the tool's command line and writes output of the tool's shape, but it measures
with a few lines of arithmetic instead of four models: "speech" is sound over a fixed
level, and every other value follows from that. It exists so that the worker's plumbing,
the rules and the audit can be tested end to end without 5 GB of weights; nothing it
measures means anything about a dub.
"""
__version__ = "0.0.1"
