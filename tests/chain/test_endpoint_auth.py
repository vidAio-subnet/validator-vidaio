"""Handshake credentials for chain endpoints, against a stand-in for the chain library.

The pinned library is not installed in the unit-test environment. `fake_library`
builds a module with the one shape the hook relies on: a class whose `connect`
method calls a module-level `connect(url, max_size=...)`. The last test in this
file drives the real websocket client against a local server when it is installed.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import types

import pytest

from vidaio.chain import BittensorAdapterConfig, ChainConfig
from vidaio.chain.endpoint_auth import (
    HANDSHAKE_LOGGER_NAME,
    EndpointAuthConfig,
    EndpointAuthError,
    EndpointAuthTable,
    connect_seam_problems,
    endpoint_auth_problems,
    endpoint_origin,
    handshake_logger,
    install_handshake_headers,
)
from vidaio.chain.factory import (
    _bittensor_adapter_config,
    endpoint_health_report,
    probe_fallback_endpoints,
)
from vidaio.chain.signing_guard import ChainView, ChainViewStale
from vidaio.core.logging import JsonFormatter, register_secret, restore_levels

PRIMARY = "wss://rpc.example.org:443"
FALLBACK = "wss://archive.example.net:443"
SECRET = "k3y-7f2c9d41b6a84e0f9c1d"
ENV = "CHAIN_RPC_KEY"

LIBRARY = '''
calls = []


def connect(uri, *, additional_headers=None, logger=None, max_size=None):
    calls.append(
        {"uri": uri, "additional_headers": additional_headers, "logger": logger,
         "max_size": max_size}
    )
    return ("socket", uri)


class SubstrateInterface:
    ws_max_size = 2**32

    def __init__(self, url):
        self.chain_endpoint = url
        self.ws = self.connect(init=True)

    def connect(self, init=False):
        return connect(self.chain_endpoint, max_size=self.ws_max_size)
'''


def fake_library(source: str = LIBRARY) -> types.ModuleType:
    module = types.ModuleType("fake_sync_substrate")
    exec(compile(source, "fake_sync_substrate.py", "exec"), module.__dict__)
    return module


def table_for(auth: dict, *, endpoints=(PRIMARY, FALLBACK)) -> EndpointAuthTable:
    return EndpointAuthTable.from_config(auth, endpoints=endpoints)


@pytest.fixture
def secret_env(monkeypatch):
    monkeypatch.setenv(ENV, SECRET)
    return {PRIMARY: {"secret_env": ENV}}


# -- the hook ---------------------------------------------------------------------------


def test_header_goes_to_the_listed_endpoint_and_to_no_other(secret_env):
    library = fake_library()
    table = install_handshake_headers(
        table_for(secret_env), module=library, substrate_class=library.SubstrateInterface
    )
    library.SubstrateInterface(PRIMARY)
    library.SubstrateInterface(FALLBACK)  # a fallback with no entry: no header
    primary, fallback = library.calls
    assert primary["additional_headers"] == {"x-api-key": SECRET}
    assert primary["logger"].name == HANDSHAKE_LOGGER_NAME
    assert primary["max_size"] == 2**32  # the library's own arguments pass through
    assert fallback == {
        "uri": FALLBACK, "additional_headers": None, "logger": None, "max_size": 2**32,
    }
    assert table.sent_to(PRIMARY) and not table.sent_to(FALLBACK)
    assert table.configured_for(PRIMARY) and not table.configured_for(FALLBACK)


@pytest.mark.parametrize(
    "dialed,sent",
    [
        ("wss://rpc.example.org", True),  # the default port is the same origin
        ("wss://RPC.Example.Org:443/", True),
        ("wss://rpc.example.org:443/some/path", True),
        ("wss://rpc.example.org:8443", False),  # another port
        ("wss://evil.rpc.example.org:443", False),  # another host
        ("wss://rpc.example.org.evil.test:443", False),
        ("ws://rpc.example.org:443", False),  # never in clear text
        ("https://rpc.example.org:443", False),
        ("not a url", False),
    ],
)
def test_credential_is_matched_on_scheme_host_and_port(secret_env, dialed, sent):
    library = fake_library()
    install_handshake_headers(
        table_for(secret_env), module=library, substrate_class=library.SubstrateInterface
    )
    library.SubstrateInterface(dialed)
    assert (library.calls[0]["additional_headers"] is not None) is sent


def test_each_fallback_carries_its_own_secret_and_scheme(monkeypatch, tmp_path):
    key_file = tmp_path / "fallback_key"
    key_file.write_text("file-secret-0123456789\n")
    monkeypatch.setenv(ENV, SECRET)
    auth = {
        PRIMARY: {"header": "authorization", "scheme": "Bearer", "secret_env": ENV},
        FALLBACK: {"secret_file": str(key_file)},
    }
    library = fake_library()
    install_handshake_headers(
        table_for(auth), module=library, substrate_class=library.SubstrateInterface
    )
    library.SubstrateInterface(PRIMARY)
    library.SubstrateInterface(FALLBACK)
    assert library.calls[0]["additional_headers"] == {"authorization": f"Bearer {SECRET}"}
    assert library.calls[1]["additional_headers"] == {"x-api-key": "file-secret-0123456789"}

    # A rotated file takes effect on the next reconnect: the secret is read per handshake.
    key_file.write_text("rotated-secret-abcdefgh")
    library.SubstrateInterface(FALLBACK)
    assert library.calls[2]["additional_headers"] == {"x-api-key": "rotated-secret-abcdefgh"}


def test_install_is_process_wide_idempotent_and_keeps_the_original(secret_env, monkeypatch):
    library = fake_library()
    original = library.connect
    first = install_handshake_headers(
        table_for(secret_env), module=library, substrate_class=library.SubstrateInterface
    )
    wrapper = library.connect
    assert wrapper is not original
    monkeypatch.setenv("OTHER_KEY", "other-secret-12345678")
    second = install_handshake_headers(
        table_for({FALLBACK: {"secret_env": "OTHER_KEY"}}),
        module=library, substrate_class=library.SubstrateInterface,
    )
    assert library.connect is wrapper and second is first  # one wrapper, one table
    assert connect_seam_problems(library, library.SubstrateInterface) == []
    library.SubstrateInterface(FALLBACK)
    assert library.calls[0]["additional_headers"] == {"x-api-key": "other-secret-12345678"}
    assert first.sent_to(FALLBACK)


@pytest.mark.parametrize(
    "source,problem",
    [
        # The method no longer calls the module-level name the hook replaces.
        (LIBRARY.replace("return connect(self.chain_endpoint", "return _dial(self.chain_endpoint")
         + "\n_dial = connect\n", "no longer calls the module-level connect"),
        # The client function cannot take a header (or a logger) any more.
        (LIBRARY.replace("additional_headers=None, ", ""), "lacks additional_headers"),
        (LIBRARY.replace("logger=None, ", ""), "lacks logger"),
        (LIBRARY.replace("def connect(uri, *, additional", "def dial(uri, *, additional"),
         "has no connect function"),
    ],
)
def test_changed_library_shape_refuses_to_connect_and_installs_nothing(
    secret_env, source, problem
):
    library = fake_library(source)
    before = getattr(library, "connect", None)
    assert any(problem in found for found in connect_seam_problems(
        library, library.SubstrateInterface))
    with pytest.raises(EndpointAuthError, match="refusing to connect") as refused:
        install_handshake_headers(
            table_for(secret_env), module=library, substrate_class=library.SubstrateInterface
        )
    assert problem in str(refused.value) and SECRET not in str(refused.value)
    assert getattr(library, "connect", None) is before
    assert library.calls == []


def test_connect_method_defined_in_another_module_is_refused(secret_env):
    library, elsewhere = fake_library(), fake_library()
    assert connect_seam_problems(library, elsewhere.SubstrateInterface) == [
        "SubstrateInterface.connect is not defined in the sync substrate module"
    ]
    assert connect_seam_problems(library, object) == [
        "SubstrateInterface.connect is missing or is not a plain function"
    ]


def test_library_that_starts_passing_its_own_headers_is_refused_at_the_handshake(secret_env):
    library = fake_library(
        LIBRARY.replace("max_size=self.ws_max_size)", "max_size=1, additional_headers={})")
    )
    install_handshake_headers(
        table_for(secret_env), module=library, substrate_class=library.SubstrateInterface
    )
    with pytest.raises(EndpointAuthError, match="passes its own handshake options"):
        library.SubstrateInterface(PRIMARY)
    assert library.calls == []


# -- the secret stays out of sight ------------------------------------------------------


@pytest.mark.parametrize(
    "value,problem",
    [
        (None, "is not set"),
        ("", "is empty"),
        (f"{SECRET} ", "whitespace or non-printable"),
        (f"key with spaces {SECRET}", "whitespace or non-printable"),
        (f"{SECRET}\nsecond-line", "whitespace or non-printable"),
        ("x7-q2Zk", "shorter than 8"),
    ],
)
def test_unusable_secret_refuses_the_handshake_without_printing_it(monkeypatch, value, problem):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    library = fake_library()
    install_handshake_headers(
        table_for({PRIMARY: {"secret_env": ENV}}),
        module=library, substrate_class=library.SubstrateInterface,
    )
    with pytest.raises(EndpointAuthError, match=problem) as refused:
        library.SubstrateInterface(PRIMARY)
    message = str(refused.value) + repr(refused.value)
    # The entry and the field are what an operator needs. What was typed into the
    # field is not repeated: a key put there by mistake can look like a name.
    assert "chain.endpoint_auth entry 1 (secret_env)" in message and ENV not in message
    assert not value or value not in message
    assert library.calls == []  # nothing was dialed without the credential


def test_secret_file_errors_name_the_entry_and_never_the_path_or_the_content(tmp_path):
    missing = tmp_path / "absent"
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff\xfe" + SECRET.encode())
    folder = tmp_path / "folder"
    folder.mkdir()
    for path, problem in ((missing, "cannot be read"), (binary, "not plain ASCII"),
                          (folder, "cannot be read|not a regular file")):
        table = table_for({PRIMARY: {"secret_file": str(path)}})
        with pytest.raises(EndpointAuthError, match=problem) as refused:
            table.header_for(PRIMARY)
        shown = str(refused.value) + repr(refused.value)
        assert "chain.endpoint_auth entry 1 (secret_file)" in shown
        assert str(path) not in shown and path.name not in shown and SECRET not in shown


def test_configuration_and_table_hold_names_only(secret_env):
    config = ChainConfig(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY,
                         endpoint_auth=secret_env)
    adapter_config = _bittensor_adapter_config(config)
    table = adapter_config.endpoint_auth_table()
    table.header_for(PRIMARY)  # the secret has been resolved at least once
    for rendered in (repr(config), config.model_dump_json(), repr(adapter_config),
                     repr(table), str(table), repr(EndpointAuthConfig(secret_env=ENV))):
        assert SECRET not in rendered
    # What the two secret fields hold is not shown either, only that one is set.
    for rendered in (repr(config), str(config), repr(adapter_config),
                     repr(EndpointAuthConfig(secret_env=ENV)),
                     str(EndpointAuthConfig(secret_env=ENV))):
        assert ENV not in rendered
    assert "secret_env='<set>'" in repr(config) and "secret_file=''" in repr(config)
    assert PRIMARY.split("//")[1] in repr(table)


def test_library_debug_log_of_request_headers_is_redacted_even_after_level_reset(secret_env):
    # The websocket client logs every request header at DEBUG through the logger it
    # is given. restore_levels() resets levels after the SDK import, so the defence
    # is a filter on that logger plus the formatter's scrub, not a pinned level.
    library = fake_library()
    install_handshake_headers(
        table_for({PRIMARY: {"header": "X-Api-Key", "secret_env": ENV}}),
        module=library, substrate_class=library.SubstrateInterface,
    )
    library.SubstrateInterface(PRIMARY)
    logger = library.calls[0]["logger"]
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    saved = root.level
    root.addHandler(handler)
    try:
        root.setLevel(logging.DEBUG)
        logger.setLevel(logging.CRITICAL)
        restore_levels()  # undoes any pinned level
        assert logger.isEnabledFor(logging.DEBUG)
        logger.debug("> GET %s HTTP/1.1", "/")
        logger.debug("> %s: %s", "Host", "rpc.example.org")
        logger.debug("> %s: %s", "X-Api-Key", SECRET)  # exactly what the client emits
        logger.debug("> %s: %s", "x-api-key", SECRET)
        logger.debug("unexpected shape %s", {"x-api-key": SECRET})  # caught by the scrub
        logging.getLogger("some.other.library").error("failed with headers %s", [SECRET])
    finally:
        root.removeHandler(handler)
        root.setLevel(saved)
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(lines) == 6
    assert SECRET not in stream.getvalue()
    assert lines[1]["message"] == "> Host: rpc.example.org"
    assert lines[2]["message"] == "> X-Api-Key: [redacted]"
    assert lines[3]["message"] == "> x-api-key: [redacted]"
    assert "[redacted]" in lines[4]["message"] and "[redacted]" in lines[5]["message"]


def test_formatter_scrubs_a_registered_secret_from_message_fields_and_traceback():
    secret = 'tricky"secret\\value-123'
    register_secret(secret)
    register_secret("")  # ignored
    register_secret("abc")  # too short to scrub safely
    record = logging.LogRecord("svc", logging.ERROR, __file__, 1, "sent %s", (secret,), None)
    record.fields = {"header": f"Bearer {secret}", "word": "abc"}
    try:
        raise RuntimeError(f"handshake failed for {secret}")
    except RuntimeError:
        import sys

        record.exc_info = sys.exc_info()
    line = JsonFormatter().format(record)
    assert "tricky" not in line and "secret\\\\value" not in line
    payload = json.loads(line)
    assert payload["message"] == "sent [redacted]"
    assert payload["header"] == "Bearer [redacted]" and payload["word"] == "abc"
    assert "handshake failed for [redacted]" in payload["exc"]


def test_handshake_logger_filter_is_installed_once():
    first = handshake_logger({"X-Api-Key"})
    second = handshake_logger({"authorization"})
    assert first is second and len(first.filters) == 1


# -- configuration ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        {},  # neither source
        {"secret_env": ENV, "secret_file": "/run/secrets/key"},  # both
        {"secret_env": "VIDAIO__CHAIN__KEY"},  # config vars are parsed and dumped
        {"secret_env": "not a name"},
        {"secret_file": "relative/key"},
        {"secret_env": ENV, "header": "Host"},
        {"secret_env": ENV, "header": "Sec-WebSocket-Key"},
        {"secret_env": ENV, "header": "bad header"},
        {"secret_env": ENV, "header": ""},
        {"secret_env": ENV, "scheme": "Bearer token"},
        {"secret_env": ENV, "value": SECRET},  # a value is never configuration
    ],
)
def test_entry_rejects_anything_but_one_named_secret_and_a_plain_header(entry):
    with pytest.raises(ValueError):
        EndpointAuthConfig.model_validate(entry)


def test_defaults_send_nothing_and_change_no_existing_configuration():
    config = ChainConfig()
    assert config.endpoint_auth == {} and config.auth_required_hosts == []
    adapter_config = _bittensor_adapter_config(
        ChainConfig(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY)
    )
    assert not adapter_config.endpoint_auth_table()
    assert EndpointAuthConfig(secret_env=ENV).header == "x-api-key"
    assert endpoint_auth_problems(ChainConfig(endpoint=PRIMARY)) == []


@pytest.mark.parametrize(
    "endpoint,fallbacks,auth,problem",
    [
        (PRIMARY, (), {FALLBACK: {"secret_env": ENV}}, "not chain.endpoint"),
        ("", (), {PRIMARY: {"secret_env": ENV}}, "not chain.endpoint"),
        ("ws://rpc.example.org:9944", (), {"ws://rpc.example.org:9944": {"secret_env": ENV}},
         "only sent over wss://"),
        (PRIMARY, ("wss://rpc.example.org/other",),
         {PRIMARY: {"secret_env": ENV}, "wss://rpc.example.org/other": {"secret_env": ENV}},
         "same host and port"),
        (PRIMARY, (), {PRIMARY: {"secret_env": ENV, "header": "Upgrade"}}, "handshake"),
    ],
)
def test_adapter_config_rejects_bad_endpoint_auth_before_any_socket(
    endpoint, fallbacks, auth, problem
):
    with pytest.raises((EndpointAuthError, ValueError), match=problem):
        BittensorAdapterConfig(
            validator_hotkey="hk-0", endpoint=endpoint, fallback_endpoints=fallbacks,
            endpoint_auth=auth,
        )


def test_loopback_may_carry_a_credential_in_clear_text_and_nothing_else_may():
    assert endpoint_origin("ws://127.0.0.1:9944") == ("ws", "127.0.0.1", 9944)
    assert endpoint_origin("ws://localhost") == ("ws", "localhost", 80)
    assert endpoint_origin("wss://[::1]:9944") == ("wss", "::1", 9944)
    for url in ("ws://10.0.0.4:9944", "ws://rpc.example.org", "wss://user:pw@rpc.example.org",
                "wss://", "wss://rpc.example.org:99999"):
        with pytest.raises(EndpointAuthError):
            endpoint_origin(url)


# -- preflight --------------------------------------------------------------------------


def _chain_config(**changes) -> ChainConfig:
    values = dict(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY,
                  fallback_endpoints=[FALLBACK], endpoint_auth={PRIMARY: {"secret_env": ENV}})
    values.update(changes)
    return ChainConfig(**values)


def test_preflight_accepts_a_complete_credential_and_reports_no_value(secret_env):
    assert endpoint_auth_problems(_chain_config()) == []
    assert endpoint_auth_problems(_chain_config(), environ={ENV: SECRET}) == []


@pytest.mark.parametrize(
    "environ,changes,problem",
    [
        ({}, {}, "entry 1 (secret_env) is not set"),
        ({ENV: " "}, {}, "whitespace"),
        ({ENV: SECRET}, {"endpoint_auth": {"wss://other.example.org": {"secret_env": ENV}}},
         "names an endpoint that is not"),
        # The URL rule does not look at the path: a key pasted there is caught here.
        ({ENV: SECRET}, {"endpoint": f"wss://rpc.example.org:443/{SECRET}",
                         "endpoint_auth": {f"wss://rpc.example.org:443/{SECRET}": {"secret_env": ENV}}},
         "also appears inside an endpoint URL"),
        ({ENV: SECRET}, {"fallback_endpoints": [f"wss://archive.example.net/v1/{SECRET}"]},
         "also appears inside an endpoint URL"),
        ({ENV: SECRET}, {"auth_required_hosts": ["archive.example.net"]},
         "requires a chain.endpoint_auth entry for endpoint host archive.example.net"),
        ({ENV: SECRET}, {"auth_required_hosts": ["*.example.net"]},
         "requires a chain.endpoint_auth entry"),
    ],
)
def test_preflight_names_every_credential_problem_without_the_secret(
    environ, changes, problem
):
    problems = endpoint_auth_problems(_chain_config(**changes), environ=environ)
    assert any(problem in found for found in problems), problems
    assert all(SECRET not in found for found in problems)


def test_required_host_with_an_entry_and_unrelated_hosts_pass(secret_env):
    config = _chain_config(auth_required_hosts=["rpc.example.org", "*.internal.test"])
    assert endpoint_auth_problems(config) == []


def test_preflight_refuses_a_world_readable_secret_file(tmp_path):
    key_file = tmp_path / "chain_rpc_key"
    key_file.write_text(SECRET + "\n")
    config = _chain_config(endpoint_auth={PRIMARY: {"secret_file": str(key_file)}})
    os.chmod(key_file, 0o644)
    [problem] = endpoint_auth_problems(config)
    assert "readable by every user" in problem and SECRET not in problem
    os.chmod(key_file, 0o640)
    assert endpoint_auth_problems(config) == []


class _Reader:
    """A wallet-free adapter opened on one endpoint, as the fallback probe sees it."""

    def __init__(self, raw, *, stale=False, sent=True, neurons=("n",)):
        self.raw, self.stale, self.sent, self.neurons = raw, stale, sent, list(neurons)
        self.closed = False
        self.reads = []

    def require_fresh_chain_view(self):
        if self.stale:
            raise ChainViewStale("best_head_stale", "best head 9000 is 7200.0s old (limit 60s)")
        return ChainView("0x" + "a" * 64, 10_010, 994.0, "0x" + "f" * 64, 10_000, 958.0, 1000.0)

    def endpoint_auth_status(self):
        configured = bool(self.raw["chain"]["endpoint_auth"])
        return {"header_configured": configured, "header_sent": configured and self.sent}

    def finalized_block(self):
        return 10_000

    def neurons_at(self, block):
        self.reads.append(block)
        return self.neurons

    def close(self):
        self.closed = True


def _raw(**chain):
    return {"chain": {"mode": "bittensor", "validator_hotkey": "hk", "endpoint": PRIMARY,
                      "fallback_endpoints": [FALLBACK, "wss://third.example.net:443"],
                      "endpoint_auth": {PRIMARY: {"secret_env": ENV},
                                        FALLBACK: {"secret_env": "FALLBACK_KEY"}},
                      **chain}}


def test_every_fallback_is_probed_alone_for_head_age_credential_and_archive_depth():
    opened = []

    def make(raw):
        opened.append(_Reader(raw))
        return opened[-1]

    reports = probe_fallback_endpoints(_raw(), lookback_blocks=7200, make_adapter=make)
    assert [reader.raw["chain"]["endpoint"] for reader in opened] == [
        FALLBACK, "wss://third.example.net:443"]
    # Each is opened by itself, with only its own credential entry.
    assert all(reader.raw["chain"]["fallback_endpoints"] == [] for reader in opened)
    assert opened[0].raw["chain"]["endpoint_auth"] == {FALLBACK: {"secret_env": "FALLBACK_KEY"}}
    assert opened[1].raw["chain"]["endpoint_auth"] == {}
    assert all(reader.reads == [2800] and reader.closed for reader in opened)
    assert reports == [
        {"endpoint": FALLBACK, "archive_probe_block": 2800, "archive_neurons": 1,
         "best_block": 10_010, "best_head_age_seconds": 6.0, "finalized_block": 10_000,
         "finalized_head_age_seconds": 42.0, "header_configured": True, "header_sent": True},
        {"endpoint": "wss://third.example.net:443", "archive_probe_block": 2800,
         "archive_neurons": 1, "best_block": 10_010, "best_head_age_seconds": 6.0,
         "finalized_block": 10_000, "finalized_head_age_seconds": 42.0,
         "header_configured": False, "header_sent": False},
    ]
    assert probe_fallback_endpoints({"chain": {"mode": "report"}}, lookback_blocks=7200) == []


@pytest.mark.parametrize(
    "fault,problem",
    [
        ({"stale": True}, "7200.0s old"),
        ({"sent": False}, "none was sent"),
        ({"neurons": ()}, "empty/unavailable"),
    ],
)
def test_a_fallback_that_is_behind_unauthenticated_or_pruned_fails_preflight(fault, problem):
    opened = []

    def make(raw):
        opened.append(_Reader(raw, **fault))
        return opened[-1]

    with pytest.raises(RuntimeError, match=problem) as failed:
        probe_fallback_endpoints(_raw(), lookback_blocks=7200, make_adapter=make)
    assert "chain.fallback_endpoints[0]" in str(failed.value)
    assert len(opened) == 1 and opened[0].closed


def test_endpoint_health_report_is_silent_for_adapters_without_either_check():
    assert endpoint_health_report(object()) == {}


# -- the real websocket client, when it is installed ------------------------------------


def test_real_websocket_client_sends_the_header_and_logs_no_secret(monkeypatch):
    """Not run where the `chain` extra is absent; see the module docstring."""
    client = pytest.importorskip("websockets.sync.client")
    server_module = pytest.importorskip("websockets.sync.server")
    monkeypatch.setenv(ENV, SECRET)
    seen = []

    def handler(websocket):
        seen.append(dict(websocket.request.headers.raw_items()))

    library = fake_library(
        LIBRARY.split("class SubstrateInterface")[0].split("def connect")[0]
        + "from websockets.sync.client import connect\n\n\nclass SubstrateInterface"
        + LIBRARY.split("class SubstrateInterface")[1]
    )
    assert library.connect is client.connect
    assert connect_seam_problems(library, library.SubstrateInterface) == []
    stream = io.StringIO()
    capture = logging.StreamHandler(stream)
    capture.setFormatter(JsonFormatter())
    root = logging.getLogger()
    saved = root.level
    with (
        server_module.serve(handler, "127.0.0.1", 0) as keyed,
        server_module.serve(handler, "127.0.0.1", 0) as plain,
    ):
        for server in (keyed, plain):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        keyed_url = f"ws://127.0.0.1:{keyed.socket.getsockname()[1]}"
        plain_url = f"ws://127.0.0.1:{plain.socket.getsockname()[1]}"
        table = install_handshake_headers(
            table_for({keyed_url: {"secret_env": ENV}}, endpoints=(keyed_url, plain_url)),
            module=library, substrate_class=library.SubstrateInterface,
        )
        root.addHandler(capture)
        try:
            root.setLevel(logging.DEBUG)
            restore_levels()
            library.SubstrateInterface(keyed_url).ws.close()
            library.SubstrateInterface(plain_url).ws.close()
        finally:
            root.removeHandler(capture)
            root.setLevel(saved)
            keyed.shutdown()
            plain.shutdown()
    with_key, without_key = seen
    assert {name.lower(): value for name, value in with_key.items()}["x-api-key"] == SECRET
    assert "x-api-key" not in {name.lower() for name in without_key}
    assert table.sent_to(keyed_url) and not table.sent_to(plain_url)
    logged = stream.getvalue()
    assert SECRET not in logged
    assert "x-api-key: [redacted]" in logged.lower()  # the DEBUG header line was emitted


def test_pinned_chain_library_still_has_the_connect_seam():
    sync_substrate = pytest.importorskip("async_substrate_interface.sync_substrate")
    assert connect_seam_problems(sync_substrate, sync_substrate.SubstrateInterface) == []


def test_clear_text_loopback_handshake_never_goes_through_a_proxy(monkeypatch):
    # The websocket client honours proxy variables by default. A credential allowed
    # in clear text only because it stays on this machine must not leave through one.
    monkeypatch.setenv(ENV, SECRET)
    source = LIBRARY.replace(
        "def connect(uri, *, additional_headers=None, logger=None, max_size=None):",
        "def connect(uri, *, additional_headers=None, logger=None, max_size=None, proxy=True):",
    ).replace('"max_size": max_size}', '"max_size": max_size, "proxy": proxy}')
    library = fake_library(source)
    local = "ws://127.0.0.1:9944"
    install_handshake_headers(
        table_for({local: {"secret_env": ENV}, PRIMARY: {"secret_env": ENV}},
                  endpoints=(local, PRIMARY, FALLBACK)),
        module=library, substrate_class=library.SubstrateInterface,
    )
    for url in (local, PRIMARY, FALLBACK):
        library.SubstrateInterface(url)
    loopback, keyed, plain = library.calls
    assert loopback["additional_headers"] == {"x-api-key": SECRET}
    assert loopback["proxy"] is None  # dialed directly
    assert keyed["proxy"] is True and plain["proxy"] is True  # TLS: the client's default


# -- nothing typed into the settings is ever echoed --------------------------------------

_PASTED = "sk_live_9f2c7d41B6a84e0F9c1d55aa"


@pytest.mark.parametrize(
    "auth",
    [
        {PRIMARY: {"secret": _PASTED}},  # an unknown field
        {PRIMARY: {"secret_env": ENV, _PASTED: "x-api-key"}},  # as a field name
        {PRIMARY: _PASTED},  # the whole entry
        {PRIMARY: {"secret_env": _PASTED}},  # where the NAME of the env var goes
        {PRIMARY: {"secret_file": _PASTED}},
        {PRIMARY: {"secret_env": ENV, "header": _PASTED}},
        {PRIMARY: {"secret_env": ENV, "scheme": _PASTED}},
        {_PASTED: {"secret_env": ENV}},  # as the mapping key
        _PASTED,  # instead of the mapping
    ],
    ids=["unknown-field", "field-name", "bare-entry", "secret_env", "secret_file",
         "header", "scheme", "mapping-key", "not-a-mapping"],
)
def test_key_pasted_in_any_wrong_place_is_refused_without_being_echoed(auth):
    with pytest.raises(ValueError) as refused:
        ChainConfig(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY,
                    endpoint_auth=auth)
    shown = str(refused.value) + repr(refused.value)
    assert _PASTED not in shown and "endpoint_auth" in shown
    if isinstance(auth, dict) and isinstance(next(iter(auth.values())), dict):
        entry = next(iter(auth.values()))
        try:
            EndpointAuthConfig.model_validate(entry)
        except ValueError as direct:
            assert _PASTED not in str(direct) + repr(direct)


def test_other_chain_settings_do_not_echo_a_mistyped_value_either():
    with pytest.raises(ValueError) as refused:
        ChainConfig(netuid=_PASTED, fallback_endpoints=_PASTED)
    assert _PASTED not in str(refused.value)


def test_redaction_filter_alone_hides_the_header_value():
    # No formatter scrub here and the value was never registered: only the filter on
    # the handshake logger stands between the client's DEBUG line and the output.
    value = "never-registered-header-value-0042"
    logger = handshake_logger({"X-Api-Key"})
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    saved = logger.level
    logger.addHandler(handler)
    try:
        logger.setLevel(logging.DEBUG)
        logger.debug("> %s: %s", "x-api-key", value)
        logger.debug("> %s: %s", "Host", "rpc.example.org")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved)
    assert stream.getvalue().splitlines() == ["> x-api-key: [redacted]", "> Host: rpc.example.org"]


def test_endpoint_listed_without_a_credential_stops_receiving_an_earlier_one(secret_env):
    # The table in the library is shared by the process. A later configuration that
    # lists the same endpoint WITHOUT a credential must not keep sending the header
    # an earlier adapter registered.
    library = fake_library()
    shared = install_handshake_headers(
        table_for(secret_env), module=library, substrate_class=library.SubstrateInterface)
    library.SubstrateInterface(PRIMARY)
    assert shared.sent_to(PRIMARY)
    install_handshake_headers(
        table_for({}, endpoints=(PRIMARY,)), module=library,
        substrate_class=library.SubstrateInterface)
    library.SubstrateInterface(PRIMARY)
    assert library.calls[-1]["additional_headers"] is None
    assert not shared.configured_for(PRIMARY) and not shared.sent_to(PRIMARY)


def test_fallback_that_cannot_be_connected_is_named_by_preflight():
    def make(raw):
        raise RuntimeError("could not connect subtensor after 8 attempts: HTTP 401")

    with pytest.raises(RuntimeError, match=r"chain\.fallback_endpoints\[0\] \(wss://archive") as failed:
        probe_fallback_endpoints(_raw(), lookback_blocks=7200, make_adapter=make)
    assert "HTTP 401" in str(failed.value)


# -- a key that passes for a name or a path is not echoed either --------------------------

#: All capitals, digits and underscores: accepted as an env var NAME.
_KEY_LIKE_A_NAME = "SK_LIVE_9F2C7D41B6A84E0F9C1D55AA"
#: A leading slash: accepted as an absolute PATH.
_KEY_LIKE_A_PATH = "/sk_live_9f2c7d41B6a84e0F9c1d55aa"


@pytest.mark.parametrize(
    "field,pasted",
    [("secret_env", _KEY_LIKE_A_NAME), ("secret_file", _KEY_LIKE_A_PATH)],
)
def test_key_that_passes_for_a_name_or_a_path_is_never_echoed(monkeypatch, field, pasted):
    # Both shapes are valid for their field, so the configuration is accepted. From
    # then on nothing may repeat the value: not a repr, not the refusal to connect,
    # not preflight. The entry is named by position and field.
    monkeypatch.delenv(_KEY_LIKE_A_NAME, raising=False)
    auth = {FALLBACK: {"secret_env": ENV}, PRIMARY: {field: pasted}}
    monkeypatch.setenv(ENV, SECRET)
    config = ChainConfig(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY,
                         fallback_endpoints=[FALLBACK], endpoint_auth=auth)
    adapter_config = _bittensor_adapter_config(config)
    table = adapter_config.endpoint_auth_table()
    entry = config.endpoint_auth[PRIMARY]
    shown = [repr(config), str(config), repr(adapter_config), repr(entry), str(entry),
             repr(table), entry.source()]

    with pytest.raises(EndpointAuthError) as at_handshake:
        table.header_for(PRIMARY)
    with pytest.raises(EndpointAuthError) as at_startup:
        table.check_secrets()
    shown += [str(at_handshake.value), repr(at_handshake.value), str(at_startup.value)]
    problems = endpoint_auth_problems(config)
    assert len(problems) == 1
    shown += problems

    for rendered in shown:
        assert pasted not in rendered and pasted.strip("/") not in rendered
    # The second entry of the mapping, and the field it was typed into.
    assert f"chain.endpoint_auth entry 2 ({field})" in str(at_handshake.value)
    assert f"entry 2 ({field})" in problems[0]
    assert entry.source() == field


def test_world_readable_secret_file_is_reported_without_its_path(tmp_path):
    secret_file = tmp_path / "chain_rpc_key"
    secret_file.write_text(SECRET + "\n")
    secret_file.chmod(0o644)
    config = ChainConfig(mode="bittensor", validator_hotkey="hk", endpoint=PRIMARY,
                         endpoint_auth={PRIMARY: {"secret_file": str(secret_file)}})
    [problem] = endpoint_auth_problems(config)
    assert "secret_file of entry 1 is readable by every user" in problem
    assert str(secret_file) not in problem and secret_file.name not in problem
