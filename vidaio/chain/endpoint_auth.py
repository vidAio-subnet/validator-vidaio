"""Send a credential to a chain endpoint as a websocket handshake header.

Some RPC endpoints want a key with every connection. The key must not sit in the
endpoint URL: URLs are configuration, they are logged, printed by preflight and
copied into tickets. So the URL stays credential-free and the key travels in one
HTTP header of the websocket handshake, read from a secret (an env var or a file)
at the moment of each connection.

Configuration holds only NAMES: which endpoint, which header, where the secret
lives. A secret is matched to an endpoint by scheme, host and port, so each
fallback endpoint carries its own secret or none, and no other host ever receives
one.

The pinned chain library has no option for handshake headers. Its sync substrate
calls a module-level `connect(url, max_size=...)`; `install_handshake_headers`
replaces that one name with a wrapper that adds the header for a listed endpoint
and calls the original. Before it does, it checks that the library still has that
shape, and refuses to connect if it does not: a header silently not sent would
look like a flaky endpoint. The release dependency check runs the same test at
image build.

The secret never reaches a log line, an error message or a repr from this module.
Neither does anything typed into `secret_env` or `secret_file`: a key pasted there
by mistake can look like an env var name or like a path, so errors and reprs name
the entry by its position and the field, never what the field holds. The websocket
library's DEBUG record of request headers goes through a logger whose filter
redacts it; and the value is registered with `vidaio.core.logging` so the JSON
formatter scrubs it from anything that still carries it.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import stat
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, model_validator

from vidaio.core.logging import REDACTED, register_secret

__all__ = [
    "EndpointAuthConfig",
    "EndpointAuthError",
    "EndpointAuthTable",
    "HANDSHAKE_LOGGER_NAME",
    "connect_seam_problems",
    "endpoint_auth_problems",
    "endpoint_origin",
    "handshake_logger",
    "install_handshake_headers",
]

HANDSHAKE_LOGGER_NAME = "vidaio.chain.handshake"

#: A header name: letters, hyphens and underscores, as in `x-api-key`,
#: `authorization`, `API_Key`. Deliberately narrower than the RFC token: a key
#: pasted here by mistake (keys carry digits) is refused instead of being sent as
#: a header NAME and printed in a repr.
_TOKEN = re.compile(r"^[A-Za-z][A-Za-z_-]{0,39}$")
#: An authorization scheme such as `Bearer`: a short word, for the same reason.
_SCHEME = re.compile(r"^[A-Za-z]{1,16}$")
#: An env var NAME in the conventional spelling. A key pasted here by mistake is
#: refused (and never echoed) unless it is all capitals, digits and underscores.
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
#: A credential is visible ASCII with no spaces: anything else cannot be a header
#: value, or is a file with more than the key in it.
_SECRET = re.compile(r"^[\x21-\x7e]+$")
_MIN_SECRET_CHARS = 8
_MAX_SECRET_BYTES = 8192

#: Headers the websocket handshake itself owns. Setting one of them would break
#: or redirect the handshake instead of authenticating it.
_HANDSHAKE_HEADERS = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "origin",
        "sec-websocket-accept",
        "sec-websocket-extensions",
        "sec-websocket-key",
        "sec-websocket-protocol",
        "sec-websocket-version",
        "transfer-encoding",
        "upgrade",
        "user-agent",
    }
)

#: Config env vars are parsed into the config tree and may be dumped with it.
_CONFIG_ENV_PREFIX = "VIDAIO__"


class EndpointAuthError(RuntimeError):
    """A handshake credential is misconfigured or unreadable. Never carries its value."""


class EndpointAuthConfig(BaseModel):
    """One endpoint's handshake credential: names and paths only, never the value."""

    # hide_input_in_errors: a validation error never prints what was typed. A key
    # put in the wrong field must not come back in an error message.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: The request header that carries the credential.
    header: str = "x-api-key"
    #: Optional scheme put before the secret, e.g. `Bearer` (with header
    #: `authorization`). Empty sends the bare secret.
    scheme: str = ""
    #: NAME of the env var that holds the secret. Exactly one of `secret_env` and
    #: `secret_file` is set.
    secret_env: str = ""
    #: PATH of a file that holds the secret (one line). Read at every handshake,
    #: so a rotated file takes effect on the next reconnect.
    secret_file: str = ""

    @model_validator(mode="before")
    @classmethod
    def _no_unknown_fields(cls, value: Any) -> Any:
        # Pydantic's own "extra field" error prints the field NAME. A key typed
        # where a field name goes must not come back that way either.
        if isinstance(value, dict):
            unknown = set(value) - set(cls.model_fields)
            if unknown:
                raise ValueError(
                    f"endpoint_auth entry has {len(unknown)} unknown field(s); "
                    "allowed: header, scheme, secret_env, secret_file"
                )
        return value

    @model_validator(mode="after")
    def _names_only(self) -> "EndpointAuthConfig":
        if _TOKEN.fullmatch(self.header) is None:
            raise ValueError(
                "endpoint_auth header is not a header name (letters, hyphens and "
                "underscores)"
            )
        if self.header.lower() in _HANDSHAKE_HEADERS:
            raise ValueError(
                "endpoint_auth header belongs to the websocket handshake and "
                "cannot carry a credential"
            )
        if self.scheme and _SCHEME.fullmatch(self.scheme) is None:
            raise ValueError("endpoint_auth scheme is not a valid authorization scheme")
        env, file = self.secret_env.strip(), self.secret_file.strip()
        if env != self.secret_env or file != self.secret_file:
            raise ValueError("endpoint_auth secret names must not carry whitespace")
        if bool(env) == bool(file):
            raise ValueError(
                "endpoint_auth needs exactly one of secret_env and secret_file"
            )
        if env and _ENV_NAME.fullmatch(env) is None:
            raise ValueError(
                "endpoint_auth secret_env is not an env var name (capitals, digits "
                "and underscores); it names where the secret is, it is not the secret"
            )
        if env.upper().startswith(_CONFIG_ENV_PREFIX):
            raise ValueError(
                f"endpoint_auth secret_env must not start with {_CONFIG_ENV_PREFIX}: "
                "those variables are read into the configuration"
            )
        if file and not Path(file).is_absolute():
            raise ValueError("endpoint_auth secret_file must be an absolute path")
        return self

    def source(self) -> str:
        """Which field says where the secret lives: the field's name, never its value.

        What is typed into `secret_env` or `secret_file` is not repeated in any
        message. A key put there by mistake can pass for a name (all capitals and
        digits) or for a path (a leading slash), so the value is never trusted to
        be only a name.
        """
        return "secret_env" if self.secret_env else "secret_file"

    def __repr_args__(self) -> Any:
        # repr() and str() of this entry, and of any configuration that holds it,
        # say whether each of the two fields is set and nothing more.
        for name, value in super().__repr_args__():
            if name in ("secret_env", "secret_file"):
                value = "<set>" if value else ""
            yield name, value


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint_origin(url: str) -> tuple[str, str, int]:
    """`(scheme, host, port)` of a websocket endpoint that may receive a credential.

    Only `wss://` qualifies: a credential is not sent in clear text. The one
    exception is a loopback host over `ws://`, where the bytes never leave the
    machine (a local proxy or node). Credentials inside the URL are refused.
    """
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError as exc:
        raise EndpointAuthError(f"endpoint URL is malformed: {exc}") from None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise EndpointAuthError("endpoint URL has no host")
    if parsed.username is not None or parsed.password is not None:
        raise EndpointAuthError("endpoint URL must not carry credentials")
    if scheme == "wss":
        return scheme, host, 443 if port is None else port
    if scheme == "ws" and _is_loopback(host):
        return scheme, host, 80 if port is None else port
    raise EndpointAuthError(
        "a handshake credential is only sent over wss:// (or ws:// to a loopback "
        f"host); endpoint {scheme}://{host} does not qualify"
    )


def _origin_text(origin: tuple[str, str, int]) -> str:
    scheme, host, port = origin
    return f"{scheme}://{host}:{port}"


def _entry_label(position: int | None, entry: EndpointAuthConfig) -> str:
    """How messages name one entry: by position in the mapping and by field."""
    where = "entry" if position is None else f"entry {position}"
    return f"of chain.endpoint_auth {where} ({entry.source()})"


def _read_secret(
    entry: EndpointAuthConfig,
    *,
    environ: Mapping[str, str] | None = None,
    position: int | None = None,
) -> str:
    """The secret, validated. Every error names the entry and field, never a value."""
    source = _entry_label(position, entry)
    if entry.secret_env:
        raw = (os.environ if environ is None else environ).get(entry.secret_env)
        if raw is None:
            raise EndpointAuthError(f"handshake secret {source} is not set")
    else:
        try:
            with open(entry.secret_file, "rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise EndpointAuthError(
                        f"handshake secret {source} is not a regular file"
                    )
                data = handle.read(_MAX_SECRET_BYTES + 1)
        except OSError as exc:
            raise EndpointAuthError(
                f"handshake secret {source} cannot be read: {type(exc).__name__}"
            ) from None
        if len(data) > _MAX_SECRET_BYTES:
            raise EndpointAuthError(f"handshake secret {source} is too large")
        try:
            raw = data.decode("ascii")
        except UnicodeDecodeError:
            raise EndpointAuthError(
                f"handshake secret {source} is not plain ASCII"
            ) from None
        # One trailing line ending is how a secret file is normally written.
        raw = raw[:-1] if raw.endswith("\n") else raw
        raw = raw[:-1] if raw.endswith("\r") else raw
    if not raw:
        raise EndpointAuthError(f"handshake secret {source} is empty")
    if _SECRET.fullmatch(raw) is None:
        raise EndpointAuthError(
            f"handshake secret {source} contains whitespace or non-printable "
            "characters"
        )
    if len(raw) < _MIN_SECRET_CHARS:
        raise EndpointAuthError(
            f"handshake secret {source} is shorter than {_MIN_SECRET_CHARS} characters"
        )
    # Registered the moment it is in memory: the log formatter then scrubs it from
    # any line that still carries it, whoever wrote that line.
    register_secret(raw)
    return raw


@dataclass(frozen=True)
class _Credential:
    origin: tuple[str, str, int]
    entry: EndpointAuthConfig
    #: The entry's place in `chain.endpoint_auth`, counted from 1, for messages.
    position: int | None = None

    def header(self) -> tuple[str, str]:
        """`(name, value)` for the handshake, read from the secret now."""
        secret = _read_secret(self.entry, position=self.position)
        value = f"{self.entry.scheme} {secret}" if self.entry.scheme else secret
        return self.entry.header, value


class EndpointAuthTable:
    """Which endpoint origins get a handshake header, and which have been sent one."""

    def __init__(self, credentials: Iterable[_Credential] = ()) -> None:
        self._by_origin: dict[tuple[str, str, int], _Credential] = {}
        for credential in credentials:
            self._by_origin[credential.origin] = credential
        self._sent: set[tuple[str, str, int]] = set()
        #: Configured endpoints that deliberately have NO credential.
        self._unkeyed: set[tuple[str, str, int]] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_config(
        cls, endpoint_auth: Mapping[str, Any], *, endpoints: Iterable[str]
    ) -> "EndpointAuthTable":
        """Build the table, refusing an entry that names no configured endpoint."""
        configured = [value.strip() for value in endpoints if value and value.strip()]
        credentials: list[_Credential] = []
        seen: dict[tuple[str, str, int], str] = {}
        for position, (url, raw_entry) in enumerate(endpoint_auth.items(), start=1):
            if not isinstance(url, str) or url.strip() not in configured:
                raise EndpointAuthError(
                    "chain.endpoint_auth names an endpoint that is not chain.endpoint "
                    "or one of chain.fallback_endpoints (the key must be the exact URL)"
                )
            entry = (
                raw_entry
                if isinstance(raw_entry, EndpointAuthConfig)
                else EndpointAuthConfig.model_validate(raw_entry)
            )
            origin = endpoint_origin(url)
            if origin in seen:
                raise EndpointAuthError(
                    "two chain.endpoint_auth entries name the same host and port "
                    f"({_origin_text(origin)})"
                )
            seen[origin] = url
            credentials.append(_Credential(origin, entry, position))
        table = cls(credentials)
        for url in configured:
            try:
                origin = endpoint_origin(url)
            except EndpointAuthError:
                continue
            if origin not in seen:
                table._unkeyed.add(origin)
        return table

    def check_secrets(self) -> None:
        """Read and validate every secret now; raises `EndpointAuthError`.

        Called before the first dial so a missing or malformed secret refuses at
        once, naming the entry and the field, instead of after a full connect
        back-off.
        """
        for credential in list(self._by_origin.values()):
            credential.header()

    def __bool__(self) -> bool:
        return bool(self._by_origin)

    def __repr__(self) -> str:
        origins = ", ".join(sorted(_origin_text(origin) for origin in self._by_origin))
        return f"EndpointAuthTable({origins})"

    def _lookup(self, url: str) -> _Credential | None:
        try:
            return self._by_origin.get(endpoint_origin(url))
        except EndpointAuthError:
            return None  # not an endpoint a credential may go to

    def configured_for(self, url: str) -> bool:
        return self._lookup(url) is not None

    def header_for(self, url: str) -> tuple[str, str] | None:
        """The header for this endpoint, or None when it gets none."""
        credential = self._lookup(url)
        return None if credential is None else credential.header()

    def note_sent(self, url: str) -> None:
        credential = self._lookup(url)
        if credential is not None:
            with self._lock:
                self._sent.add(credential.origin)

    def sent_to(self, url: str) -> bool:
        credential = self._lookup(url)
        with self._lock:
            return credential is not None and credential.origin in self._sent

    def header_names(self) -> frozenset[str]:
        return frozenset(c.entry.header.lower() for c in self._by_origin.values())

    def merge(self, other: "EndpointAuthTable") -> None:
        """Take `other`'s configuration: its credentials, and its endpoints without one.

        The table installed in the library is shared by the process. The last
        configuration to name an endpoint decides for it, in both directions: an
        endpoint it lists without a credential stops receiving one that an
        earlier adapter had registered.
        """
        with self._lock:
            self._by_origin.update(other._by_origin)
            for origin in other._unkeyed:
                self._by_origin.pop(origin, None)
                self._sent.discard(origin)


# --------------------------------------------------------------------------------------
# Logging: the handshake's DEBUG record of request headers must not print the value.
# --------------------------------------------------------------------------------------


class _RedactHandshakeHeaders(logging.Filter):
    """Redact credential header values in records from the websocket library.

    The library logs each request header at DEBUG as `"> %s: %s", name, value`.
    A filter is used, not a level: `vidaio.core.logging.restore_levels` resets
    logger levels after the SDK import, so a pinned level would not survive.
    """

    def __init__(self) -> None:
        super().__init__()
        self.header_names: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 2 and isinstance(args[0], str):
            if args[0].lower() in self.header_names:
                record.args = (args[0], REDACTED)
        return True


_handshake_filter = _RedactHandshakeHeaders()


def handshake_logger(header_names: Iterable[str] = ()) -> logging.Logger:
    """The logger handed to the websocket library for authenticated endpoints."""
    logger = logging.getLogger(HANDSHAKE_LOGGER_NAME)
    if _handshake_filter not in logger.filters:
        logger.addFilter(_handshake_filter)
    _handshake_filter.header_names.update(name.lower() for name in header_names)
    return logger


# --------------------------------------------------------------------------------------
# The connect seam.
# --------------------------------------------------------------------------------------

_INSTALLED = "__vidaio_endpoint_auth__"
_install_lock = threading.Lock()


def _original_connect(module: Any) -> Any:
    current = getattr(module, "connect", None)
    installed = getattr(current, _INSTALLED, None)
    return installed["original"] if isinstance(installed, dict) else current


def connect_seam_problems(module: Any, substrate_class: Any) -> list[str]:
    """Why a handshake header cannot be added through this library, if it cannot.

    The hook relies on three facts about the pinned library, and all three are
    checked here, at startup and at image build:

    - the sync substrate's `connect` method lives in `module`, so the name it calls
      is looked up in that module's globals;
    - that method calls a global named `connect`;
    - that global accepts `additional_headers` and `logger`, as the pinned
      websocket client does.
    """
    problems: list[str] = []
    method = getattr(substrate_class, "connect", None)
    code = getattr(method, "__code__", None)
    if not callable(method) or code is None:
        return ["SubstrateInterface.connect is missing or is not a plain function"]
    if getattr(method, "__globals__", None) is not vars(module):
        problems.append(
            "SubstrateInterface.connect is not defined in the sync substrate module"
        )
    if "connect" not in code.co_names:
        problems.append(
            "SubstrateInterface.connect no longer calls the module-level connect"
        )
    original = _original_connect(module)
    if not callable(original):
        problems.append("the sync substrate module has no connect function")
        return problems
    try:
        names = set(inspect.signature(original).parameters)
    except (TypeError, ValueError) as exc:
        problems.append(f"cannot inspect the websocket connect function: {exc}")
        return problems
    missing = [name for name in ("additional_headers", "logger") if name not in names]
    if missing:
        problems.append(
            "the websocket connect function lacks " + ", ".join(missing)
        )
    return problems


def install_handshake_headers(
    table: EndpointAuthTable,
    *,
    module: Any = None,
    substrate_class: Any = None,
) -> EndpointAuthTable:
    """Make the chain library send `table`'s headers; raise if it cannot be made to.

    Process-wide and idempotent: one wrapper is installed in the library module and
    later calls add their endpoints to it. Returns the process-wide table, which
    records the endpoints a header has actually been sent to. A failed seam check
    raises before any socket is opened, so a process never runs believing a header
    is sent when the library ignores it.
    """
    if module is None:
        import async_substrate_interface.sync_substrate as module  # noqa: PLC0415

        substrate_class = module.SubstrateInterface
    problems = connect_seam_problems(module, substrate_class)
    if problems:
        raise EndpointAuthError(
            "refusing to connect: chain.endpoint_auth is configured but the chain "
            "library cannot be made to send a handshake header ("
            + "; ".join(problems)
            + "). Nothing was sent."
        )
    with _install_lock:
        installed = getattr(module.connect, _INSTALLED, None)
        if isinstance(installed, dict):
            installed["table"].merge(table)
            return installed["table"]
        original = module.connect
        shared = EndpointAuthTable()
        shared.merge(table)
        accepts_proxy = "proxy" in inspect.signature(original).parameters

        def connect(uri: Any, *args: Any, **kwargs: Any) -> Any:
            header = shared.header_for(uri) if isinstance(uri, str) else None
            if header is None:
                return original(uri, *args, **kwargs)
            if "additional_headers" in kwargs or "logger" in kwargs:
                raise EndpointAuthError(
                    "refusing to connect: the chain library now passes its own "
                    "handshake options; the credential hook must be reviewed"
                )
            name, value = header
            if accepts_proxy and urlsplit(uri).scheme.lower() == "ws":
                # Clear text is only allowed to a loopback host. The client would
                # still route it through a proxy named in the environment, and the
                # header with it: dial the loopback address directly.
                kwargs.setdefault("proxy", None)
            connection = original(
                uri,
                *args,
                additional_headers={name: value},
                logger=handshake_logger(shared.header_names()),
                **kwargs,
            )
            shared.note_sent(uri)
            return connection

        setattr(connect, _INSTALLED, {"original": original, "table": shared})
        module.connect = connect
        return shared


# --------------------------------------------------------------------------------------
# Static checks for preflight.
# --------------------------------------------------------------------------------------


def _host_matches(host: str, pattern: str) -> bool:
    pattern = pattern.strip().lower().rstrip(".")
    if not pattern:
        return False
    if pattern.startswith("*."):
        return host.endswith(pattern[1:]) and host != pattern[2:]
    return host == pattern


def endpoint_auth_problems(
    config: Any, *, environ: Mapping[str, str] | None = None
) -> list[str]:
    """Everything wrong with the handshake credentials of a `chain:` config.

    Run by preflight in the deployment's own environment, so it also resolves each
    secret: present, well formed, and not written into any endpoint URL. It never
    includes a secret's value in a problem.
    """
    problems: list[str] = []
    endpoints = [config.endpoint, *config.fallback_endpoints]
    urls = [value.strip() for value in endpoints if value and value.strip()]
    endpoint_auth = dict(getattr(config, "endpoint_auth", None) or {})
    required_hosts = [
        value for value in (getattr(config, "auth_required_hosts", None) or [])
    ]
    try:
        table = EndpointAuthTable.from_config(endpoint_auth, endpoints=urls)
    except (EndpointAuthError, ValueError) as exc:
        return [f"chain.endpoint_auth is invalid: {exc}"]

    for url in urls:
        try:
            host = (urlsplit(url).hostname or "").rstrip(".").lower()
        except ValueError:
            continue  # the URL rule reports a malformed endpoint
        if any(_host_matches(host, pattern) for pattern in required_hosts) and not (
            table.configured_for(url)
        ):
            problems.append(
                f"chain.auth_required_hosts requires a chain.endpoint_auth entry for "
                f"endpoint host {host}"
            )

    for position, (url, raw_entry) in enumerate(endpoint_auth.items(), start=1):
        entry = (
            raw_entry
            if isinstance(raw_entry, EndpointAuthConfig)
            else EndpointAuthConfig.model_validate(raw_entry)
        )
        label = f"chain.endpoint_auth[{_origin_text(endpoint_origin(url))}]"
        try:
            secret = _read_secret(entry, environ=environ, position=position)
        except EndpointAuthError as exc:
            problems.append(f"{label}: {exc}")
            continue
        if any(secret in candidate for candidate in urls):
            problems.append(
                f"{label}: the secret (entry {position}, {entry.source()}) also "
                "appears inside an endpoint URL; a credential must not be part of a URL"
            )
        if entry.secret_file:
            try:
                mode = stat.S_IMODE(os.stat(entry.secret_file).st_mode)
            except OSError:
                mode = 0
            if mode & 0o004:
                problems.append(
                    f"{label}: the file named by secret_file of entry {position} is "
                    "readable by every user on the host; restrict it to its owner "
                    "or group"
                )
    return problems
