"""Internals for remote URL loading via fsspec.

This module contains all URL-handling primitives used by the high-level loaders
in :mod:`sleap_io.io.main` (and the helper refactors in
:mod:`sleap_io.io.slp` / :mod:`sleap_io.io.utils`). The public surface exposed
to users is :func:`clear_remote_cache` and :class:`RemoteIOError` (re-exported
at the package top level); everything else is private (underscore-prefixed).

Heavy third-party dependencies (``fsspec``, ``aiohttp``) are imported lazily
inside the functions that need them so that ``import sleap_io`` stays fast and
the cheap, pure-stdlib helpers (:func:`_is_url`, :func:`_redact_url`,
:func:`_identify_magic`) remain usable with zero heavy imports on the local
hot path.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import importlib
import io
import os
import pathlib
import posixpath
import re
import tempfile
import threading
import time
import urllib.parse
import warnings
from typing import Any, Callable, Iterator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: URL schemes recognized as remote (vs. local filesystem paths). Single-letter
#: schemes (e.g. Windows drive letters like ``c``) are intentionally excluded.
_URL_SCHEMES = frozenset({"http", "https", "s3", "gs", "gcs", "az", "abfs"})

#: Alias for clarity at call sites.
_REMOTE_SCHEMES = _URL_SCHEMES

#: Cloud schemes that require an fsspec adapter package from the ``[cloud]``
#: extra.
_CLOUD_SCHEMES = frozenset({"s3", "gs", "gcs", "az", "abfs"})

#: Maps each cloud scheme to the fsspec adapter package that provides it.
_CLOUD_PROTOCOL_TO_PACKAGE = {
    "s3": "s3fs",
    "gs": "gcsfs",
    "gcs": "gcsfs",
    "az": "adlfs",
    "abfs": "adlfs",
}

#: Google Cloud Storage schemes, served by :func:`_gcs_filesystem`.
_GCS_SCHEMES = frozenset({"gs", "gcs"})

#: Hostnames recognized as Google Drive / Docs share links. Detection lives
#: here (pure stdlib) so it is reachable without importing the heavier
#: :mod:`sleap_io.io._gdrive` resolver; the resolver re-exports this symbol.
_GDRIVE_HOSTS = frozenset({"drive.google.com", "docs.google.com"})

#: HTTP headers stripped on cross-origin redirect (case-insensitive).
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization"})

#: Schemes whose authority names a container before the ``@``, not a user:
#: ``abfs://<container>@<account>.dfs.core.windows.net/<path>`` (adlfs reads it so).
#: Azure secrets travel as a SAS query (``sig=``), which is masked as a parameter.
_CONTAINER_AT_SCHEMES = frozenset({"az", "abfs"})

#: Schemes that aren't in :data:`_URL_SCHEMES` (sleap-io doesn't open them, and a
#: name that starts with one is a local path to it) but whose links are masked like a
#: URL's when saved: other spellings fsspec, adlfs and Hadoop use for remote stores,
#: and the usual ``user:password@host`` ones. Their name before the ``@`` is kept as
#: in :data:`_CONTAINER_AT_SCHEMES` (``abfss://<container>@<account>/...``,
#: ``sftp://<user>@<host>/...``): only a ``user:password`` is masked.
_MASKED_ONLY_SCHEMES = frozenset(
    {
        "abfss",
        "adl",
        "wasb",
        "wasbs",
        "s3a",
        "s3n",
        "oss",
        "ftp",
        "ftps",
        "sftp",
        "ssh",
        "smb",
        "webdav",
        "webdavs",
        "dav",
        "davs",
    }
)

#: Every scheme whose links are masked when saved.
_MASKED_SCHEMES = _URL_SCHEMES | _MASKED_ONLY_SCHEMES

#: Query-string parameter names whose values are masked in saved files (and, with
#: :data:`_MESSAGE_SECRET_WORDS`, in messages).
_SENSITIVE_QUERY_PARAMS = frozenset(
    {"token", "access_token", "x-amz-security-token", "sas", "sig"}
)

#: Words that make a query or fragment parameter a secret in a message: a name is
#: split into words at punctuation and at lower-to-upper case changes
#: (``X-Amz-Signature``, ``api_key``, ``accessToken``). Unlike a saved file, a
#: message masks signed links' signatures too; nobody reopens a video from one.
_MESSAGE_SECRET_WORDS = frozenset(
    {
        "token",
        "sig",
        "signature",
        "sas",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "key",
        "apikey",
        "auth",
        "authorization",
    }
)

#: Parts that make a parameter a secret in a message wherever they appear in its
#: name, written as one word or not (``apitoken``, ``secretkey``, ``passwd``). The
#: short words (``key``, ``sig``, ``sas``, ``auth``) count only as whole words, so
#: ``monkey`` and ``sigma`` stay.
_MESSAGE_SECRET_PARTS = (
    "token",
    "secret",
    "passw",
    "signature",
    "credential",
    "apikey",
    "accesskey",
)

#: Magic-byte prefixes mapped to a format family (checked in order).
_FORMAT_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89HDF\r\n\x1a\n", "hdf5"),
    (b"{", "json"),
    (b"[", "json"),
    (b"PK\x03\x04", "zip"),
)

#: Minimum ``aiohttp`` version for safe cross-origin redirect header stripping.
_MIN_AIOHTTP = "3.13.5"

#: Filename written into a cache directory to mark it as managed by sleap-io.
_CACHE_MARKER_NAME = ".sleap-io-cache-marker"

#: HTTP status codes that are retried (transient server / rate-limit errors).
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

#: Base backoff (seconds) for exponential retry: attempt N waits
#: ``_RETRY_BACKOFF_BASE * 2**N`` (200/400/800 ms for the default 3 retries),
#: unless the server sends a ``Retry-After`` header which takes precedence.
_RETRY_BACKOFF_BASE = 0.2

#: Upper bound (seconds) on any single retry sleep, including a server-provided
#: ``Retry-After`` value. Caps pathological ``Retry-After`` values from blocking
#: a load indefinitely.
_RETRY_BACKOFF_MAX = 30.0

#: Seconds to wait for an HTTP connection, including any proxy handshake.
_CONNECT_TIMEOUT = 60.0

#: Seconds to wait for a single address to accept the connection.
_SOCK_CONNECT_TIMEOUT = 30.0

#: Seconds an HTTP request may go without receiving any data before it fails,
#: including the wait for the response to start.
_SOCK_READ_TIMEOUT = 60.0

#: Pattern matching fsspec cache filenames (sha hex hashes, optional ``.tags``).
_CACHE_KEY_PATTERN = re.compile(r"^[0-9a-f]{32,64}(\.tags)?$")

#: Pattern matching the start of a value that is a link as a whole, for masking only:
#: any of :data:`_MASKED_SCHEMES`, so not every match is a URL to sleap-io (that's
#: :func:`_is_url`). One slash is enough: a link that has been through ``Path`` (an
#: image sequence's names, or a name sleap-io takes for a local path) has lost the
#: other.
_MASKED_URL_START_PATTERN = re.compile(
    r"(?:" + "|".join(sorted(_MASKED_SCHEMES)) + r"):/+",
    re.IGNORECASE,
)

#: Pattern matching any remote URL embedded in free text (e.g. an exception
#: message). Used to redact credential-bearing URLs out of a cause summary. The
#: scheme alternation mirrors :data:`_URL_SCHEMES`; the body stops at the first
#: whitespace or quote so a single URL token is captured.
_URL_IN_TEXT_PATTERN = re.compile(
    r"(?:" + "|".join(sorted(_URL_SCHEMES)) + r")://[^\s\"'<>]+",
    re.IGNORECASE,
)

#: Pattern matching where a link of any scheme starts in a message (two letters
#: or more, so a Windows drive isn't one; one slash is enough, as in
#: :data:`_MASKED_URL_START_PATTERN`, and a backslash counts as one, as a link
#: that has been through a Windows path has them). A scheme starts where a word
#: does, which also keeps the search linear in a long word.
_MESSAGE_LINK_START_PATTERN = re.compile(
    r"(?<![a-z0-9+.-])[a-z][a-z0-9+.-]+:[/\\]+", re.IGNORECASE
)

#: Pattern matching a link of any scheme in a message. It ends where a link ends
#: in text.
_MESSAGE_URL_PATTERN = re.compile(
    _MESSAGE_LINK_START_PATTERN.pattern + r"[^\s\"'<>`]*", re.IGNORECASE
)

#: Pattern matching where a parameter's name starts in a message: after a ``?``,
#: ``&``, ``;`` or ``#``, up to its ``=``. Its value is found separately, so a name
#: inside another parameter's value is found too.
_MESSAGE_PARAM_NAME_PATTERN = re.compile(r"[?&;#]([^=\s\"'<>`?&;#]+)=")

#: Pattern matching the value after a parameter's ``=`` in a message's text: it
#: ends at a space, a quote, the next parameter or a closing bracket. A sentence's
#: last ``.``, ``:``, ``!`` or ``?`` is trimmed off it afterwards.
_MESSAGE_PARAM_VALUE_PATTERN = re.compile(r"[^\s\"'<>`&;#,)\]}]*")

#: :data:`_URL_IN_TEXT_PATTERN` for masking: any of :data:`_MASKED_SCHEMES`.
_MASKED_URL_IN_TEXT_PATTERN = re.compile(
    r"(?:" + "|".join(sorted(_MASKED_SCHEMES)) + r")://[^\s\"'<>]+",
    re.IGNORECASE,
)

#: Pattern matching a sensitive query parameter and its value anywhere in text, URL
#: or no URL: a space or a quote ends what :data:`_MASKED_URL_IN_TEXT_PATTERN` can
#: see of a URL, and a name cut from one (``y.slp?token=...``) no longer looks like
#: one. The ``#`` is for the same parameter in a fragment. Punctuation at the end
#: belongs to the sentence, not the value.
_SENSITIVE_PARAM_PATTERN = re.compile(
    r"([?&#](?:"
    + "|".join(re.escape(name) for name in sorted(_SENSITIVE_QUERY_PARAMS))
    + r")=)[^\s\"'<>&#]*[^\s\"'<>&#.,;:!?)]",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RemoteIOError(OSError):
    """Raised for HTTP-level failures during remote loading.

    Subclasses :class:`OSError` so that callers which already handle
    ``OSError`` (e.g. ``HDF5Video.__attrs_post_init__``) degrade gracefully.

    The original aiohttp/fsspec exception is intentionally *not* chained as
    ``__cause__`` / ``__context__`` because its string form embeds the raw URL
    (userinfo password, ``?token=`` query parameter, etc.), which
    :func:`traceback.format_exception` would otherwise leak. A redacted summary
    of the cause (type name + redacted message) is preserved instead via
    :attr:`cause_summary`.

    Attributes:
        url: Redacted URL (credentials stripped if present), or None.
        status: HTTP status code, or None for connection-level errors.
        cause_summary: Redacted, one-line summary of the underlying exception
            (type name plus redacted message), or None.
    """

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        status: int | None = None,
        cause_summary: str | None = None,
    ) -> None:
        """Build a RemoteIOError with a redacted, composed message.

        Args:
            message: Human-readable description of the failure.
            url: Raw URL associated with the failure. It is redacted before
                being stored or surfaced in the message.
            status: HTTP status code, if known.
            cause_summary: A pre-redacted summary of the underlying exception
                (see :func:`_redacted_cause_summary`). It is stored on the
                instance and appended to the message. The raw exception is
                never chained, so no credential-bearing string can leak through
                ``__cause__`` / ``__context__``.
        """
        self.url = _redact_url(url) if url else None
        self.status = status
        self.cause_summary = cause_summary
        parts = [message]
        if self.status is not None:
            parts.append(f"status={self.status}")
        if self.url:
            parts.append(f"url={self.url}")
        if self.cause_summary:
            parts.append(f"cause={self.cause_summary}")
        super().__init__("; ".join(parts))


# ---------------------------------------------------------------------------
# URL detection + redaction (pure stdlib)
# ---------------------------------------------------------------------------


def _is_url(filename: str | os.PathLike) -> bool:
    r"""Return True if ``filename`` is a remote URL (vs. a local path).

    Robust against Windows-style absolute paths (e.g. ``C:\foo``): urlparse
    reports ``scheme='c'`` for those, but single-letter schemes are not in
    :data:`_URL_SCHEMES`.

    Args:
        filename: Candidate path or URL.

    Returns:
        True if the scheme is a recognized remote scheme, else False.
    """
    if not isinstance(filename, (str, os.PathLike)):
        return False
    s = os.fspath(filename) if isinstance(filename, os.PathLike) else filename
    if not s:
        return False
    scheme = urllib.parse.urlparse(s).scheme.lower()
    return scheme in _URL_SCHEMES


def _is_gdrive_url(url: str) -> bool:
    """Return True if ``url`` is a Google Drive / Docs share link.

    Lives in this module (alongside :func:`_is_url`) so the cheap, pure-stdlib
    Drive detection is importable without pulling in the heavier
    :mod:`sleap_io.io._gdrive` resolver; that module re-exports this function.

    Args:
        url: The candidate URL.

    Returns:
        True if the hostname is ``drive.google.com`` or ``docs.google.com``.
    """
    try:
        host = urllib.parse.urlparse(url).hostname
    except (ValueError, TypeError):  # pragma: no cover - urlparse is permissive
        return False
    return host in _GDRIVE_HOSTS


def _is_message_secret(name: str) -> bool:
    """Return True if a query or fragment parameter's value is hidden in a message.

    Args:
        name: The parameter's name as written in the link (percent-encoded or not).

    Returns:
        True if the decoded name is a saved-file name (:data:`_SENSITIVE_QUERY_PARAMS`),
        has a word from :data:`_MESSAGE_SECRET_WORDS` or holds a part from
        :data:`_MESSAGE_SECRET_PARTS`.
    """
    name = urllib.parse.unquote_plus(name)
    lowered = name.lower()
    if lowered in _SENSITIVE_QUERY_PARAMS:
        return True
    if any(part in lowered for part in _MESSAGE_SECRET_PARTS):
        return True
    words = re.split(r"[^0-9a-zA-Z]+|(?<=[a-z0-9])(?=[A-Z])", name)
    return any(word.lower() in _MESSAGE_SECRET_WORDS for word in words)


def _mask_message_userinfo(link: str, start: int, scheme: str) -> str:
    """Mask the userinfo of a link that starts a value.

    As :func:`_mask_url_userinfo` reads userinfo (everything up to the last ``@``
    when what precedes the first ``/`` can't be a host and port; a name alone stays
    in the schemes where a saved file keeps it), for a link of any scheme. Looking
    for an ``@`` past the authority stops at the first space, so words after the
    link are not read as a password.

    Args:
        link: A value that starts with a link (and may go on past its end).
        start: Where the link's authority starts (after ``scheme:`` and slashes).
        scheme: The link's scheme.

    Returns:
        The value with the link's userinfo replaced by ``***:***``.
    """
    rest = link[start:]
    authority = re.split(r"[/\\?#]", rest, maxsplit=1)[0]
    at = authority.rfind("@")
    if (
        at >= 0
        and scheme.lower() in _CONTAINER_AT_SCHEMES | _MASKED_ONLY_SCHEMES
        and ":" not in authority[:at]
    ):
        return link
    if at < 0:
        port = authority.rpartition(":")[2] if ":" in authority else ""
        if authority.endswith("]") or port == "" or port.isdecimal():
            return link
        at = re.split(r"\s", rest, maxsplit=1)[0].rfind("@")
        if at < 0:
            return link
    return link[:start] + "***:***" + link[start + at :]


def _mask_links_in(token: str) -> str:
    """Mask the userinfo of every link that starts inside one link-shaped token.

    Args:
        token: A match of :data:`_MESSAGE_URL_PATTERN`. Links inside its
            parameters start inside it too.

    Returns:
        The token with each link's userinfo masked.
    """
    # Each link runs to where the next one (in its parameters) starts.
    starts = list(_MESSAGE_LINK_START_PATTERN.finditer(token))
    pieces = [token[: starts[0].start()]] if starts else [token]
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else len(token)
        scheme = m.group(0).split(":", 1)[0]
        link = token[m.start() : end]
        pieces.append(_mask_message_userinfo(link, m.end() - m.start(), scheme))
    return "".join(pieces)


def _redact_url(value: str) -> str:
    """Mask the credentials of a link (or a name that may be one) for a message.

    The rule, stricter than a saved file's (:func:`_mask_url_credentials`): a link of
    any scheme, also one inside another link, loses its userinfo
    (``https://***:***@host/...``; a name alone stays where a saved file keeps it,
    such as an Azure container), and every query or
    fragment parameter that names a secret (:func:`_is_message_secret`) loses its
    value, signed links' signatures and credentials included. Every other character
    stays as it was, so a link without credentials comes back unchanged.

    A value that starts with a link is read as one link, so a parameter's value runs
    to the next ``&`` whatever it holds, and so does a password. For a message that
    may hold links among other words, use :func:`_redact_text`.

    Args:
        value: A link, a local path, or a name cut from a link.

    Returns:
        The value with each credential replaced by ``***``.
    """
    return _redact_message(value, whole=True)


def _redact_text(value: str) -> str:
    """Mask the credentials of every link in a message, by :func:`_redact_url`'s rule.

    Each link ends where a link ends in text (a space, a quote or a backtick), and
    a parameter's value also at a closing bracket, a comma or a ``;``; a sentence's
    last ``.``, ``:``, ``!`` or ``?`` is not part of it.

    Args:
        value: A message, such as an exception's text.

    Returns:
        The message with each credential replaced by ``***``.
    """
    return _redact_message(value, whole=False)


def _redact_message(value: str, whole: bool) -> str:
    """Mask credentials in a link or a message; see :func:`_redact_url`.

    Args:
        value: The link or the message.
        whole: Whether a value that starts with a link is one link as a whole.

    Returns:
        The value with each credential replaced by ``***``.
    """
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or ("@" not in value and "=" not in value):
        return value
    whole = whole and bool(_MESSAGE_URL_PATTERN.match(value))
    if whole:
        # Each parameter's value runs to the next `&`, as a URL parser reads it,
        # whatever it holds (a space, a quote or a bracket).
        head, hash_mark, fragment = value.partition("#")
        base, question_mark, query = head.partition("?")
        value = (
            base
            + question_mark
            + _mask_query_params(query, _is_message_secret)
            + hash_mark
            + _mask_query_params(fragment, _is_message_secret)
        )
    if whole:
        # A password may hold what ends a link in text (a space or a quote).
        m = _MESSAGE_LINK_START_PATTERN.match(value)
        value = _mask_message_userinfo(value, m.end(), m.group(0).split(":", 1)[0])
    # Every link, those inside another one's parameters included.
    pieces = []
    last = 0
    for m in _MESSAGE_URL_PATTERN.finditer(value):
        pieces += [value[last : m.start()], _mask_links_in(m.group(0))]
        last = m.end()
    pieces.append(value[last:])
    value = "".join(pieces)
    # Every value of a parameter that names a secret.
    pieces = []
    last = 0
    for m in _MESSAGE_PARAM_NAME_PATTERN.finditer(value):
        if m.end() <= last or not _is_message_secret(m.group(1)):
            continue
        end = _MESSAGE_PARAM_VALUE_PATTERN.match(value, m.end()).end()
        while end > m.end() and value[end - 1] in ".:!?":
            end -= 1
        if end > m.end():
            pieces += [value[last : m.end()], "***"]
            last = end
    pieces.append(value[last:])
    return "".join(pieces)


def _redact_names(value: Any) -> Any:
    """Apply :func:`_redact_url` to a filename or a list of them, for a message.

    Args:
        value: A video's filename: a string or a path, or a list of them (image
            sequences). Anything else (``None``) is returned as it is.

    Returns:
        The value with each name's credentials masked. A path that held one comes
        back as a string.
    """
    if isinstance(value, list):
        return [_redact_names(v) for v in value]
    if isinstance(value, os.PathLike):
        # A link that has been through a path is read with its slashes forward,
        # as it was written, on Windows too.
        name = (
            value.as_posix()
            if isinstance(value, pathlib.PurePath)
            else os.fspath(value)
        )
        return (
            value
            if not isinstance(name, str) or _redact_url(name) == name
            else (_redact_url(name))
        )
    if isinstance(value, str):
        return _redact_url(value)
    return value


def _redact_message_value(value: Any) -> Any:
    """Mask the strings in an exception argument, inside tuples and lists too.

    Args:
        value: One of an exception's ``args``.

    Returns:
        The value with each string's credentials masked.
    """
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_redact_message_value(v) for v in value)
    if isinstance(value, list):
        return [_redact_message_value(v) for v in value]
    return value


def _redact_exception(error: BaseException) -> BaseException:
    """Mask the credentials of links in an exception and its chain, in place.

    Code that sleap-io calls (imageio, PyAV, aiohttp, ``open``) puts the link it
    was given into its messages. The message rule of :func:`_redact_text` applies to
    each exception in the chain and in an exception group; one whose text still
    shows a credential after its arguments are masked (its ``__str__`` builds the
    text from elsewhere) is cut from the chain, and if it is ``error`` itself it is
    replaced by a :class:`RemoteIOError` carrying its redacted summary and its
    traceback.

    Args:
        error: The exception being raised.

    Returns:
        The exception to raise: ``error`` itself, or its replacement.
    """
    seen: set[int] = set()

    def leaks(e: BaseException) -> bool:
        try:
            e.args = tuple(_redact_message_value(a) for a in e.args)
            if isinstance(e, OSError):
                for attr in ("strerror", "filename", "filename2"):
                    if isinstance(getattr(e, attr, None), str):
                        setattr(e, attr, _redact_text(getattr(e, attr)))
            notes = getattr(e, "__notes__", None)
            if isinstance(notes, list):
                e.__notes__ = [_redact_message_value(n) for n in notes]
        except Exception:
            pass  # An exception that won't take new arguments is judged by its text.
        try:
            text = str(e)
            notes = getattr(e, "__notes__", None)
            if isinstance(notes, list):
                text += "".join(str(n) for n in notes)
        except Exception:
            return False
        return _redact_text(text) != text

    def walk(e: BaseException) -> None:
        seen.add(id(e))
        for attr in ("__cause__", "__context__"):
            inner = getattr(e, attr)
            if inner is None or id(inner) in seen:
                continue
            if leaks(inner):
                setattr(e, attr, None)
            else:
                walk(inner)
        for inner in getattr(e, "exceptions", ()):
            if isinstance(inner, BaseException) and id(inner) not in seen:
                leaks(inner)
                walk(inner)

    if leaks(error):
        replacement = RemoteIOError(
            type(error).__name__, cause_summary=_redacted_cause_summary(error)
        )
        return replacement.with_traceback(error.__traceback__)
    walk(error)
    return error


@contextlib.contextmanager
def _redacting_errors() -> Iterator[None]:
    """Keep the credentials of links out of exceptions raised inside a block.

    Usable as ``with _redacting_errors():`` and as a decorator. An exception that
    shows no credential passes through untouched.

    Yields:
        Nothing; the block runs as it would without this.
    """
    try:
        yield
    except Exception as e:
        redacted = _redact_exception(e)
        if redacted is e:
            raise
        raise redacted from None


def _mask_url_userinfo(url: str) -> str:
    """Mask a URL's userinfo, leaving every other character as it was.

    Only what a URL parser would read as userinfo counts, so the ``@`` in
    ``https://cdn.example/npm/pkg@1.2/v.mp4`` stays. What comes before the first
    ``/`` is a host only if it can be one: in ``https://me:a/b@host/v.mp4`` the ``a``
    isn't a port, so everything up to the last ``@`` is the password it has to be.

    In ``abfs://`` and ``az://`` links the name before the ``@`` is the container
    (:data:`_CONTAINER_AT_SCHEMES`), so it stays unless it has a ``:`` as a
    ``user:password`` would. The same goes for :data:`_MASKED_ONLY_SCHEMES`.

    Args:
        url: A value that matches :data:`_MASKED_URL_START_PATTERN`.

    Returns:
        The URL with any userinfo replaced by ``***:***``.
    """
    start = _MASKED_URL_START_PATTERN.match(url).end()
    authority = re.split(r"[/\\?#]", url[start:], maxsplit=1)[0]
    at = authority.rfind("@")
    scheme = url.partition(":")[0].lower()
    if (
        at >= 0
        and (scheme in _CONTAINER_AT_SCHEMES or scheme in _MASKED_ONLY_SCHEMES)
        and ":" not in authority[:at]
    ):
        return url
    if at < 0:
        port = authority.rpartition(":")[2] if ":" in authority else ""
        if authority.endswith("]") or port == "" or port.isdecimal():
            return url
        at = url.rfind("@", start) - start
        if at < 0:
            return url
    return url[:start] + "***:***" + url[start + at :]


def _mask_query_params(
    query: str, is_secret: Callable[[str], bool] | None = None
) -> str:
    """Mask the values of sensitive parameters in a query string.

    A name is read as a URL parser reads it (``%74oken`` is ``token``), and a value
    runs to the next ``&`` whatever is in it, which is what the text pattern
    :data:`_SENSITIVE_PARAM_PATTERN` can't see past. Everything else stays as it was.

    Args:
        query: A query string or fragment, without its leading ``?`` or ``#``.
        is_secret: Whether a parameter name (as written) holds a secret. Defaults
            to the saved-file names, :data:`_SENSITIVE_QUERY_PARAMS`.

    Returns:
        The query string with each sensitive value replaced by ``***``.
    """
    params = query.split("&")
    for i, param in enumerate(params):
        name, _, value = param.partition("=")
        if not value:
            continue
        if is_secret is not None:
            if is_secret(name):
                params[i] = f"{name}=***"
        elif urllib.parse.unquote_plus(name).lower() in _SENSITIVE_QUERY_PARAMS:
            params[i] = f"{name}=***"
    return "&".join(params)


def _mask_whole_url(url: str) -> str:
    """Mask the credentials of a value that is a URL from start to end.

    Args:
        url: A value that matches :data:`_MASKED_URL_START_PATTERN`.

    Returns:
        The URL with its credentials masked and every other character as it was.
    """
    head, hash_mark, fragment = _mask_url_userinfo(url).partition("#")
    base, question_mark, query = head.partition("?")
    return (
        base
        + question_mark
        + _mask_query_params(query)
        + hash_mark
        + _mask_query_params(fragment)
    )


def _mask_url_credentials(value: str | os.PathLike) -> str:
    """Make a path, a URL or a line of text holding one fit to go in a file.

    A URL's credentials are masked and every other character stays as it was. That's
    the difference from :func:`_redact_url`, which writes any URL back as it parses
    it (``a b`` becomes ``a+b``). So a public URL or a local path saved through this
    comes back byte for byte, and a saved URL differs from the one in memory only
    where a credential was.

    Saving is the only place for this. A `Video` keeps its whole URL in memory, since
    `Video.exists` and `Video.open` go back to it, so a URL that needs its credentials
    won't open from a saved file until it's given them again.

    Args:
        value: The string about to be written.

    Returns:
        The string with userinfo replaced by ``***:***`` (an Azure container, or a
        user name alone in a link of :data:`_MASKED_ONLY_SCHEMES`, is kept; see
        :func:`_mask_url_userinfo`) and the values of sensitive query parameters
        (:data:`_SENSITIVE_QUERY_PARAMS`) replaced by ``***``.
    """
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    # Neither a parameter nor a password without one of these, and an image sequence
    # is many names.
    if "=" not in value and "@" not in value:
        return value
    if _MASKED_URL_START_PATTERN.match(value):
        value = _mask_whole_url(value)
    value = _SENSITIVE_PARAM_PATTERN.sub(r"\1***", value)
    return _MASKED_URL_IN_TEXT_PATTERN.sub(lambda m: _mask_whole_url(m.group(0)), value)


def _mask_url_credentials_deep(value: Any) -> Any:
    """Apply :func:`_mask_url_credentials` to every string in a value being saved.

    Args:
        value: A string, or dicts (keys included), lists and tuples holding strings at
            any depth. Anything else is returned as it is.

    Returns:
        A copy of the containers with every string masked. The input isn't changed.
    """
    if isinstance(value, str):
        return _mask_url_credentials(value)
    if isinstance(value, dict):
        return {
            _mask_url_credentials(k) if isinstance(k, str) else k: (
                _mask_url_credentials_deep(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_mask_url_credentials_deep(v) for v in value]
    if isinstance(value, tuple):
        items = [_mask_url_credentials_deep(v) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return value


# ---------------------------------------------------------------------------
# Cloud scheme gating
# ---------------------------------------------------------------------------


def _require_package(package_name: str, *, scheme: str, extra: str = "cloud") -> None:
    """Import ``package_name``, raising a user-friendly ImportError if absent.

    Factored out of :func:`_ensure_cloud_extra` so the missing-package branch
    can be exercised with a genuinely-absent package name (no mocking).

    Args:
        package_name: The importable module name to require.
        scheme: The URL scheme that triggered the requirement (for messaging).
        extra: The sleap-io extra that provides the package.

    Raises:
        ImportError: If ``package_name`` cannot be imported. The message
            includes the ``pip install 'sleap-io[<extra>]'`` hint.
    """
    try:
        importlib.import_module(package_name)
    except ImportError as e:
        raise ImportError(
            f"Loading {scheme}:// URLs requires the {package_name!r} package. "
            f"Install with: pip install 'sleap-io[{extra}]' "
            "(covers s3, gs/gcs, az/abfs)."
        ) from e


def _ensure_cloud_extra(scheme: str) -> None:
    """Raise a user-friendly ImportError for a cloud scheme missing its adapter.

    Args:
        scheme: The URL scheme being opened.

    Raises:
        ImportError: If ``scheme`` is a cloud scheme whose fsspec adapter
            package is not installed.
    """
    if scheme not in _CLOUD_SCHEMES:
        return
    _require_package(_CLOUD_PROTOCOL_TO_PACKAGE[scheme], scheme=scheme)


# ---------------------------------------------------------------------------
# aiohttp version check
# ---------------------------------------------------------------------------


def _warn_if_old_aiohttp(version_str: str) -> None:
    """Warn if ``version_str`` is below the safe minimum aiohttp version.

    Factored from :func:`_check_aiohttp_version` so the warning branch is
    testable by passing an old version string directly (no monkeypatch).

    Args:
        version_str: The installed aiohttp version (e.g. ``"3.13.0"``).
    """
    from packaging.version import Version

    if Version(version_str) < Version(_MIN_AIOHTTP):
        warnings.warn(
            f"aiohttp {version_str} is below sleap-io's minimum {_MIN_AIOHTTP} "
            "for safe cross-origin redirect header stripping. Upgrade with: "
            "pip install --upgrade 'aiohttp>=3.13.5'. The belt-and-suspenders "
            "redirect hook will still apply, but the built-in aiohttp safety "
            "is not guaranteed on this version.",
            RuntimeWarning,
            stacklevel=2,
        )


def _check_aiohttp_version() -> None:
    """Check the installed aiohttp version and warn if it is too old.

    Called at module import time. If aiohttp is not importable (it is a base
    dependency, so this should not happen in practice), the check is skipped.
    """
    try:
        import aiohttp
    except ImportError:  # pragma: no cover - aiohttp is a base dependency
        return
    _warn_if_old_aiohttp(aiohttp.__version__)


# ---------------------------------------------------------------------------
# fsspec filesystem builder
# ---------------------------------------------------------------------------


def _strip_cross_origin_headers(prev_url, new_url, headers) -> None:
    """Drop sensitive headers in-place when a redirect crosses origins.

    Factored out of the :func:`_safe_get_client` trace hook so the
    credential-stripping decision is directly unit-testable (the hook itself
    runs inside aiohttp's event-loop thread). Mutates ``headers`` in place,
    removing :data:`_SENSITIVE_HEADERS` (case-insensitive) only when the origin
    of ``new_url`` differs from ``prev_url``.

    Args:
        prev_url: The URL the request was redirected from (an ``aiohttp.URL``),
            or None if there is no prior URL (in which case nothing is done).
        new_url: The redirect target URL (an ``aiohttp.URL``), or None if it
            could not be determined (in which case nothing is done).
        headers: A mutable, case-insensitive header mapping to scrub in place.
    """
    if prev_url is None or new_url is None:
        return
    if prev_url.origin() != new_url.origin():
        for header in list(headers):
            if header.lower() in _SENSITIVE_HEADERS:
                headers.pop(header, None)


def _redirect_target(prev_url, response):
    """Resolve a redirect's target URL from its ``Location`` header.

    aiohttp's ``on_request_redirect`` trace hook fires when a redirect response
    is received but before the redirected request is built, so the target is
    not yet on ``params.url`` (which is still the *source* URL). The actual
    target is the ``Location`` header resolved against the source URL (handling
    relative redirects).

    Args:
        prev_url: The source request URL (an ``aiohttp.URL``).
        response: The redirect response (must expose ``.headers``), or None.

    Returns:
        The resolved target ``aiohttp.URL``, or None if there is no usable
        ``Location`` header (in which case the caller leaves headers untouched).
    """
    import yarl

    if response is None:
        return None
    location = response.headers.get("Location")
    if not location:
        return None
    try:
        return prev_url.join(yarl.URL(location))
    except (ValueError, TypeError):  # pragma: no cover - defensive: malformed URL
        return None


@functools.lru_cache(maxsize=None)
def _warn_proxies_off() -> None:
    """Warn, once per process, that proxy settings are being ignored."""
    warnings.warn(
        "sleap-io does not know how to keep this version of aiohttp from sending "
        "~/.netrc logins, so it is ignoring proxy settings for remote files.",
        RuntimeWarning,
        stacklevel=2,
    )


async def _safe_get_client(**client_kwargs: Any):
    """Build the aiohttp.ClientSession used for all HTTP access.

    A transfer may take as long as it needs: aiohttp's default 5 minute limit on
    the whole request is replaced by limits on connecting and on going without
    data, so a dead connection still fails. The limit on going without data also
    covers the wait for the response to start. Pass ``timeout`` to replace them.

    Proxies are taken from the environment (``HTTP_PROXY``, ``HTTPS_PROXY``,
    ``NO_PROXY``) or, on Windows and macOS when no proxy variables are set, from
    the system's proxy settings.

    Installs an ``on_request_redirect`` trace hook that drops
    ``Authorization`` / ``Cookie`` / ``Proxy-Authorization`` headers when a
    redirect crosses origins. aiohttp >= 3.13.5 already does this; the hook is
    belt-and-suspenders.

    Args:
        **client_kwargs: Forwarded to ``aiohttp.ClientSession``.

    Returns:
        A configured ``aiohttp.ClientSession``.
    """
    import aiohttp

    trace_config = aiohttp.TraceConfig()

    async def on_redirect(session, ctx, params):
        # In aiohttp 3.13.x the redirect hook fires with ``params.url`` still
        # pointing at the *source* request and an empty ``response.history``;
        # the target is the redirect ``Location`` resolved against the source.
        prev_url = params.url
        target = _redirect_target(prev_url, params.response)
        _strip_cross_origin_headers(prev_url, target, params.headers)

    trace_config.on_request_redirect.append(on_redirect)

    client_kwargs.setdefault(
        "timeout",
        aiohttp.ClientTimeout(
            total=None,
            connect=_CONNECT_TIMEOUT,
            sock_connect=_SOCK_CONNECT_TIMEOUT,
            sock_read=_SOCK_READ_TIMEOUT,
        ),
    )
    # ``trust_env`` turns on proxies, but also makes aiohttp log in to hosts listed
    # in ``~/.netrc``. We only want the proxies: credentials are sent only when the
    # caller passes them, and aiohttp raises if a netrc login meets an
    # ``Authorization`` header. The method is private, so if it is ever gone, give
    # up the proxies rather than send logins.
    trust_env = hasattr(aiohttp.ClientSession, "_get_netrc_auth")
    if not trust_env:
        _warn_proxies_off()
    session = aiohttp.ClientSession(
        trace_configs=[trace_config], trust_env=trust_env, **client_kwargs
    )
    # Not a plain assignment: in debug mode, aiohttp warns about those.
    object.__setattr__(session, "_get_netrc_auth", lambda host: None)
    return session


def _identity_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """Merge user headers but force ``Accept-Encoding: identity`` to win.

    Identity encoding is required on every ranged HTTP request to avoid the
    gzip/content-length ambiguity. Any user-supplied ``Accept-Encoding`` (in any
    casing, since aiohttp coalesces header keys case-insensitively) is dropped so
    the identity guarantee cannot be silently weakened.

    Args:
        headers: Optional user-supplied HTTP headers.

    Returns:
        A new header mapping with ``Accept-Encoding`` forced to ``identity``.
    """
    merged = {
        k: v for k, v in (headers or {}).items() if k.lower() != "accept-encoding"
    }
    merged["Accept-Encoding"] = "identity"
    return merged


def _gcs_filesystem():
    """Build the HTTP-only Google Cloud Storage filesystem.

    `fsspec.filesystem("gs")` gives `gcsfs.GCSFileSystem`, which since gcsfs
    2026.3 is a subclass that also speaks gRPC through `grpc.aio`: it opens a
    channel when it looks up a bucket's layout. `grpc.aio` does not survive a
    fork. Its poller thread is only in the parent, so a forked child (a
    `DataLoader` worker, `multiprocessing` with the "fork" start method) hangs
    when it frees the filesystem it inherited, which fsspec drops from its
    instance cache in the child, and when it makes a request of its own.

    The base class speaks HTTP only, which is all that reading an object takes,
    and a process that used it can fork. It does not read zonal buckets, which
    gcsfs serves over gRPC.

    Returns:
        The `gcsfs.core.GCSFileSystem` instance, shared like any fsspec
        filesystem built without arguments.
    """
    from gcsfs.core import GCSFileSystem

    return GCSFileSystem()


def _build_fsspec_filesystem(
    scheme: str,
    *,
    headers: dict[str, str] | None = None,
    block_size: int = 1 << 20,
    max_blocks: int = 32,
):
    """Build an fsspec ``AbstractFileSystem`` for ``scheme`` with our defaults.

    ``block_size`` / ``max_blocks`` are accepted for signature symmetry but are
    applied at ``fs.open(...)`` time (see :func:`open_url`), not on the
    filesystem constructor.

    Args:
        scheme: The URL scheme (``http``, ``https``, or a cloud scheme).
        headers: HTTP headers to send (HTTP/HTTPS only).
        block_size: Range block size in bytes (used by the caller).
        max_blocks: Max in-memory blocks per file (used by the caller).

    Returns:
        The configured fsspec filesystem.

    Raises:
        ImportError: If a cloud scheme's adapter package is missing.
    """
    import fsspec

    _ensure_cloud_extra(scheme)

    if scheme in ("http", "https"):
        from fsspec.implementations.http import HTTPFileSystem

        # Always set identity encoding to avoid the gzip/content-length
        # ambiguity for ranged reads (user headers cannot override it).
        merged = _identity_headers(headers)
        # ``skip_instance_cache`` opts out of fsspec's ``_Cached`` metaclass
        # instance cache. That cache keys on the constructor kwargs (including
        # the per-request ``headers`` dict) and never evicts, so a long-lived
        # process loading many URLs with rotating tokens would otherwise
        # accumulate one filesystem instance per distinct header set.
        return HTTPFileSystem(
            client_kwargs={"headers": merged},
            get_client=_safe_get_client,
            skip_instance_cache=True,
        )

    if scheme in _GCS_SCHEMES:
        return _gcs_filesystem()

    # s3 / az / abfs: fsspec's per-scheme registry handles auth via per-scheme
    # kwargs. PR 1 does not forward HTTP headers here.
    return fsspec.filesystem(scheme)


def _http_inner_options(headers: dict[str, str] | None) -> dict[str, Any]:
    """Build the inner-http options for chained ``simplecache::``/``filecache::``.

    Args:
        headers: Optional HTTP headers to forward.

    Returns:
        A mapping suitable for the ``http=`` kwarg of ``fsspec.open``.
    """
    merged = _identity_headers(headers)
    # ``skip_instance_cache`` keeps the inner http filesystem of a chained
    # ``simplecache::``/``filecache::`` open out of fsspec's never-evicting
    # per-args instance cache (see :func:`_build_fsspec_filesystem`).
    return {
        "client_kwargs": {"headers": merged},
        "get_client": _safe_get_client,
        "skip_instance_cache": True,
    }


# ---------------------------------------------------------------------------
# Open a URL
# ---------------------------------------------------------------------------


def _retry_after_seconds(e: BaseException) -> float | None:
    """Extract a ``Retry-After`` delay (seconds) from an HTTP error, if present.

    Only the integer-seconds form of ``Retry-After`` is honored (the
    HTTP-date form is ignored and falls back to exponential backoff).

    Args:
        e: The caught exception (its chain is searched for a response error).

    Returns:
        The non-negative ``Retry-After`` value in seconds, or None if the
        header is absent or not an integer.
    """
    resp = _find_response_error(e)
    if resp is None or resp.headers is None:
        return None
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(int(str(raw).strip()))
    except (TypeError, ValueError):
        return None
    return max(0.0, value)


def _retry_sleep_seconds(attempt: int, exc: BaseException) -> float:
    """Compute the sleep before the next attempt.

    Honors a server ``Retry-After`` header if present, else uses exponential
    backoff (``_RETRY_BACKOFF_BASE * 2**attempt``). The result is clamped to
    ``_RETRY_BACKOFF_MAX``.

    Args:
        attempt: Zero-based index of the attempt that just failed.
        exc: The exception from the failed attempt.

    Returns:
        Seconds to sleep before retrying.
    """
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return min(retry_after, _RETRY_BACKOFF_MAX)
    return min(_RETRY_BACKOFF_BASE * (2**attempt), _RETRY_BACKOFF_MAX)


def _open_with_retries(open_fn, *, url: str, retries: int):
    """Call ``open_fn()`` with retries on transient HTTP errors.

    Retries are attempted only for the statuses in :data:`_RETRYABLE_STATUSES`
    (429/500/502/503/504). All other errors (and a final retryable error after
    the budget is exhausted) are converted via :func:`_raise_remote`.

    Args:
        open_fn: A zero-argument callable that performs the open and returns a
            file-like object.
        url: The URL involved (for error redaction).
        retries: Maximum number of retries (so up to ``retries + 1`` attempts).

    Returns:
        Whatever ``open_fn()`` returns on success.

    Raises:
        RemoteIOError: If all attempts fail.
    """
    attempt = 0
    while True:
        try:
            return open_fn()
        except Exception as e:  # noqa: BLE001 - mapped via _raise_remote below
            status = _status_from_exception(e)
            if status in _RETRYABLE_STATUSES and attempt < retries:
                time.sleep(_retry_sleep_seconds(attempt, e))
                attempt += 1
                continue
            _raise_remote(e, url=url)


class _PauseGC:
    """Keep automatic garbage collection from running while the context is open.

    Reentrant and shared by all threads: collection is paused when the first context
    opens and resumes when the last one closes, if it was enabled to begin with. An
    explicit `gc.collect()` still runs.
    """

    def __init__(self):
        self._reset()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._after_fork)

    def _reset(self) -> None:
        self._lock = threading.Lock()
        self._depth = 0
        self._was_enabled = False

    def _after_fork(self) -> None:
        # The threads that held a context are not in the child: nobody would resume.
        if self._depth and self._was_enabled:
            gc.enable()
        self._reset()

    def __enter__(self) -> None:
        with self._lock:
            if self._depth == 0:
                self._was_enabled = gc.isenabled()
                gc.disable()
            self._depth += 1

    def __exit__(self, *exc_info) -> None:
        with self._lock:
            self._depth -= 1
            if self._depth == 0 and self._was_enabled:
                gc.enable()


_gc_paused = _PauseGC()


async def _nothing() -> None:
    """Do nothing, on the event loop."""


def _fetch_with_gc_paused(fetcher: Callable, loop: Any, start: int, end: int) -> bytes:
    """Fetch a byte range with garbage collection paused.

    h5py calls the file object it reads from while it holds its global lock, and
    fsspec makes the request on the thread of its event loop while the caller waits.
    If Python's garbage collector ran on that thread then and freed an h5py object,
    h5py would wait there for the lock: neither thread could go on, forever.

    Args:
        fetcher: The file's own function to fetch a range.
        loop: The event loop it makes requests on, or `None`.
        start: First byte.
        end: One past the last byte.

    Returns:
        The bytes.
    """
    with _gc_paused:
        data = fetcher(start, end)
        if loop is not None:
            # Let the event loop finish what the request left it to do, so that it is
            # idle, and starts no collection, by the time h5py goes on.
            from fsspec.asyn import sync

            sync(loop, _nothing)
        return data


def _pause_gc_in_fetches(file_like):
    """Make ``file_like`` (an fsspec buffered file) safe for h5py to read from.

    Only reads that make a request are affected, not those its cache answers. See
    :func:`_fetch_with_gc_paused`.
    """
    cache = getattr(file_like, "cache", None)
    fetcher = getattr(cache, "fetcher", None)
    if fetcher is not None:
        loop = getattr(getattr(file_like, "fs", None), "loop", None)
        cache.fetcher = functools.partial(_fetch_with_gc_paused, fetcher, loop)
    return file_like


def open_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    stream_mode: str = "auto",
    cache_storage: str | os.PathLike | None = None,
    cache_expiry: float | None = None,
    block_size: int = 1 << 20,
    max_blocks: int = 32,
    retries: int = 3,
):
    """Open ``url`` as a file-like object using the configured strategy.

    Args:
        url: The remote URL to open.
        headers: HTTP headers (HTTP/HTTPS only).
        stream_mode: One of ``"auto"`` (alias for ``"blockcache"``),
            ``"blockcache"``, ``"cache"`` (simplecache), ``"filecache"``, or
            ``"download"`` (ephemeral full read into BytesIO).
        cache_storage: Override the cache directory for cache/filecache modes.
        cache_expiry: TTL (seconds) for ``filecache`` revalidation. Defaults to
            3600 when not given.
        block_size: Range block size in bytes for ``blockcache``.
        max_blocks: Max in-memory LRU blocks per open file for ``blockcache``.
        retries: Maximum retries for transient HTTP errors (429/500/502/503/504),
            with exponential backoff honoring ``Retry-After``. Default: 3.

    Returns:
        A file-like object (fsspec buffered file or ``io.BytesIO``) ready to be
        passed to ``h5py.File(...)`` or a reader.

    Raises:
        RemoteIOError: For HTTP / connection failures.
        ImportError: For cloud schemes when the extra is not installed.
        ValueError: For an unrecognized ``stream_mode``.
    """
    # Google Drive share links resolve through a two-hop interstitial flow and
    # are full-prefetched into memory (Drive's HEAD 405 + quota-mid-stream
    # behavior makes lazy range reads unreliable). The streaming kwargs above
    # (stream_mode/cache/block_size/...) do not apply to this branch. Detection
    # (``_is_gdrive_url``) is local + pure stdlib; the resolver is imported
    # lazily only when a Drive URL is actually seen.
    if _is_gdrive_url(url):
        from sleap_io.io._gdrive import _open_gdrive

        return _open_gdrive(url, headers=headers)

    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    fs = _build_fsspec_filesystem(
        scheme, headers=headers, block_size=block_size, max_blocks=max_blocks
    )

    if stream_mode == "auto":
        stream_mode = "blockcache"

    if stream_mode not in ("blockcache", "cache", "filecache", "download"):
        raise ValueError(
            f"Invalid stream_mode={stream_mode!r}; expected one of "
            "{'auto', 'blockcache', 'cache', 'filecache', 'download'}."
        )

    if stream_mode == "blockcache":
        # The only mode that makes requests while h5py reads: the others have the
        # whole file before they return.
        def _open():
            return _pause_gc_in_fetches(
                fs.open(
                    url,
                    mode="rb",
                    cache_type="blockcache",
                    block_size=block_size,
                    # fsspec's BlockCache uses ``maxblocks`` (no underscore).
                    cache_options={"maxblocks": max_blocks},
                )
            )

    elif stream_mode == "cache":

        def _open():
            import fsspec

            # ``skip_instance_cache`` on the outer cache filesystem too: the
            # chained ``fsspec.open`` builds (and caches) a SimpleCacheFileSystem
            # eagerly, so without this the outer cache grows per distinct header
            # set even though the inner http fs is already skipped.
            simplecache_opts: dict[str, Any] = {"skip_instance_cache": True}
            if cache_storage is not None:
                _mark_cache_dir(cache_storage)
                simplecache_opts["cache_storage"] = str(cache_storage)
            if scheme in _GCS_SCHEMES:
                # A chained open would build the inner filesystem from fsspec's
                # registry instead of using `fs` (see :func:`_gcs_filesystem`).
                cache_fs = fsspec.filesystem("simplecache", fs=fs, **simplecache_opts)
                return cache_fs.open(url, mode="rb")
            return fsspec.open(
                f"simplecache::{url}",
                mode="rb",
                simplecache=simplecache_opts,
                http=_http_inner_options(headers),
            ).open()

    elif stream_mode == "filecache":

        def _open():
            import fsspec

            options: dict[str, Any] = {
                "expiry_time": cache_expiry if cache_expiry is not None else 3600,
                # See the ``cache`` branch above: skip fsspec's instance cache on
                # the outer WholeFileCacheFileSystem so it does not grow per
                # distinct header set in a long-lived process.
                "skip_instance_cache": True,
            }
            if cache_storage is not None:
                _mark_cache_dir(cache_storage)
                options["cache_storage"] = str(cache_storage)
            if scheme in _GCS_SCHEMES:
                # As in the ``cache`` branch: wrap `fs`, not a chained open.
                cache_fs = fsspec.filesystem("filecache", fs=fs, **options)
                return cache_fs.open(url, mode="rb")
            return fsspec.open(
                f"filecache::{url}",
                mode="rb",
                filecache=options,
                http=_http_inner_options(headers),
            ).open()

    else:  # stream_mode == "download"

        def _open():
            with fs.open(url, mode="rb") as src:
                return io.BytesIO(src.read())

    return _open_with_retries(_open, url=url, retries=retries)


def open_remote_h5(url: str, *, headers: dict[str, str] | None = None):
    """Open a remote HDF5 file for membership/existence probing.

    Thin convenience wrapper around :func:`open_url` using ``blockcache`` mode,
    used by ``Video.exists`` to probe a remote ``.slp``/``pkg.slp`` URL.

    Args:
        url: The remote HDF5 URL.
        headers: Optional HTTP headers.

    Returns:
        A file-like object suitable for ``h5py.File(...)``.
    """
    return open_url(url, headers=headers, stream_mode="blockcache")


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


def _find_response_error(e: BaseException):
    """Find a wrapped ``aiohttp.ClientResponseError`` in an exception chain.

    fsspec wraps the underlying ``aiohttp.ClientResponseError`` as the
    ``__cause__`` (or ``__context__``) of a ``FileNotFoundError`` for HTTP error
    responses, so the HTTP status is not visible on the top-level exception.
    This walks the chain (bounded) to recover it.

    Args:
        e: The caught exception.

    Returns:
        The first ``aiohttp.ClientResponseError`` found in ``e``'s cause/context
        chain (including ``e`` itself), or None if there is none.
    """
    import aiohttp

    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, aiohttp.ClientResponseError):
            return cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


def _status_from_exception(e: BaseException) -> int | None:
    """Return the HTTP status of an exception (unwrapping fsspec's wrapper).

    Args:
        e: The caught exception.

    Returns:
        The HTTP status code if an ``aiohttp.ClientResponseError`` is found in
        the chain, else None.
    """
    resp = _find_response_error(e)
    return resp.status if resp is not None else None


def _redacted_cause_summary(e: BaseException) -> str:
    """Build a credential-safe one-line summary of an exception.

    aiohttp / fsspec exceptions embed the raw request URL (which may include a
    userinfo password or a ``?token=`` query parameter) in their string form.
    This returns ``"<TypeName>: <redacted message>"`` so the summary can be
    surfaced to users for debugging without leaking credentials. The message
    is run through :func:`_redact_text`.

    Args:
        e: The underlying exception.

    Returns:
        A redacted, single-line summary (type name plus redacted message).
    """
    try:
        raw = str(e)
    except Exception:
        # Some exceptions (e.g. an aiohttp.ClientResponseError without a
        # request_info) raise from their own __str__; fall back to the type name.
        return type(e).__name__
    redacted = _redact_text(raw)
    redacted = redacted.replace("\n", " ").replace("\r", " ").strip()
    if redacted:
        return f"{type(e).__name__}: {redacted}"
    return type(e).__name__


def _raise_remote(e: BaseException, *, url: str) -> None:
    """Convert an aiohttp/fsspec exception into a :class:`RemoteIOError`.

    The original exception is deliberately *not* chained (``from None``): its
    string form embeds the raw URL (credentials, ``?token=``), which
    :func:`traceback.format_exception` would otherwise leak via ``__cause__`` /
    ``__context__``. A redacted summary is preserved on the raised error
    instead (see :func:`_redacted_cause_summary`).

    Args:
        e: The caught exception.
        url: The URL involved (redacted before display).

    Raises:
        RemoteIOError: Always (this function never returns normally).
    """
    import aiohttp

    if isinstance(e, RemoteIOError):
        raise e

    summary = _redacted_cause_summary(e)

    # fsspec wraps HTTP error responses (e.g. as FileNotFoundError); recover the
    # underlying ClientResponseError from the chain so the status is preserved.
    resp = _find_response_error(e)
    if resp is not None:
        msg = {
            404: "file not found",
            416: "range past end of file",
            412: "file changed since cached (ETag mismatch)",
        }.get(resp.status, f"HTTP {resp.status}")
        err = RemoteIOError(msg, url=url, status=resp.status, cause_summary=summary)
    elif isinstance(e, aiohttp.ClientConnectorError):
        err = RemoteIOError("connection error", url=url, cause_summary=summary)
    elif isinstance(e, aiohttp.ClientPayloadError):
        err = RemoteIOError("truncated body", url=url, cause_summary=summary)
    elif isinstance(e, asyncio.TimeoutError):
        err = RemoteIOError("timeout", url=url, cause_summary=summary)
    else:
        err = RemoteIOError(
            f"unexpected error: {type(e).__name__}", url=url, cause_summary=summary
        )

    # Break the credential-bearing chain: `raise ... from None` clears
    # `__cause__` and sets `__suppress_context__`, so `traceback.format_exception`
    # never prints the raw aiohttp/fsspec exception (whose string embeds the raw
    # URL). The redacted `cause_summary` carries the useful debugging info.
    raise err from None


# ---------------------------------------------------------------------------
# Magic-byte sniffing
# ---------------------------------------------------------------------------


def _identify_magic(head: bytes) -> str:
    """Classify a byte prefix into a format family.

    Args:
        head: The first bytes of a file (typically 16).

    Returns:
        One of ``"hdf5"``, ``"json"``, ``"csv"``, ``"zip"``, or ``"unknown"``.
    """
    for prefix, fmt in _FORMAT_MAGIC:
        if head.startswith(prefix):
            return fmt
    # CSV: non-empty, ASCII-printable (plus tab/CR/LF), contains a comma.
    if head and all(32 <= b < 127 or b in (9, 10, 13) for b in head) and b"," in head:
        return "csv"
    return "unknown"


def _sniff_format(url: str, *, headers: dict | None = None) -> str:
    """Fetch the first 16 bytes of ``url`` and identify the format family.

    Args:
        url: The remote URL to sniff.
        headers: Optional HTTP headers.

    Returns:
        One of ``"hdf5"``, ``"json"``, ``"csv"``, ``"zip"``, ``"unknown"``.

    Raises:
        RemoteIOError: For HTTP / connection failures.
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    fs = _build_fsspec_filesystem(scheme, headers=headers)
    try:
        with fs.open(url, mode="rb") as f:
            head = f.read(16)
    except Exception as e:
        _raise_remote(e, url=url)
    return _identify_magic(head)


def _head_or_range_probe(url: str, *, headers: dict[str, str] | None = None) -> bool:
    """Check whether ``url`` exists via a HEAD request, falling back to a Range.

    Some servers reject HEAD (405); in that case a single-byte
    ``Range: bytes=0-0`` GET is used.

    Args:
        url: The remote URL to probe.
        headers: Optional HTTP headers.

    Returns:
        True if the resource appears to exist and is reachable, else False.
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    try:
        fs = _build_fsspec_filesystem(scheme, headers=headers)
        try:
            return bool(fs.exists(url))
        except Exception:  # pragma: no cover - defensive: fsspec's _exists
            # swallows HTTP/ClientError internally and returns a bool, so this
            # only fires for unusual non-HTTP failures. Fall back to a tiny
            # ranged read in case HEAD is unsupported.
            with fs.open(url, mode="rb") as f:
                f.read(1)
            return True
    except Exception:  # pragma: no cover - defensive: filesystem construction
        # or the ranged-read fallback failing is not reachable via real servers.
        return False


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------


def _mark_cache_dir(cache_storage: str | os.PathLike) -> None:
    """Write the sleap-io marker file into ``cache_storage`` (idempotent).

    The marker opts a directory into :func:`clear_remote_cache`, preventing
    accidental deletion of files in unrelated directories.

    Args:
        cache_storage: The cache directory to mark.
    """
    cache_dir = pathlib.Path(cache_storage).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / _CACHE_MARKER_NAME
    if not marker.exists():
        marker.touch()


def clear_remote_cache(
    *,
    older_than: float | None = None,
    cache_storage: str | os.PathLike | None = None,
) -> int:
    """Clear sleap-io's fsspec remote cache.

    Only deletes files whose names match fsspec's cache-key pattern (sha-style
    hex hashes, optionally with a ``.tags`` sidecar), preventing accidental
    deletion of unrelated files if ``cache_storage`` points at a shared dir.

    Args:
        older_than: If set, only delete files whose modification time is older
            than this many seconds.
        cache_storage: The cache directory to clear. Required to contain the
            sleap-io marker file. fsspec's built-in default cache directory is a
            per-process temporary directory (the ``"TMP"`` sentinel), which is
            not a stable, clearable location, so an explicit path is required
            here.

    Returns:
        The number of files deleted.

    Raises:
        RuntimeError: If ``cache_storage`` is None, a forbidden path (root,
            ``$HOME``), or does not contain the sleap-io cache marker file.
    """
    if cache_storage is None:
        raise RuntimeError(
            "clear_remote_cache requires an explicit cache_storage path: "
            "the same path passed to load_slp(..., cache_storage=...). fsspec's "
            "default cache directory is a per-process temporary directory and "
            "cannot be cleared reliably."
        )
    cache_dir = pathlib.Path(cache_storage).expanduser().resolve()

    forbidden = {pathlib.Path("/").resolve(), pathlib.Path.home().resolve()}
    if cache_dir in forbidden:
        raise RuntimeError(
            f"Refusing to clear cache: cache_storage={str(cache_dir)!r} is a "
            "forbidden path (root, $HOME, etc.)."
        )

    marker = cache_dir / _CACHE_MARKER_NAME
    if not marker.exists():
        raise RuntimeError(
            f"Refusing to clear cache: {str(cache_dir)!r} does not contain a "
            f"sleap-io cache marker file ({_CACHE_MARKER_NAME!r}). It was not "
            "written by sleap-io."
        )

    deleted = 0
    now = time.time()
    for p in cache_dir.iterdir():
        if not p.is_file():
            continue
        if not _CACHE_KEY_PATTERN.match(p.name):
            continue
        if older_than is not None:
            if (now - p.stat().st_mtime) < older_than:
                continue
        p.unlink()
        deleted += 1

    return deleted


# ---------------------------------------------------------------------------
# Download to local disk
# ---------------------------------------------------------------------------


def _filename_from_url(url: str) -> str | None:
    """Derive a safe local filename from the path component of ``url``.

    The URL path is percent-decoded *before* the basename is taken so that
    encoded separators (``%2F``) or dot-segments (``%2E%2E``) cannot survive into
    the result and turn a directory destination into a path-traversal write. The
    returned value is always a bare filename (no directory components); bare
    ``.``/``..`` and empty results yield None. URL paths are always
    ``/``-separated, so :mod:`posixpath` is used regardless of the host platform.

    Args:
        url: The remote URL.

    Returns:
        The decoded basename of the URL path (e.g. ``labels.slp`` for
        ``https://host/data/labels.slp``), or None if the URL has no usable
        basename (e.g. it ends in ``/``, has an empty path, or reduces to a
        dot-segment). Query strings and fragments are ignored.
    """
    path = urllib.parse.urlparse(url).path
    decoded = urllib.parse.unquote(path).replace("\\", "/")
    base = posixpath.basename(decoded)
    if base in ("", ".", ".."):
        return None
    return base


def _resolve_target_path(
    dest: str | os.PathLike | None, filename: str | None
) -> pathlib.Path | None:
    """Resolve the local file path to download into.

    Args:
        dest: The user-provided destination. ``None`` means the current
            directory; a path to an existing directory (or a string ending in a
            path separator) means "into that directory"; anything else is treated
            as the exact output file path.
        filename: The filename to use when ``dest`` designates a directory (or is
            None). May itself be None if it could not be derived yet.

    Returns:
        The resolved output :class:`~pathlib.Path`, or None if a directory
        destination was given (or ``dest`` is None) but no ``filename`` is
        available yet -- the caller must resolve the name another way (e.g. by
        inspecting a Google Drive ``Content-Disposition`` after fetching).
    """
    if dest is None:
        return pathlib.Path(filename) if filename else None

    dest_path = pathlib.Path(dest)
    is_dir = dest_path.is_dir() or os.fspath(dest).endswith(("/", os.sep))
    if is_dir:
        return (dest_path / filename) if filename else None
    return dest_path


def _download_callback(progress: bool, url: str):
    """Build an fsspec transfer callback (a ``tqdm`` bar or a no-op).

    Args:
        progress: Whether to show a progress bar.
        url: The URL being downloaded (its basename labels the bar; no
            credentials are included).

    Returns:
        An ``fsspec`` callback object to pass to ``fs.get_file(..., callback=)``.
    """
    import fsspec.callbacks

    if not progress:
        return fsspec.callbacks.DEFAULT_CALLBACK
    return fsspec.callbacks.TqdmCallback(
        tqdm_kwargs={
            "desc": f"Downloading {_filename_from_url(_redact_url(url)) or 'file'}",
            "unit": "B",
            "unit_scale": True,
            "unit_divisor": 1024,
        }
    )


def _write_atomic(target: pathlib.Path, write_fn) -> pathlib.Path:
    """Write ``target`` atomically via a uniquely-named sibling temp file.

    ``write_fn(tmp_path)`` performs the actual write to a temporary sibling path;
    on success it is atomically renamed onto ``target`` (same directory, so the
    rename is atomic and never crosses a filesystem boundary). On any error the
    partial file is removed so an interrupted transfer never leaves a truncated
    file at ``target``. The temp name is unique (via :func:`tempfile.mkstemp`) so
    two concurrent downloads to the same target do not clobber each other's
    in-flight file.

    Args:
        target: The final output path. Its parent is created if needed.
        write_fn: A callable taking the temporary :class:`~pathlib.Path` to write.

    Returns:
        The resolved (absolute) ``target`` path.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=target.name + ".", suffix=".part"
    )
    os.close(fd)
    tmp = pathlib.Path(tmp_name)
    try:
        write_fn(tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target.resolve()


def _download_fsspec(
    url: str,
    target: pathlib.Path,
    *,
    headers: dict[str, str] | None,
    progress: bool,
    retries: int,
) -> pathlib.Path:
    """Stream an HTTP/cloud URL to ``target`` (atomic, retried).

    Args:
        url: The HTTP/HTTPS or cloud URL to download.
        target: The local output path.
        headers: Optional HTTP headers (HTTP/HTTPS only).
        progress: Whether to show a ``tqdm`` progress bar.
        retries: Maximum retries for transient HTTP errors.

    Returns:
        The resolved local path of the downloaded file.

    Raises:
        RemoteIOError: For HTTP / connection failures.
        ImportError: For cloud schemes when the ``[cloud]`` extra is missing.
    """
    scheme = urllib.parse.urlparse(url).scheme.lower()
    fs = _build_fsspec_filesystem(scheme, headers=headers)

    def _write(tmp: pathlib.Path) -> None:
        def _fetch():
            # Build a fresh callback per attempt so a retried transfer starts a
            # clean progress bar rather than reusing a half-finished one. Both
            # fsspec callbacks (TqdmCallback / DEFAULT_CALLBACK) expose close().
            callback = _download_callback(progress, url)
            try:
                fs.get_file(url, str(tmp), callback=callback)
            finally:
                callback.close()

        _open_with_retries(_fetch, url=url, retries=retries)

    return _write_atomic(target, _write)


def _download_gdrive(
    url: str,
    *,
    dest: str | os.PathLike | None,
    headers: dict[str, str] | None,
    overwrite: bool,
) -> pathlib.Path:
    """Download a Google Drive share URL to local disk.

    Drive files are fully buffered in memory by the resolver (Drive rejects
    ``HEAD`` and can interrupt ranged reads), so the buffered bytes are written
    to disk here. The output filename comes from ``dest`` when it names a file,
    otherwise from the Drive ``Content-Disposition`` filename.

    Args:
        url: A Google Drive / Docs share URL.
        dest: The destination (see :func:`download`).
        headers: Optional HTTP headers to forward.
        overwrite: Whether to overwrite an existing destination.

    Returns:
        The resolved local path of the downloaded (or already-present) file.

    Raises:
        ValueError: If no destination filename can be determined.
        RemoteIOError: For HTTP failures, quota/permission pages, or an oversize
            file.
    """
    from sleap_io.io._gdrive import _open_gdrive_with_name

    buf, name = _open_gdrive_with_name(url, headers=headers)
    target = _resolve_target_path(dest, name)
    if target is None:
        raise ValueError(
            "Could not determine a destination filename for the Google Drive "
            f"file ({_redact_url(url)}); pass an explicit file path as `dest`."
        )
    if target.is_dir():
        raise IsADirectoryError(
            f"Destination resolves to an existing directory: {target} (the "
            "resolved filename collides with a subdirectory); pass an explicit "
            "file path as `dest`."
        )
    if target.exists() and not overwrite:
        return target.resolve()
    return _write_atomic(target, lambda tmp: tmp.write_bytes(buf.getvalue()))


def download(
    url: str,
    dest: str | os.PathLike | None = None,
    *,
    headers: dict[str, str] | None = None,
    overwrite: bool = False,
    progress: bool = True,
    retries: int = 3,
) -> pathlib.Path:
    """Download a remote file to local disk.

    A simple, protocol-agnostic replacement for ``curl``/``wget`` in notebooks
    and demos. Supports the same URL schemes as :func:`~sleap_io.load_file`:
    ``http``/``https``, cloud storage (``s3``/``gs``/``gcs``/``az``/``abfs`` --
    requires ``pip install 'sleap-io[cloud]'``), and Google Drive share links.
    Unlike the streaming :func:`~sleap_io.load_slp` path, this writes the bytes
    to a local file (streamed to disk for HTTP/cloud, buffered in memory for
    Drive) and returns the path.

    For ``http``/``https`` URLs, a transfer has no overall time limit, but fails if
    the server sends nothing for 60 seconds, including before the response starts.
    Proxies are taken from the ``HTTP_PROXY``, ``HTTPS_PROXY`` and ``NO_PROXY``
    environment variables or, on Windows and macOS when no proxy variables are set,
    from the system's proxy settings.

    Args:
        url: The remote URL to download.
        dest: Where to write the file. If ``None`` (default), the file is written
            to the current directory using the filename from the URL. If ``dest``
            is an existing directory (or a string ending in a path separator), the
            file is written inside it using the URL filename. Otherwise ``dest``
            is treated as the exact output path. Parent directories are created as
            needed.
        headers: Optional HTTP headers (HTTP/HTTPS only), e.g.
            ``{"Authorization": "Bearer <token>"}``.
        overwrite: If False (default) and the destination already exists, the
            existing file is returned without re-downloading (idempotent, so
            re-running a notebook cell does not re-fetch large files). Set True to
            force a fresh download.
        progress: If True (default), show a ``tqdm`` progress bar (HTTP/cloud
            only; Drive downloads are buffered in memory without a byte bar).
        retries: Maximum retries for transient HTTP errors (429/500/502/503/504),
            with exponential backoff honoring ``Retry-After``. Applies to
            HTTP/cloud only; Google Drive files are fetched in a single buffered
            request and are not retried. Default: 3.

    Returns:
        The local :class:`~pathlib.Path` of the downloaded (or already-present)
        file, resolved to an absolute path.

    Raises:
        ValueError: If ``url`` is not a remote URL, or no destination filename
            could be determined (the URL has no basename and ``dest`` does not
            name a file).
        IsADirectoryError: If the destination resolves to an existing directory.
        RemoteIOError: For HTTP / connection failures.
        ImportError: For cloud schemes when the ``[cloud]`` extra is not
            installed.

    Examples:
        Download to the current directory (filename from the URL)::

            import sleap_io as sio

            path = sio.download("https://example.com/labels.slp")  # ./labels.slp

        Download into a directory, or to an exact path::

            sio.download("s3://bucket/run/video.mp4", "data/")  # data/video.mp4
            sio.download("https://example.com/a.slp", "downloads/b.slp")

        Fetch then load::

            labels = sio.load_slp(sio.download(url))
    """
    if not _is_url(url):
        raise ValueError(
            "download() expects a remote URL (http/https/s3/gs/gcs/az/abfs or a "
            f"Google Drive link), got: {_redact_url(os.fspath(url))!r}. There is "
            "nothing to download for a local path or unsupported scheme."
        )

    is_gdrive = _is_gdrive_url(url)

    # For HTTP/cloud the filename is known up front (URL basename), so an existing
    # destination can be returned without any network access. Google Drive URLs
    # carry no filename, so the target may be unknown until the bytes (and their
    # Content-Disposition) are fetched -- defer those to _download_gdrive.
    filename = None if is_gdrive else _filename_from_url(url)
    target = _resolve_target_path(dest, filename)

    if target is not None and target.is_dir():
        raise IsADirectoryError(
            f"Destination resolves to an existing directory: {target} (the URL "
            "basename collides with a subdirectory); pass an explicit file path "
            "as `dest`."
        )

    if target is not None and target.exists() and not overwrite:
        return target.resolve()

    if is_gdrive:
        return _download_gdrive(url, dest=dest, headers=headers, overwrite=overwrite)

    if target is None:
        raise ValueError(
            "Could not determine a destination filename from the URL "
            f"({_redact_url(url)}); pass an explicit file path as `dest`."
        )

    return _download_fsspec(
        url,
        target,
        headers=headers,
        progress=progress,
        retries=retries,
    )


# Run the aiohttp version check at import time (cheap; warns on downgrade).
_check_aiohttp_version()
