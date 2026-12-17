"""Unit and network tests for sleap_io.io._remote.

The first half of this module exercises the pure / local-filesystem logic
(URL detection, redaction, magic-byte sniffing, error mapping, cache helpers).
The second half drives real HTTP requests through ``open_url`` /
``_build_fsspec_filesystem`` / ``_sniff_format`` against a loopback
``pytest-httpserver`` so the cross-origin credential-stripping trace hook,
retry/backoff logic, and HTTP-status mapping are exercised end-to-end. No
test in this module requires live internet access; the lone optional
live-internet test is marked ``@pytest.mark.live``.
"""

import asyncio
import builtins
import gc
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import warnings
from collections import namedtuple
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import aiohttp
import fsspec
import fsspec.asyn
import pytest
from aiohttp.client_reqrep import ConnectionKey
from fsspec.implementations.cached import (
    SimpleCacheFileSystem,
    WholeFileCacheFileSystem,
)
from fsspec.implementations.http import HTTPFileSystem
from multidict import CIMultiDict
from pytest_httpserver import HTTPServer
from werkzeug.wrappers import Response
from yarl import URL

from sleap_io.io import _gdrive, _remote
from sleap_io.io._gdrive import (
    _filename_from_disposition,
    _is_gdrive_url,
    _open_gdrive,
    _open_gdrive_with_name,
    _parse_gdrive,
    _url_from_confirmation,
)
from sleap_io.io._remote import (
    _CACHE_MARKER_NAME,
    _MASKED_ONLY_SCHEMES,
    _RETRY_BACKOFF_BASE,
    _SENSITIVE_QUERY_PARAMS,
    _URL_SCHEMES,
    RemoteIOError,
    _build_fsspec_filesystem,
    _filename_from_url,
    _find_response_error,
    _head_or_range_probe,
    _http_inner_options,
    _identify_magic,
    _identity_headers,
    _is_url,
    _mark_cache_dir,
    _mask_url_credentials,
    _mask_url_credentials_deep,
    _raise_remote,
    _redact_exception,
    _redact_names,
    _redact_text,
    _redact_url,
    _redacted_cause_summary,
    _redacting_errors,
    _redirect_target,
    _require_package,
    _resolve_target_path,
    _retry_after_seconds,
    _retry_sleep_seconds,
    _safe_get_client,
    _sniff_format,
    _status_from_exception,
    _strip_cross_origin_headers,
    _warn_if_old_aiohttp,
    _warn_proxies_off,
    clear_remote_cache,
    download,
    open_remote_h5,
    open_url,
)

#: HDF5 superblock signature followed by filler; serves as a sniffable body.
_HDF5_BODY = b"\x89HDF\r\n\x1a\n" + b"\x00" * 128


def _make_range_handler(body: bytes):
    """Return a werkzeug handler that honors HTTP Range requests for ``body``.

    fsspec's ``blockcache`` cache type issues ``Range`` requests; a plain
    ``respond_with_data`` server (200 with no ranged support) is rejected by
    fsspec. This handler answers ``HEAD`` (with ``Content-Length`` /
    ``Accept-Ranges``) and ranged / full ``GET`` requests.

    Args:
        body: The full response body to serve.

    Returns:
        A callable suitable for ``HTTPServer.respond_with_handler``.
    """
    import re

    total = len(body)

    def _handler(request):
        if request.method == "HEAD":
            resp = Response(b"", status=200)
            resp.headers["Content-Length"] = str(total)
            resp.headers["Accept-Ranges"] = "bytes"
            return resp
        rng = request.headers.get("Range")
        if rng:
            match = re.match(r"bytes=(\d+)-(\d*)", rng)
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else total - 1
            end = min(end, total - 1)
            chunk = body[start : end + 1]
            resp = Response(chunk, status=206)
            resp.headers["Content-Range"] = f"bytes {start}-{end}/{total}"
            resp.headers["Accept-Ranges"] = "bytes"
            return resp
        resp = Response(body, status=200)
        resp.headers["Content-Length"] = str(total)
        resp.headers["Accept-Ranges"] = "bytes"
        return resp

    return _handler


# ---------------------------------------------------------------------------
# _is_url
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        # Windows absolute paths -> not URLs (scheme is the drive letter).
        ("C:/Users/foo.slp", False),
        ("C:\\Users\\foo.slp", False),
        ("D:\\data\\labels.slp", False),
        # Relative / bare local paths.
        ("./labels.slp", False),
        ("../data/labels.slp", False),
        ("labels.slp", False),
        ("/abs/unix/path.slp", False),
        # Remote schemes.
        ("http://example.com/x.slp", True),
        ("https://slp.sh/4M16VD/labels.slp", True),
        ("s3://bucket/key.slp", True),
        ("gs://bucket/key.slp", True),
        ("gcs://bucket/key.slp", True),
        ("az://container/key.slp", True),
        ("abfs://container/key.slp", True),
        # Unsupported scheme.
        ("ftp://host/x.slp", False),
        ("file:///tmp/x.slp", False),
        # Edge cases.
        ("", False),
    ],
)
def test_is_url_boundaries(value, expected):
    """_is_url distinguishes remote URLs from local/Windows paths."""
    assert _is_url(value) is expected


def test_is_url_case_insensitive():
    """Scheme matching is case-insensitive."""
    assert _is_url("S3://bucket/key") is True
    assert _is_url("HTTPS://host/x") is True
    assert _is_url("Https://host/x") is True


def test_is_url_pathlike():
    """os.PathLike inputs are handled and treated as local paths."""
    assert _is_url(Path("C:/Users/foo.slp")) is False
    assert _is_url(Path("labels.slp")) is False


def test_is_url_non_string_non_pathlike():
    """Non str/PathLike inputs return False rather than raising."""
    assert _is_url(123) is False  # type: ignore[arg-type]
    assert _is_url(None) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _redact_url
# ---------------------------------------------------------------------------


def test_redact_url_userinfo():
    """Userinfo (user:pass@) is replaced with ***:***."""
    out = _redact_url("https://user:pass@host.example/path/labels.slp")
    assert "user" not in out
    assert "pass" not in out
    assert "***:***@host.example" in out
    assert out.startswith("https://")
    assert out.endswith("/path/labels.slp")


def test_redact_url_token_query_params():
    """Token-like query parameters have their values redacted."""
    out = _redact_url("https://host/x?token=SECRET&access_token=ABC&sig=XYZ&keep=ok")
    assert "SECRET" not in out
    assert "ABC" not in out
    assert "XYZ" not in out
    # Non-sensitive params are preserved.
    assert "keep=ok" in out


def test_redact_url_no_credentials_unchanged():
    """A URL with no credentials is returned essentially unchanged."""
    url = "https://host.example/path/labels.slp"
    assert _redact_url(url) == url


def test_redact_url_userinfo_and_token_combined():
    """Both userinfo and token query params are redacted together."""
    out = _redact_url("https://u:p@host/x?x-amz-security-token=TOK&sas=SAS")
    assert "u:p" not in out
    assert "TOK" not in out
    assert "SAS" not in out
    assert "***:***@host" in out


@pytest.mark.parametrize(
    "value, redacted",
    [
        # Userinfo, whatever the password holds: a URL parser stops at the `/`, `?`
        # or `#`, so `a` would be a port; it can't be, so the password runs on.
        ("https://me:SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:a/SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:a/SECRET@x.test", "https://***:***@x.test"),
        ("https://me:a@SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:a:SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:a?SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:a#SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:%53ECRET%2F1@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:SEC RET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        # A link written as a Windows path, with backslashes.
        ("https:\\me:SECRET@x.test\\v.mp4", "https:\\***:***@x.test\\v.mp4"),
        # Every scheme, not only the ones sleap-io opens.
        ("ftp://me:SECRET@x.test/v.mp4", "ftp://***:***@x.test/v.mp4"),
        (
            "abfss://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfss://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "abfs://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfs://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        # The names a saved file masks, in the query and in the fragment.
        ("https://x.test/v.mp4?token=SECRET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?TOKEN=SECRET", "https://x.test/v.mp4?TOKEN=***"),
        ("https://x.test/v.mp4?%74oken=SECRET", "https://x.test/v.mp4?%74oken=***"),
        ("https://x.test/v.mp4?token=SEC%2FRET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?token=SEC RET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?token=a?SECRET", "https://x.test/v.mp4?token=***"),
        (
            "https://x.test/v.mp4?a=1&access_token=SECRET&b=2",
            "https://x.test/v.mp4?a=1&access_token=***&b=2",
        ),
        (
            "s3://b/v.mp4?x-amz-security-token=SECRET",
            "s3://b/v.mp4?x-amz-security-token=***",
        ),
        ("az://c/v.mp4?sas=SECRET", "az://c/v.mp4?sas=***"),
        (
            "az://videos@acct.blob.core.windows.net/v.mp4?sv=1&sig=SECRET",
            "az://videos@acct.blob.core.windows.net/v.mp4?sv=1&sig=***",
        ),
        ("https://x.test/v.mp4#token=SECRET", "https://x.test/v.mp4#token=***"),
        (
            "https://x.test/cb#access_token=SECRET&x=1",
            "https://x.test/cb#access_token=***&x=1",
        ),
        ("https://x.test/v.mp4#/r?token=SECRET", "https://x.test/v.mp4#/r?token=***"),
        # A secret's name inside another parameter's value is still found.
        (
            "https://x.test/v.mp4?a=1?token=SECRET",
            "https://x.test/v.mp4?a=1?token=***",
        ),
        # Signed links: a message has no reason to keep a signature.
        (
            "https://b.s3.amazonaws.com/v.mp4?X-Amz-Algorithm=AWS4-HMAC-SHA256"
            "&X-Amz-Credential=AKIASECRET%2F20261123%2Fus-east-1%2Fs3%2Faws4_request"
            "&X-Amz-Date=20261123T000000Z&X-Amz-Expires=3600"
            "&X-Amz-SignedHeaders=host&X-Amz-Signature=SECRET",
            "https://b.s3.amazonaws.com/v.mp4?X-Amz-Algorithm=AWS4-HMAC-SHA256"
            "&X-Amz-Credential=***&X-Amz-Date=20261123T000000Z&X-Amz-Expires=3600"
            "&X-Amz-SignedHeaders=host&X-Amz-Signature=***",
        ),
        (
            "https://storage.googleapis.com/b/v.mp4?X-Goog-Algorithm=GOOG4-RSA-SHA256"
            "&X-Goog-Credential=svcSECRET&X-Goog-Expires=60&X-Goog-Signature=SECRET",
            "https://storage.googleapis.com/b/v.mp4?X-Goog-Algorithm=GOOG4-RSA-SHA256"
            "&X-Goog-Credential=***&X-Goog-Expires=60&X-Goog-Signature=***",
        ),
        (
            "https://d1.cloudfront.net/v.mp4?Expires=1&Signature=SECRET"
            "&Key-Pair-Id=SECRET",
            "https://d1.cloudfront.net/v.mp4?Expires=1&Signature=***&Key-Pair-Id=***",
        ),
        # Other names that say they hold a secret.
        ("https://x.test/v.mp4?api_key=SECRET", "https://x.test/v.mp4?api_key=***"),
        ("https://x.test/v.mp4?apiKey=SECRET", "https://x.test/v.mp4?apiKey=***"),
        ("https://x.test/v.mp4?key=SECRET", "https://x.test/v.mp4?key=***"),
        ("https://x.test/v.mp4?password=SECRET", "https://x.test/v.mp4?password=***"),
        (
            "https://x.test/v.mp4?client_secret=SECRET",
            "https://x.test/v.mp4?client_secret=***",
        ),
        (
            "https://x.test/v.mp4?accessToken=SECRET",
            "https://x.test/v.mp4?accessToken=***",
        ),
        # Names written as one word.
        ("https://x.test/v.mp4?apitoken=SECRET", "https://x.test/v.mp4?apitoken=***"),
        ("https://x.test/v.mp4?secretkey=SECRET", "https://x.test/v.mp4?secretkey=***"),
        ("https://x.test/v.mp4?accesskey=SECRET", "https://x.test/v.mp4?accesskey=***"),
        (
            "https://x.test/v.mp4?sessiontoken=SECRET",
            "https://x.test/v.mp4?sessiontoken=***",
        ),
        # A `;` separates parameters too.
        ("https://x.test/v.mp4?a=1;token=SECRET", "https://x.test/v.mp4?a=1;token=***"),
        # A link inside another link's parameter.
        (
            "https://x.test/v.mp4?redirect=https://me:SECRET@h2.test/x",
            "https://x.test/v.mp4?redirect=https://***:***@h2.test/x",
        ),
        (
            "see https://x.test/cb?next=ftp://me:SECRET@h2.test/x for more",
            "see https://x.test/cb?next=ftp://***:***@h2.test/x for more",
        ),
    ],
)
def test_redact_url_masks_every_credential(value, redacted):
    """A message shows no credential of a link, whatever form it takes."""
    assert _redact_url(value) == redacted
    assert "SECRET" not in _redact_url(value)
    # Masking twice changes nothing.
    assert _redact_url(redacted) == redacted


@pytest.mark.parametrize(
    "value, redacted",
    [
        # Links in text, and a parameter cut from one.
        (
            "GET https://me:SECRET@x.test/v.mp4?token=SECRET failed: 403.",
            "GET https://***:***@x.test/v.mp4?token=*** failed: 403.",
        ),
        (
            "PyAV does not support `https://x.test/v.mp4?X-Amz-Signature=SECRET`",
            "PyAV does not support `https://x.test/v.mp4?X-Amz-Signature=***`",
        ),
        ("could not open y.slp?token=SECRET", "could not open y.slp?token=***"),
        # A sentence's punctuation is not part of a value.
        (
            "GET https://x.test/v.mp4?token=SECRET, retrying.",
            "GET https://x.test/v.mp4?token=***, retrying.",
        ),
        ("(see y.slp?key=SECRET)", "(see y.slp?key=***)"),
        ("y.slp?token=SECRET.", "y.slp?token=***."),
        ("y.slp?token=SECRET; cause=x", "y.slp?token=***; cause=x"),
        # A message that starts with a link: the rest is not read as a password.
        (
            "https://me:a/SECRET@x.test/v.mp4 failed, ask admin@example.org",
            "https://***:***@x.test/v.mp4 failed, ask admin@example.org",
        ),
        (
            "`https://x.test` failed for me@example.org?token=SECRET",
            "`https://x.test` failed for me@example.org?token=***",
        ),
        (
            "simplecache::https://me:SECRET@x.test/v.slp",
            "simplecache::https://***:***@x.test/v.slp",
        ),
    ],
)
def test_redact_text_masks_links_in_a_message(value, redacted):
    """A message shows no credential of the links in it, and keeps its words."""
    assert _redact_text(value) == redacted
    assert _redact_text(redacted) == redacted


@pytest.mark.parametrize(
    "value",
    [
        "https://x.test/path/labels.slp",
        "https://x.test",
        "HTTP://X.TEST/a b.mp4?x=1 2",
        "https://x.test/a%20b.mp4?x=\u00e9#frag",
        "https://x.test/v.mp4?a=b&c=d+e&f=%7E&version=3",
        "https://x.test/v.mp4?sigma=b&keyframe=c&monkey=d&sasquatch=e",
        "https://cdn.test/npm/pkg@1.2.3/v.mp4",
        "https://x.test:8080/a@b.mp4",
        "http://[::1]:8080/a@b.mp4?x=1",
        "s3://bucket/run@2/v=1/a.mp4",
        "https://x.test/v.mp4 by me@example.org",
        "abfs://videos@acct.dfs.core.windows.net/exp1/v.mp4",
        "az://videos@acct.blob.core.windows.net/exp1/v.mp4?sv=2020&se=2030",
        "https://b.s3.amazonaws.com/v.mp4?X-Amz-Expires=60&X-Amz-SignedHeaders=host",
        "/Users/me@corp/run=1/v.mp4",
        "C:\\Users\\me\\b.mp4",
        "tests/data/videos/centered_pair_low_quality.mp4",
        "me@example.org",
        "x=1 and y=2",
        "",
    ],
)
def test_redact_url_leaves_the_rest_alone(value):
    """A message keeps a value with no credential character for character."""
    assert _redact_url(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "https://me:SECRET@x.test/v.mp4",
        "https://me:a/SECRET@x.test/v.mp4",
        "https://x.test/v.mp4#token=SECRET",
        "https://x.test/v.mp4#/r?token=SECRET",
        "abfs://c:SEC/RET@acct.dfs.core.windows.net/v.mp4",
        "sleap-track https://x.test/v.mp4?token=SECRET --x=1",
        "file y.slp?token=SECRET.",
    ]
    + [
        f"https://x.test/v.mp4?{name}=SECRET"
        for name in sorted(_SENSITIVE_QUERY_PARAMS)
    ],
)
def test_redact_url_is_as_strict_as_a_saved_file(value):
    """What a saved file masks, a message masks too."""
    assert "SEC" not in _mask_url_credentials(value)
    assert "SEC" not in _redact_url(value)


def test_redact_names_masks_each_filename():
    """A list of names (an image sequence) is masked name by name."""
    names = ["https://x.test/0.png?token=SECRET", "https://x.test/1.png"]
    assert _redact_names(names) == ["https://x.test/0.png?token=***", names[1]]
    assert _redact_names(Path("a/b.mp4")) == Path("a/b.mp4")
    # A link that has been through `Path` keeps one slash, read forward on
    # Windows too.
    assert _redact_names(Path("https://me:SECRET@x.test/v.mp4")) == (
        "https:/***:***@x.test/v.mp4"
    )
    assert _redact_names(PureWindowsPath("https://me:SECRET@x.test/v.mp4")) == (
        "https:/***:***@x.test/v.mp4"
    )
    assert _redact_names(PureWindowsPath("C:/data/v.mp4")) == PureWindowsPath(
        "C:/data/v.mp4"
    )
    assert _redact_names(None) is None


def test_redact_exception_masks_args_filename_and_notes():
    """An exception from other code is masked in place and keeps its type."""
    error = FileNotFoundError(2, "No such file", "https://me:SECRET@x.test/v.mp4")
    # As `add_note` (Python 3.11+) would.
    error.__notes__ = ["while reading https://x.test/v.mp4?token=SECRET"]
    assert _redact_exception(error) is error
    assert error.filename == "https://***:***@x.test/v.mp4"
    assert "SECRET" not in str(error)
    assert error.__notes__ == ["while reading https://x.test/v.mp4?token=***"]


def test_redact_exception_masks_and_cuts_the_chain():
    """A chained exception is masked, or cut if its text can't be."""

    class Opaque(Exception):
        def __str__(self):
            return "GET https://x.test/v.mp4?token=SECRET"

    inner = ValueError("PyAV does not support `https://x.test/v.mp4?sig=SECRET`")
    outer = OSError("`pyav` can not handle the given uri.")
    outer.__context__ = inner
    _redact_exception(outer)
    assert outer.__context__ is inner
    assert "SECRET" not in str(inner)

    outer = OSError("can not read")
    outer.__cause__ = Opaque()
    _redact_exception(outer)
    assert outer.__cause__ is None

    # An exception whose own text can't be masked is replaced.
    replaced = _redact_exception(Opaque())
    assert isinstance(replaced, RemoteIOError)
    assert "SECRET" not in str(replaced)


def test_redact_exception_keeps_types_and_tracebacks():
    """Non-string arguments and exception groups are masked; types stay."""
    error = ValueError(("open", "https://x.test/v.mp4?token=SECRET"))
    assert _redact_exception(error) is error
    assert "SECRET" not in str(error)

    group_type = getattr(builtins, "ExceptionGroup", None)  # Python 3.11+
    if group_type is not None:
        group = group_type("g", [ValueError("https://x.test/v.mp4#token=SECRET")])
        assert _redact_exception(group) is group
        assert "SECRET" not in str(group.exceptions[0])

    class Opaque(Exception):
        def __str__(self):
            return "GET https://x.test/v.mp4?token=SECRET"

    try:
        raise Opaque()
    except Opaque as e:
        replaced = _redact_exception(e)
    assert replaced.__traceback__ is not None


def test_redact_text_takes_time_in_proportion_to_the_message():
    """Long messages are masked in one pass, not once per link or per character."""
    cases = [
        str(["https://x.test/v.mp4?token=SECRET"] * 8000),
        " ".join(["ab://me:SECRET@y"] * 20000),
        "https://x.test/" + "a" * 200000 + "?token=SECRET",
        "https://h/?r=" * 20000 + "https://me:SECRET@h/",
        "y.slp?token=SECRET" + "." * 20000,
    ]
    start = time.perf_counter()
    for value in cases:
        assert "SECRET" not in _redact_text(value)
    assert time.perf_counter() - start < 5


def test_redact_url_leaves_a_remote_io_error_alone():
    """A message that is already masked comes back unchanged."""
    message = str(RemoteIOError("timeout", url="https://x.test/v.slp?token=SECRET"))
    assert _redact_text(message) == message


def test_redacting_errors_passes_clean_exceptions_through():
    """An exception with no credential leaves the block as it came."""
    error = ValueError("frame 3 out of range")
    with pytest.raises(ValueError) as exc_info:
        with _redacting_errors():
            raise error
    assert exc_info.value is error


def test_redacting_errors_masks_a_traceback():
    """Nothing in a printed traceback shows the credential."""
    # Built here so that no line the traceback quotes holds the secret.
    url = "https://x.test/v.mp4?X-Amz-Signature=" + "SECRET"

    @_redacting_errors()
    def read():
        try:
            raise ValueError(f"bad uri `{url}`")
        except ValueError as e:
            raise OSError("can not handle the given uri") from e

    with pytest.raises(OSError) as exc_info:
        read()
    text = "".join(traceback.format_exception(exc_info.value))
    assert "SECRET" not in text
    assert "X-Amz-Signature=***" in text


# ---------------------------------------------------------------------------
# _identify_magic
# ---------------------------------------------------------------------------


def test_identify_magic_hdf5():
    """The HDF5 superblock signature classifies as hdf5."""
    assert _identify_magic(b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00") == "hdf5"


def test_identify_magic_json_object():
    """A leading '{' classifies as json."""
    assert _identify_magic(b'{"version": 1}') == "json"


def test_identify_magic_json_array():
    """A leading '[' classifies as json."""
    assert _identify_magic(b"[1, 2, 3]") == "json"


def test_identify_magic_zip():
    r"""The PK\x03\x04 signature classifies as zip."""
    assert _identify_magic(b"PK\x03\x04rest-of-zip") == "zip"


def test_identify_magic_csv():
    """ASCII-printable bytes with a comma classify as csv."""
    assert _identify_magic(b"a,b,c\n1,2,3") == "csv"


def test_identify_magic_garbage_unknown():
    """Binary garbage classifies as unknown."""
    assert _identify_magic(b"\x00\x01\x02\xff\xfe") == "unknown"


def test_identify_magic_empty_unknown():
    """Empty head is unknown (not spuriously csv)."""
    assert _identify_magic(b"") == "unknown"


def test_identify_magic_ascii_no_comma_unknown():
    """ASCII without a comma is not csv."""
    assert _identify_magic(b"hello world\n") == "unknown"


# ---------------------------------------------------------------------------
# _mask_url_credentials
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, masked",
    [
        ("https://x.test/v.mp4?token=SECRET", "https://x.test/v.mp4?token=***"),
        (
            "https://x.test/v.mp4?a=1&access_token=SECRET&b=2",
            "https://x.test/v.mp4?a=1&access_token=***&b=2",
        ),
        ("https://x.test/v.mp4?TOKEN=SECRET", "https://x.test/v.mp4?TOKEN=***"),
        # A URL parser reads this name as `token`.
        ("https://x.test/v.mp4?%74oken=SECRET", "https://x.test/v.mp4?%74oken=***"),
        ("https://x.test/v.mp4?token=SEC/RET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?token=SEC%2FRET", "https://x.test/v.mp4?token=***"),
        # A dot is where `Path.stem` and `splitext` would cut a JWT in two.
        ("https://x.test/v.mp4?token=SEC.RET.X", "https://x.test/v.mp4?token=***"),
        # What's around the token stays, even what a URL parser would rewrite.
        (
            "https://x.test/a b.mp4?name=a b&token=SECRET&c=%7E",
            "https://x.test/a b.mp4?name=a b&token=***&c=%7E",
        ),
        (
            "https://x.test/v.mp4?name=o'b&token=SECRET",
            "https://x.test/v.mp4?name=o'b&token=***",
        ),
        # A whole URL runs to the next `&`, whatever is in the value.
        ("https://x.test/v.mp4?token=SEC RET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?token=SEC'RET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?TOKEN=SEC RET", "https://x.test/v.mp4?TOKEN=***"),
        ("https://x.test/v.mp4#token=SECRET", "https://x.test/v.mp4#token=***"),
        ("https://x.test/v.mp4#a=1&token=SECRET", "https://x.test/v.mp4#a=1&token=***"),
        ("https://x.test/v.mp4#/r?token=SECRET", "https://x.test/v.mp4#/r?token=***"),
        ("https://x.test/v.mp4#token=SEC RET", "https://x.test/v.mp4#token=***"),
        ("https://x.test/v.mp4#%74oken=SECRET", "https://x.test/v.mp4#%74oken=***"),
        ("https://me:SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:SEC RET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:SECRET@x.test", "https://***:***@x.test"),
        ("https://me:SE@CRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        # These aren't hosts, so what's in front of the `@` is a password.
        (
            "https://me:SECRET@host:notaport/v.mp4",
            "https://***:***@host:notaport/v.mp4",
        ),
        (
            "https://me:SEC/RET@host:notaport/v.mp4",
            "https://***:***@host:notaport/v.mp4",
        ),
        ("https://me:SEC/RET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:SEC?RET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("https://me:SECRET@[::1]:8080/v.mp4", "https://***:***@[::1]:8080/v.mp4"),
        (
            "https://me:SECRET@x.test/v.mp4?token=SECRET#sig=SECRET",
            "https://***:***@x.test/v.mp4?token=***#sig=***",
        ),
        ("gs://me:SECRET@bucket/v.mp4", "gs://***:***@bucket/v.mp4"),
        ("gs://bucket/v.mp4?sig=SECRET", "gs://bucket/v.mp4?sig=***"),
        (
            "s3://bucket/v.mp4?x-amz-security-token=SECRET",
            "s3://bucket/v.mp4?x-amz-security-token=***",
        ),
        ("az://container/v.mp4?sas=SECRET", "az://container/v.mp4?sas=***"),
        # Before the `@` of an Azure link is the container; a SAS is its secret.
        (
            "az://videos@acct.blob.core.windows.net/v.mp4?sv=1&sig=SECRET",
            "az://videos@acct.blob.core.windows.net/v.mp4?sv=1&sig=***",
        ),
        # A `user:password` is still one.
        (
            "abfs://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfs://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "AZ://me:SECRET@acct.blob.core.windows.net/v.mp4",
            "AZ://***:***@acct.blob.core.windows.net/v.mp4",
        ),
        # A container name can't hold a `:`, so this is a password.
        (
            "abfs://c:SEC/RET@acct.dfs.core.windows.net/v.mp4",
            "abfs://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        # Other spellings of remote stores: sleap-io doesn't open them, and masks
        # them as it masks `abfs://`.
        (
            "abfss://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfss://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "ABFSS://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "ABFSS://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "abfss://c:SEC/RET@acct.dfs.core.windows.net/v.mp4",
            "abfss://***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        # What `Path` makes of it, since it isn't a URL to sleap-io.
        (
            "abfss:/me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfss:/***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sv=1&sig=SECRET",
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sv=1&sig=***",
        ),
        (
            "abfss://videos@acct.dfs.core.windows.net/v.mp4#sig=SECRET",
            "abfss://videos@acct.dfs.core.windows.net/v.mp4#sig=***",
        ),
        # What only a whole-link mask sees: an encoded name, a value with a space.
        (
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sv=1&%73ig=SECRET",
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sv=1&%73ig=***",
        ),
        (
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sig=SEC RET",
            "abfss://videos@acct.dfs.core.windows.net/v.mp4?sig=***",
        ),
        (
            "wasbs://me:SECRET@acct.blob.core.windows.net/v.mp4",
            "wasbs://***:***@acct.blob.core.windows.net/v.mp4",
        ),
        (
            "wasb://me:SECRET@acct.blob.core.windows.net/v.mp4",
            "wasb://***:***@acct.blob.core.windows.net/v.mp4",
        ),
        (
            "adl://me:SECRET@acct.azuredatalakestore.net/v.mp4",
            "adl://***:***@acct.azuredatalakestore.net/v.mp4",
        ),
        ("s3a://AKIA:SECRET@bucket/v.mp4", "s3a://***:***@bucket/v.mp4"),
        ("s3n://AKIA:SECRET@bucket/v.mp4", "s3n://***:***@bucket/v.mp4"),
        ("sftp://me:SECRET@host/v.mp4", "sftp://***:***@host/v.mp4"),
        ("ssh://me:SECRET@host:22/v.mp4", "ssh://***:***@host:22/v.mp4"),
        ("ftp://me:SECRET@host/v.mp4", "ftp://***:***@host/v.mp4"),
        ("smb://me:SECRET@host/share/v.mp4", "smb://***:***@host/share/v.mp4"),
        ("webdav://me:SECRET@host/v.mp4", "webdav://***:***@host/v.mp4"),
        ("webdavs://me:SECRET@host/v.mp4", "webdavs://***:***@host/v.mp4"),
        ("davs://me:SECRET@host/v.mp4", "davs://***:***@host/v.mp4"),
        ("ftps://me:SECRET@host/v.mp4", "ftps://***:***@host/v.mp4"),
        ("oss://AKID:SECRET@bucket/v.mp4", "oss://***:***@bucket/v.mp4"),
        (
            "sleap-track abfss://me:SECRET@acct.dfs.core.windows.net/v.mp4 --x=1",
            "sleap-track abfss://***:***@acct.dfs.core.windows.net/v.mp4 --x=1",
        ),
        (
            "rsync from sftp://me:SECRET@host/v.mp4",
            "rsync from sftp://***:***@host/v.mp4",
        ),
        # A URL that's been through `Path` has lost a slash, and still says it.
        ("https:/x.test/0.png?token=SECRET", "https:/x.test/0.png?token=***"),
        ("https:/me:SECRET@x.test/0.png", "https:/***:***@x.test/0.png"),
        # A name cut from a URL no longer looks like one, and still says it.
        ("v.mp4?token=SECRET", "v.mp4?token=***"),
        ("v.mp4?TOKEN=SECRET", "v.mp4?TOKEN=***"),
        ("/some/dir/v.mp4?a=1&token=SECRET", "/some/dir/v.mp4?a=1&token=***"),
        ("v.mp4&token=SECRET", "v.mp4&token=***"),
        ("v.mp4#token=SECRET", "v.mp4#token=***"),
        # A URL inside another, or inside a line of text.
        (
            "https://proxy.test/?https://b.test/y.slp?token=SECRET",
            "https://proxy.test/?https://b.test/y.slp?token=***",
        ),
        (
            "sleap-track https://x.test/3.mp4?token=SECRET --batch-size 4",
            "sleap-track https://x.test/3.mp4?token=*** --batch-size 4",
        ),
        (
            "sleap-track https://me:SECRET@x.test/3.mp4 --batch-size 4",
            "sleap-track https://***:***@x.test/3.mp4 --batch-size 4",
        ),
        ("{'filename': 'v.mp4?token=SECRET'}", "{'filename': 'v.mp4?token=***'}"),
        ("Saw v.mp4?token=SECRET.", "Saw v.mp4?token=***."),
    ],
)
def test_mask_url_credentials_masks_only_the_credential(value, masked):
    """A credential is masked and every other character stays as it was."""
    assert _mask_url_credentials(value) == masked
    # Masking what's masked changes nothing, so a saved file can be saved again.
    assert _mask_url_credentials(masked) == masked


@pytest.mark.parametrize(
    "value",
    [
        "https://x.test",
        "HTTP://X.TEST/a b.mp4?x=1 2",
        "https://x.test/a%20b.mp4?x=\u00e9#frag",
        "https://x.test/v.mp4?a=b&c=d+e&f=%7E",
        "https://x.test/v.mp4?token=***",
        "https://x.test/v.mp4?token=",
        "https://x.test/v.mp4?token",
        "https://***:***@x.test/v.mp4",
        # Close to a listed name isn't one.
        "https://x.test/v.mp4?tokens=a&x_token=b&signature_version=c&sigma=d",
        # An `@` in a path is not a password.
        "https://cdn.test/npm/pkg@1.2.3/v.mp4",
        "https://x.test:8080/a@b.mp4",
        "http://[::1]/a@b.mp4",
        "http://[::1]:8080/a@b.mp4?x=1",
        "https://x.test/v.mp4 by me@example.org",
        "gs://bucket/a b.mp4",
        "s3://bucket/run@2/v=1/a.mp4",
        # Azure's `<container>@<account>` form names no user.
        "abfs://videos@myaccount.dfs.core.windows.net/exp1/v.mp4",
        "az://videos@myaccount.blob.core.windows.net/exp1/v.mp4",
        "ABFS://videos@myaccount.dfs.core.windows.net/v.mp4",
        "abfs://videos@myaccount.dfs.core.windows.net:443/v.mp4",
        "sleap-track abfs://videos@acct.dfs.core.windows.net/v.mp4 --x=1",
        # So does the same form in the other Azure spellings, and a user name alone
        # is no secret in the other stores sleap-io masks but doesn't open.
        "abfss://videos@myaccount.dfs.core.windows.net/exp1/v.mp4",
        "abfss:/videos@myaccount.dfs.core.windows.net/exp1/v.mp4",
        "ABFSS://videos@myaccount.dfs.core.windows.net:443/v.mp4",
        "wasbs://videos@myaccount.blob.core.windows.net/v.mp4",
        "wasb://videos@myaccount.blob.core.windows.net/v.mp4",
        "adl://myaccount.azuredatalakestore.net/a@b.mp4",
        "sleap-track abfss://videos@acct.dfs.core.windows.net/v.mp4 --x=1",
        "s3a://bucket/run@2/v.mp4",
        "sftp://me@host/v.mp4",
        "ssh://git@host:22/v.mp4",
        "ftp://host:2121/a@b.mp4",
        "smb://host/share/a@b.mp4",
        "smb://WORKGROUP;me@host/share/v.mp4",
        "davs://me@host/v.mp4",
        # Not a store sleap-io masks: fsspec's `<org>:<repo>@<ref>` holds no password.
        "github://org:repo@main/v.mp4",
        # S3 and GCS signed links are kept whole.
        "s3://bucket/v.mp4?X-Amz-Credential=AKIA&X-Amz-Signature=abc",
        "https://storage.googleapis.com/b/v.mp4?X-Goog-Signature=abc",
        "https://host:notaport/v.mp4",
        "https://host:notaport/v.mp4?x=1",
        "/Users/me/a b#1?%.mp4",
        "/Users/me@corp/run=1/v.mp4",
        "C:\\Users\\me\\b.mp4",
        "tests/data/videos/centered_pair_low_quality.mp4",
        "\u65e5\u672c\u8a9e.mp4",
        "me@example.org",
        "",
    ],
)
def test_mask_url_credentials_leaves_the_rest_alone(value):
    """A value with nothing to mask comes back byte for byte."""
    assert _mask_url_credentials(value) == value


@pytest.mark.parametrize("scheme", sorted(_MASKED_ONLY_SCHEMES))
def test_masked_only_schemes_are_not_urls_to_sleap_io(scheme):
    """Masking a scheme's links doesn't make them URLs to sleap-io."""
    assert scheme not in _URL_SCHEMES
    assert not _is_url(f"{scheme}://videos@acct.example.net/v.mp4")
    assert _mask_url_credentials(f"{scheme}://me:SECRET@acct.example.net/v.mp4") == (
        f"{scheme}://***:***@acct.example.net/v.mp4"
    )


def test_redact_url_and_mask_url_credentials_keep_the_rest():
    """Neither a message nor a file rewrites what holds no credential."""
    url = "https://x.test/a.mp4?a=b c&d=%7E"
    assert _redact_url(url) == url
    assert _mask_url_credentials(url) == url


@pytest.mark.parametrize("name", sorted(_SENSITIVE_QUERY_PARAMS))
def test_mask_url_credentials_covers_every_listed_param(name):
    """Whatever is on the list is masked, in all the ways a value can quote it."""
    for value in (
        f"https://x.test/v.mp4?{name}=VALUE",
        f"https://x.test/v.mp4?{name.upper()}=VALUE",
        f"https://x.test/v.mp4?a=b&{name}=VA LUE",
        f"https://x.test/v.mp4#{name}=VALUE",
        f"v.mp4?{name}=VALUE",
        f"Saw https://x.test/v.mp4?{name}=VALUE today.",
    ):
        assert "VA" not in _mask_url_credentials(value)


def test_mask_url_credentials_takes_a_path():
    """A filename can be a `Path`."""
    assert _mask_url_credentials(Path("a/v.mp4")) == os.fspath(Path("a/v.mp4"))
    assert _mask_url_credentials(Path("v.mp4?token=SECRET")) == "v.mp4?token=***"


def test_mask_url_credentials_deep_masks_every_string():
    """Every string is masked at any depth, keys too, and the input isn't touched."""
    point = namedtuple("point", ["url", "n"])
    value = {
        "filename": "https://x.test/1.slp?token=SECRET",
        "merge_history": [{"source_filename": "https://x.test/2.slp?sig=SECRET"}],
        "pair": ("https://x.test/3.slp?token=SECRET", 3),
        "point": point("https://x.test/4.slp?token=SECRET", 4),
        "https://x.test/5.mp4?token=SECRET": [0, 0, 10, 10],
        7: None,
        "ok": True,
        "ratio": 0.5,
        "path": Path("a/b.mp4"),
    }
    before = repr(value)
    assert _mask_url_credentials_deep(value) == {
        "filename": "https://x.test/1.slp?token=***",
        "merge_history": [{"source_filename": "https://x.test/2.slp?sig=***"}],
        "pair": ("https://x.test/3.slp?token=***", 3),
        "point": point("https://x.test/4.slp?token=***", 4),
        "https://x.test/5.mp4?token=***": [0, 0, 10, 10],
        7: None,
        "ok": True,
        "ratio": 0.5,
        "path": Path("a/b.mp4"),
    }
    assert isinstance(_mask_url_credentials_deep(value)["point"], point)
    assert repr(value) == before


# ---------------------------------------------------------------------------
# RemoteIOError
# ---------------------------------------------------------------------------


def test_remote_io_error_is_oserror():
    """RemoteIOError subclasses OSError for graceful degradation."""
    assert issubclass(RemoteIOError, OSError)


def test_remote_io_error_carries_status_and_redacted_url():
    """RemoteIOError stores the status and a redacted URL."""
    err = RemoteIOError(
        "file not found",
        url="https://user:pass@host/x?token=SECRET",
        status=404,
    )
    assert err.status == 404
    assert err.url is not None
    assert "user" not in err.url
    assert "pass" not in err.url
    assert "SECRET" not in err.url
    msg = str(err)
    assert "status=404" in msg
    assert "SECRET" not in msg
    assert "pass" not in msg


def test_remote_io_error_no_url_no_status():
    """RemoteIOError with neither url nor status has a clean message."""
    err = RemoteIOError("boom")
    assert err.url is None
    assert err.status is None
    assert str(err) == "boom"


def test_remote_io_error_stores_redacted_cause_summary():
    """A redacted cause summary is stored and surfaced without chaining."""
    err = RemoteIOError("wrap", cause_summary="ValueError: inner")
    # The raw exception is never chained (no credential leak via __cause__).
    assert err.__cause__ is None
    assert err.cause_summary == "ValueError: inner"
    assert "cause=ValueError: inner" in str(err)


def test_redacted_cause_summary_redacts_embedded_url():
    """A URL embedded in an exception message is redacted in the summary."""
    e = FileNotFoundError(
        "GET https://user:s3cr3t@host/missing.slp?token=TOPSECRET -> 404"
    )
    summary = _redacted_cause_summary(e)
    assert "s3cr3t" not in summary
    assert "TOPSECRET" not in summary
    assert summary.startswith("FileNotFoundError:")


def test_redacted_cause_summary_empty_message():
    """An exception with no message degrades to just its type name."""
    assert _redacted_cause_summary(ValueError()) == "ValueError"


# ---------------------------------------------------------------------------
# _raise_remote mapping
# ---------------------------------------------------------------------------


def _make_response_error(
    status: int, *, headers: dict[str, str] | None = None
) -> aiohttp.ClientResponseError:
    """Construct a real aiohttp.ClientResponseError with the given status.

    Args:
        status: HTTP status code to set on the error.
        headers: Optional response headers (e.g. ``{"Retry-After": "5"}``).
    """
    return aiohttp.ClientResponseError(
        request_info=None,
        history=(),
        status=status,
        message="err",
        headers=headers,
    )


def test_raise_remote_maps_404():
    """Aiohttp 404 maps to RemoteIOError(status=404)."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(_make_response_error(404), url="https://host/x")
    assert ei.value.status == 404
    assert "file not found" in str(ei.value)


def test_raise_remote_maps_416():
    """Aiohttp 416 maps to RemoteIOError(status=416)."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(_make_response_error(416), url="https://host/x")
    assert ei.value.status == 416
    assert "range past end of file" in str(ei.value)


def test_raise_remote_maps_generic_5xx():
    """An unmapped status maps to a generic RemoteIOError carrying the status."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(_make_response_error(503), url="https://host/x")
    assert ei.value.status == 503
    assert "HTTP 503" in str(ei.value)


def test_raise_remote_maps_connector_error():
    """aiohttp.ClientConnectorError maps to a connection-error RemoteIOError."""
    key = ConnectionKey("host.example", 443, True, None, None, None, None)
    cce = aiohttp.ClientConnectorError(key, OSError("dns fail"))
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(cce, url="https://host/x")
    assert ei.value.status is None
    assert "connection error" in str(ei.value)


def test_raise_remote_maps_timeout():
    """asyncio.TimeoutError maps to a timeout RemoteIOError."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(asyncio.TimeoutError(), url="https://host/x")
    assert ei.value.status is None
    assert "timeout" in str(ei.value)


def test_raise_remote_maps_payload_error():
    """aiohttp.ClientPayloadError maps to a truncated-body RemoteIOError."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(aiohttp.ClientPayloadError("short"), url="https://host/x")
    assert ei.value.status is None
    assert "truncated body" in str(ei.value)


def test_raise_remote_passthrough_remote_io_error():
    """An existing RemoteIOError is re-raised unchanged."""
    original = RemoteIOError("already wrapped", status=418)
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(original, url="https://host/x")
    assert ei.value is original


def test_raise_remote_unknown_exception():
    """An unrecognized exception is wrapped as an unexpected RemoteIOError."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(KeyError("nope"), url="https://host/x")
    assert ei.value.status is None
    assert "unexpected error" in str(ei.value)


def test_raise_remote_redacts_url_in_error():
    """Credentials in the URL are redacted in the raised error."""
    with pytest.raises(RemoteIOError) as ei:
        _raise_remote(
            _make_response_error(404),
            url="https://user:pass@host/x?token=SECRET",
        )
    assert "pass" not in str(ei.value)
    assert "SECRET" not in str(ei.value)


# ---------------------------------------------------------------------------
# _find_response_error / _status_from_exception (fsspec wrapper unwrapping)
# ---------------------------------------------------------------------------


def test_find_response_error_unwraps_cause_chain():
    """A ClientResponseError wrapped as __cause__ is recovered from the chain."""
    inner = _make_response_error(404)
    wrapper = FileNotFoundError("url")
    wrapper.__cause__ = inner
    assert _find_response_error(wrapper) is inner


def test_find_response_error_unwraps_context_chain():
    """A ClientResponseError reachable only via __context__ is recovered."""
    inner = _make_response_error(500)
    wrapper = OSError("boom")
    wrapper.__context__ = inner
    assert _find_response_error(wrapper) is inner


def test_find_response_error_none_when_absent():
    """An exception chain with no ClientResponseError returns None."""
    assert _find_response_error(ValueError("nope")) is None


def test_find_response_error_handles_cycle():
    """A cyclic cause/context chain does not loop forever."""
    a = ValueError("a")
    b = ValueError("b")
    a.__cause__ = b
    b.__cause__ = a
    assert _find_response_error(a) is None


def test_status_from_exception_unwraps():
    """_status_from_exception returns the wrapped status, or None."""
    wrapper = FileNotFoundError("url")
    wrapper.__cause__ = _make_response_error(416)
    assert _status_from_exception(wrapper) == 416
    assert _status_from_exception(ValueError("x")) is None


# ---------------------------------------------------------------------------
# Retry backoff helpers
# ---------------------------------------------------------------------------


def test_retry_after_seconds_integer():
    """An integer Retry-After header is parsed to seconds."""
    err = _make_response_error(429, headers={"Retry-After": "5"})
    assert _retry_after_seconds(err) == 5.0


def test_retry_after_seconds_absent_header():
    """A response error without a Retry-After header returns None."""
    assert _retry_after_seconds(_make_response_error(429)) is None


def test_retry_after_seconds_non_integer_returns_none():
    """A non-integer (HTTP-date) Retry-After value falls back to None."""
    err = _make_response_error(429, headers={"Retry-After": "Wed, 21 Oct 2025 GMT"})
    assert _retry_after_seconds(err) is None


def test_retry_after_seconds_no_response_error_returns_none():
    """A non-HTTP exception has no Retry-After."""
    assert _retry_after_seconds(ValueError("x")) is None


def test_retry_sleep_seconds_exponential_backoff():
    """Without Retry-After, sleep grows exponentially from the base."""
    exc = _make_response_error(500)
    assert _retry_sleep_seconds(0, exc) == _RETRY_BACKOFF_BASE
    assert _retry_sleep_seconds(1, exc) == _RETRY_BACKOFF_BASE * 2
    assert _retry_sleep_seconds(2, exc) == _RETRY_BACKOFF_BASE * 4


def test_retry_sleep_seconds_honors_retry_after():
    """A Retry-After header overrides the exponential backoff."""
    exc = _make_response_error(429, headers={"Retry-After": "2"})
    assert _retry_sleep_seconds(5, exc) == 2.0


# ---------------------------------------------------------------------------
# _mark_cache_dir
# ---------------------------------------------------------------------------


def test_mark_cache_dir_creates_marker(tmp_path):
    """_mark_cache_dir creates the directory and writes the marker file."""
    target = tmp_path / "cache" / "nested"
    _mark_cache_dir(target)
    assert (target / _CACHE_MARKER_NAME).exists()


def test_mark_cache_dir_idempotent(tmp_path):
    """Calling _mark_cache_dir twice does not error and keeps one marker."""
    _mark_cache_dir(tmp_path)
    _mark_cache_dir(tmp_path)
    assert (tmp_path / _CACHE_MARKER_NAME).exists()


# ---------------------------------------------------------------------------
# _require_package
# ---------------------------------------------------------------------------


def test_require_package_missing_raises_with_cloud_hint():
    """A genuinely-absent package raises ImportError with the cloud hint."""
    pkg = "definitely_not_installed_pkg_xyz_12345"
    with pytest.raises(ImportError) as ei:
        _require_package(pkg, scheme="s3")
    msg = str(ei.value)
    assert pkg in msg
    assert "sleap-io[cloud]" in msg
    assert "s3://" in msg


def test_require_package_present_no_raise():
    """An installed package imports without raising."""
    # 'json' is always present in the stdlib.
    _require_package("json", scheme="s3")


# ---------------------------------------------------------------------------
# _warn_if_old_aiohttp
# ---------------------------------------------------------------------------


def test_warn_if_old_aiohttp_warns_on_old_version():
    """An aiohttp version below the minimum triggers a RuntimeWarning."""
    with pytest.warns(RuntimeWarning, match="below sleap-io's minimum"):
        _warn_if_old_aiohttp("3.13.0")


def test_warn_if_old_aiohttp_silent_on_new_version():
    """A version at or above the minimum produces no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_old_aiohttp("3.13.5")
        _warn_if_old_aiohttp("4.0.0")


# ---------------------------------------------------------------------------
# clear_remote_cache
# ---------------------------------------------------------------------------


def test_clear_remote_cache_requires_explicit_storage():
    """clear_remote_cache requires an explicit cache_storage path."""
    with pytest.raises(RuntimeError) as ei:
        clear_remote_cache()
    assert "cache_storage" in str(ei.value)


def test_clear_remote_cache_refuses_without_marker(tmp_path):
    """clear_remote_cache refuses a directory lacking the marker file."""
    with pytest.raises(RuntimeError) as ei:
        clear_remote_cache(cache_storage=tmp_path)
    assert "marker" in str(ei.value).lower()


def test_clear_remote_cache_refuses_home_dir():
    """clear_remote_cache refuses to operate on $HOME (forbidden path)."""
    with pytest.raises(RuntimeError) as ei:
        clear_remote_cache(cache_storage=Path.home())
    assert "forbidden" in str(ei.value).lower()


def test_clear_remote_cache_deletes_only_cache_key_files(tmp_path):
    """Only files matching the cache-key pattern are deleted; others remain."""
    (tmp_path / _CACHE_MARKER_NAME).touch()
    # Cache-key-pattern files (sha-style hex hashes, optional .tags sidecar).
    cache_a = tmp_path / ("a" * 32)
    cache_b = tmp_path / ("b" * 64)
    cache_tags = tmp_path / (("c" * 40) + ".tags")
    for p in (cache_a, cache_b, cache_tags):
        p.write_bytes(b"x")
    # Unrelated files that must NOT be deleted.
    unrelated_named = tmp_path / "important.txt"
    unrelated_short = tmp_path / ("d" * 8)  # too short to match pattern
    unrelated_named.write_bytes(b"keep")
    unrelated_short.write_bytes(b"keep")
    subdir = tmp_path / "subdir"
    subdir.mkdir()

    deleted = clear_remote_cache(cache_storage=tmp_path)

    assert deleted == 3
    assert not cache_a.exists()
    assert not cache_b.exists()
    assert not cache_tags.exists()
    assert unrelated_named.exists()
    assert unrelated_short.exists()
    assert subdir.exists()
    # Marker itself is preserved (does not match the cache-key pattern).
    assert (tmp_path / _CACHE_MARKER_NAME).exists()


def test_clear_remote_cache_honors_older_than(tmp_path):
    """older_than only deletes files older than the threshold."""
    (tmp_path / _CACHE_MARKER_NAME).touch()
    old_file = tmp_path / ("a" * 32)
    new_file = tmp_path / ("b" * 32)
    old_file.write_bytes(b"x")
    new_file.write_bytes(b"x")
    # Backdate old_file's mtime by 1 hour.
    old_time = time.time() - 3600
    os.utime(old_file, (old_time, old_time))

    deleted = clear_remote_cache(cache_storage=tmp_path, older_than=1800)

    assert deleted == 1
    assert not old_file.exists()
    assert new_file.exists()


def test_clear_remote_cache_empty_dir_with_marker(tmp_path):
    """A marked dir with no cache files deletes nothing and returns 0."""
    (tmp_path / _CACHE_MARKER_NAME).touch()
    assert clear_remote_cache(cache_storage=tmp_path) == 0


# ---------------------------------------------------------------------------
# _strip_cross_origin_headers (the trace-hook decision, unit-tested directly)
# ---------------------------------------------------------------------------


def test_strip_cross_origin_headers_strips_on_different_origin():
    """Sensitive headers are removed when the origin changes."""
    headers = CIMultiDict(
        {
            "Authorization": "Bearer secret",
            "Cookie": "sid=abc",
            "Proxy-Authorization": "Basic xyz",
            "Accept": "application/json",
        }
    )
    _strip_cross_origin_headers(
        URL("https://a.example/x"), URL("https://b.example/x"), headers
    )
    assert "Authorization" not in headers
    assert "Cookie" not in headers
    assert "Proxy-Authorization" not in headers
    # Non-sensitive headers are preserved.
    assert headers.get("Accept") == "application/json"


def test_strip_cross_origin_headers_keeps_on_same_origin():
    """Sensitive headers survive a same-origin redirect."""
    headers = CIMultiDict({"Authorization": "Bearer secret"})
    _strip_cross_origin_headers(
        URL("https://a.example/start"), URL("https://a.example/final"), headers
    )
    assert headers.get("Authorization") == "Bearer secret"


def test_strip_cross_origin_headers_noop_without_prev_url():
    """With no prior URL (prev_url=None) nothing is stripped."""
    headers = CIMultiDict({"Authorization": "Bearer secret"})
    _strip_cross_origin_headers(None, URL("https://b.example/x"), headers)
    assert headers.get("Authorization") == "Bearer secret"


def test_strip_cross_origin_headers_port_change_is_cross_origin():
    """A different port is a different origin, so headers are stripped."""
    headers = CIMultiDict({"Authorization": "Bearer secret"})
    _strip_cross_origin_headers(
        URL("http://host:8001/x"), URL("http://host:8002/x"), headers
    )
    assert "Authorization" not in headers


def test_strip_cross_origin_headers_noop_without_new_url():
    """With no resolvable target (new_url=None) nothing is stripped."""
    headers = CIMultiDict({"Authorization": "Bearer secret"})
    _strip_cross_origin_headers(URL("https://a.example/x"), None, headers)
    assert headers.get("Authorization") == "Bearer secret"


# ---------------------------------------------------------------------------
# _redirect_target (resolve a redirect's Location header against the source)
# ---------------------------------------------------------------------------


class _FakeRedirectResponse:
    """Minimal stand-in for an aiohttp redirect response with headers."""

    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = CIMultiDict(headers)


def test_redirect_target_absolute_location():
    """An absolute Location header resolves to its own origin (cross-origin)."""
    prev = URL("https://a.example/start")
    resp = _FakeRedirectResponse({"Location": "https://b.example/final"})
    target = _redirect_target(prev, resp)
    assert target == URL("https://b.example/final")
    assert target.origin() != prev.origin()


def test_redirect_target_relative_location_is_same_origin():
    """A relative Location header resolves against the source (same origin)."""
    prev = URL("https://a.example/dir/start")
    resp = _FakeRedirectResponse({"Location": "/dir/final"})
    target = _redirect_target(prev, resp)
    assert target.origin() == prev.origin()


def test_redirect_target_missing_location_returns_none():
    """No Location header yields None (caller leaves headers untouched)."""
    prev = URL("https://a.example/start")
    assert _redirect_target(prev, _FakeRedirectResponse({})) is None


def test_redirect_target_no_response_returns_none():
    """A None response yields None."""
    assert _redirect_target(URL("https://a.example/start"), None) is None


def test_strip_cross_origin_via_redirect_target_strips():
    """End-to-end of our logic: cross-origin Location strips sensitive headers.

    Exercises ``_redirect_target`` + ``_strip_cross_origin_headers`` together
    independent of aiohttp's native redirect handling.
    """
    prev = URL("https://a.example/start")
    resp = _FakeRedirectResponse({"Location": "https://b.example/final"})
    headers = CIMultiDict({"Authorization": "Bearer secret", "Accept": "*/*"})
    _strip_cross_origin_headers(prev, _redirect_target(prev, resp), headers)
    assert "Authorization" not in headers
    assert headers.get("Accept") == "*/*"


def test_strip_cross_origin_via_redirect_target_keeps_same_origin():
    """Same-origin (relative) Location keeps sensitive headers."""
    prev = URL("https://a.example/dir/start")
    resp = _FakeRedirectResponse({"Location": "/dir/final"})
    headers = CIMultiDict({"Authorization": "Bearer secret"})
    _strip_cross_origin_headers(prev, _redirect_target(prev, resp), headers)
    assert headers.get("Authorization") == "Bearer secret"


# ---------------------------------------------------------------------------
# Network: cross-origin redirect credential stripping (S2)
#
# These drive real HTTP requests through open_url / _sniff_format against a
# loopback pytest-httpserver, exercising the _safe_get_client trace hook.
# ---------------------------------------------------------------------------


def test_strips_auth_on_cross_origin_redirect(httpserver_dual):
    """Authorization is dropped when a redirect crosses origins (S2).

    Server A 302-redirects to server B (a different port = different origin).
    The Authorization header must NOT reach B.
    """
    server_a, server_b = httpserver_dual
    auth_seen_at_b: list[str | None] = []

    def _b_handler(request):
        auth_seen_at_b.append(request.headers.get("Authorization"))
        return Response(_HDF5_BODY, status=200)

    server_b.expect_request("/labels.slp").respond_with_handler(_b_handler)
    b_url = server_b.url_for("/labels.slp")
    server_a.expect_request("/labels.slp").respond_with_response(
        Response(status=302, headers={"Location": b_url})
    )
    a_url = server_a.url_for("/labels.slp")

    fmt = _sniff_format(a_url, headers={"Authorization": "Bearer secret"})

    assert fmt == "hdf5"
    assert auth_seen_at_b, "redirect target B was never reached"
    assert all(a is None for a in auth_seen_at_b), (
        "Authorization leaked to the cross-origin redirect target"
    )


def test_strips_cookie_on_cross_origin_redirect(httpserver_dual):
    """Cookie is dropped when a redirect crosses origins (S2)."""
    server_a, server_b = httpserver_dual
    cookie_seen_at_b: list[str | None] = []

    def _b_handler(request):
        cookie_seen_at_b.append(request.headers.get("Cookie"))
        return Response(_HDF5_BODY, status=200)

    server_b.expect_request("/labels.slp").respond_with_handler(_b_handler)
    b_url = server_b.url_for("/labels.slp")
    server_a.expect_request("/labels.slp").respond_with_response(
        Response(status=302, headers={"Location": b_url})
    )
    a_url = server_a.url_for("/labels.slp")

    fmt = _sniff_format(a_url, headers={"Cookie": "session=abc123"})

    assert fmt == "hdf5"
    assert cookie_seen_at_b, "redirect target B was never reached"
    assert all(c is None for c in cookie_seen_at_b), (
        "Cookie leaked to the cross-origin redirect target"
    )


def test_same_origin_redirect_keeps_auth(httpserver):
    """Authorization survives a same-origin redirect (we do not over-strip)."""
    auth_seen_at_final: list[str | None] = []

    def _final_handler(request):
        auth_seen_at_final.append(request.headers.get("Authorization"))
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/final.slp").respond_with_handler(_final_handler)
    httpserver.expect_request("/start.slp").respond_with_response(
        Response(status=302, headers={"Location": httpserver.url_for("/final.slp")})
    )
    url = httpserver.url_for("/start.slp")

    fmt = _sniff_format(url, headers={"Authorization": "Bearer secret"})

    assert fmt == "hdf5"
    assert auth_seen_at_final, "redirect target was never reached"
    assert all(a == "Bearer secret" for a in auth_seen_at_final), (
        "Authorization was wrongly stripped on a same-origin redirect"
    )


# ---------------------------------------------------------------------------
# Network: credential redaction in errors (S4)
# ---------------------------------------------------------------------------


def test_credentials_redacted_in_errors(httpserver):
    """A 404 against a userinfo URL surfaces no credentials in RemoteIOError (S4)."""
    httpserver.expect_request("/missing.slp").respond_with_data("nope", status=404)
    # Inject userinfo + a token query param into the URL host part.
    plain = httpserver.url_for("/missing.slp")
    scheme, rest = plain.split("://", 1)
    creds_url = f"{scheme}://user:s3cr3t@{rest}?token=TOPSECRET"

    with pytest.raises(RemoteIOError) as exc_info:
        open_url(creds_url, retries=0)

    message = str(exc_info.value)
    assert "s3cr3t" not in message
    assert "TOPSECRET" not in message
    assert "user:" not in message
    # The redacted URL attribute is also scrubbed.
    assert exc_info.value.url is not None
    assert "s3cr3t" not in exc_info.value.url
    assert "TOPSECRET" not in exc_info.value.url

    # The FULL formatted traceback (which walks __cause__/__context__) must not
    # leak credentials either: the credential-bearing aiohttp/fsspec exception is
    # broken out of the displayed chain (raised `from None`).
    e = exc_info.value
    formatted = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    assert "s3cr3t" not in formatted
    assert "TOPSECRET" not in formatted
    # The explicit cause is dropped and the implicit context is suppressed so
    # the formatter never reaches the raw exception.
    assert e.__cause__ is None
    assert e.__suppress_context__ is True


# ---------------------------------------------------------------------------
# Network: HTTP-status mapping through open_url
# ---------------------------------------------------------------------------


def test_remote_io_error_maps_404(httpserver):
    """A 404 maps to RemoteIOError(status=404) through open_url."""
    httpserver.expect_request("/missing.slp").respond_with_data("nope", status=404)
    url = httpserver.url_for("/missing.slp")

    with pytest.raises(RemoteIOError) as exc_info:
        open_url(url, retries=0)

    assert exc_info.value.status == 404
    assert "file not found" in str(exc_info.value)


def test_remote_io_error_maps_416(httpserver):
    """A 416 maps to RemoteIOError(status=416) through open_url."""
    httpserver.expect_request("/short.slp").respond_with_data("x", status=416)
    url = httpserver.url_for("/short.slp")

    with pytest.raises(RemoteIOError) as exc_info:
        open_url(url, retries=0)

    assert exc_info.value.status == 416
    assert "range past end of file" in str(exc_info.value)


def test_remote_io_error_maps_500_after_retries(httpserver):
    """A persistent 500 is retried, then mapped to RemoteIOError(status=500).

    With ``retries=2`` there should be exactly 3 GET attempts (one initial plus
    two retries) before the error is surfaced.
    """
    get_count = {"n": 0}

    def _handler(request):
        if request.method == "GET":
            get_count["n"] += 1
        return Response("boom", status=500)

    httpserver.expect_request("/err.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/err.slp")

    with pytest.raises(RemoteIOError) as exc_info:
        open_url(url, retries=2)

    assert exc_info.value.status == 500
    # 1 initial attempt + 2 retries = 3 GETs.
    assert get_count["n"] == 3, f"expected 3 GET attempts, saw {get_count['n']}"


def test_retries_honor_retry_after(httpserver):
    """A 429 with Retry-After is retried and the next attempt succeeds.

    A ``Retry-After: 0`` keeps the test sub-second while still routing through
    the Retry-After parsing/honoring path.
    """
    get_count = {"n": 0}

    def _handler(request):
        if request.method != "GET":
            return Response(status=200)
        get_count["n"] += 1
        if get_count["n"] == 1:
            return Response("slow down", status=429, headers={"Retry-After": "0"})
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/rate.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/rate.slp")

    file_like = open_url(url, retries=3)
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()
    # First GET 429'd, second GET succeeded.
    assert get_count["n"] == 2


# ---------------------------------------------------------------------------
# Network: HEAD 405 fallback + sniff over HTTP
# ---------------------------------------------------------------------------


def test_head_405_fallback(httpserver):
    """A server that rejects HEAD with 405 still resolves via a ranged GET.

    ``_head_or_range_probe`` must return True even though HEAD is unsupported.
    """
    methods_seen: list[str] = []

    def _handler(request):
        methods_seen.append(request.method)
        if request.method == "HEAD":
            return Response(status=405)
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/probe.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/probe.slp")

    assert _head_or_range_probe(url) is True
    # The probe issued a GET (fsspec uses GET for existence), proving it did not
    # give up on the HEAD 405.
    assert "GET" in methods_seen


def test_head_or_range_probe_false_on_404(httpserver):
    """A 404 makes the existence probe return False (not raise)."""
    httpserver.expect_request("/missing.slp").respond_with_data("no", status=404)
    url = httpserver.url_for("/missing.slp")

    assert _head_or_range_probe(url) is False


@pytest.mark.parametrize(
    "body,expected",
    [
        (b"\x89HDF\r\n\x1a\n" + b"\x00" * 16, "hdf5"),
        (b'{"version": 1, "skeleton": []}', "json"),
        (b"[1, 2, 3, 4, 5, 6, 7, 8, 9]", "json"),
        (b"a,b,c,d\n1,2,3,4\n", "csv"),
        (b"PK\x03\x04rest-of-zip-archive", "zip"),
        (b"\x00\x01\x02\x03\xff\xfe\xfd\xfc", "unknown"),
    ],
)
def test_sniff_over_http(httpserver, body, expected):
    """`_sniff_format` fetches the first bytes over HTTP and classifies them."""
    httpserver.expect_request("/data").respond_with_data(
        body, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data")

    assert _sniff_format(url) == expected


def test_sniff_over_http_404_raises(httpserver):
    """`_sniff_format` maps an HTTP error to RemoteIOError with the status."""
    httpserver.expect_request("/missing").respond_with_data("no", status=404)
    url = httpserver.url_for("/missing")

    with pytest.raises(RemoteIOError) as exc_info:
        _sniff_format(url)

    assert exc_info.value.status == 404


def test_sniff_over_http_via_open_remote_h5(httpserver):
    """`open_remote_h5` opens a served HDF5 body via blockcache."""
    httpserver.expect_request("/data.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_remote_h5(url)
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()


# ---------------------------------------------------------------------------
# Cloud-scheme filesystem construction + invalid stream mode
# ---------------------------------------------------------------------------


def test_build_fsspec_filesystem_cloud_scheme():
    """A cloud scheme routes through `_ensure_cloud_extra` + `fsspec.filesystem`.

    CI installs the cloud extras, so `s3` resolves to an `s3fs` filesystem
    rather than raising.
    """
    import s3fs

    fs = _build_fsspec_filesystem("s3")
    assert isinstance(fs, s3fs.S3FileSystem)


@pytest.fixture
def gcs_url(httpserver, monkeypatch):
    """The `gs://` URL of an object that `httpserver` serves as Cloud Storage does.

    gcsfs sends its requests to `STORAGE_EMULATOR_HOST` when that is set, and
    `NO_GCE_CHECK` stops google-auth from looking for a metadata server, so a
    test using this reaches nothing but the loopback server.
    """
    serve_body = _make_range_handler(_HDF5_BODY)
    metadata = {
        "kind": "storage#object",
        "bucket": "bucket",
        "name": "data.slp",
        "size": str(len(_HDF5_BODY)),
        "generation": "1",
    }

    def _serve(request):
        if request.path.startswith("/download/"):
            return serve_body(request)
        if request.path.endswith("/data.slp"):
            return Response(json.dumps(metadata), content_type="application/json")
        # A listing of what is under the object's name, as if it were a folder.
        listing = {"kind": "storage#objects"}
        return Response(json.dumps(listing), content_type="application/json")

    httpserver.expect_request(
        "/storage/v1/b/bucket/o", method="GET"
    ).respond_with_handler(_serve)
    for prefix in ("/storage/v1", "/download/storage/v1"):
        httpserver.expect_request(
            f"{prefix}/b/bucket/o/data.slp", method="GET"
        ).respond_with_handler(_serve)
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", httpserver.url_for("").rstrip("/"))
    monkeypatch.setenv("NO_GCE_CHECK", "true")
    return "gs://bucket/data.slp"


@pytest.mark.parametrize("scheme", ["gs", "gcs"])
def test_build_fsspec_filesystem_gcs_is_http_only(gcs_url, scheme):
    """`gs`/`gcs` get gcsfs's HTTP-only filesystem, not its gRPC subclass.

    Regression: the class fsspec's registry gives for `gs` opens a `grpc.aio`
    channel on the first request to a bucket, and a child forked from a process
    that holds one hangs when it frees or uses the filesystem.
    """
    import gcsfs.core

    fs = _build_fsspec_filesystem(scheme)
    assert type(fs) is gcsfs.core.GCSFileSystem
    with fs.open(f"{scheme}://bucket/data.slp", mode="rb") as f:
        assert f.read() == _HDF5_BODY


@pytest.mark.parametrize("stream_mode", ["auto", "cache", "filecache", "download"])
def test_open_url_gcs_builds_no_grpc_filesystem(gcs_url, tmp_path, stream_mode):
    """No stream mode has fsspec's registry build the `gs` filesystem.

    The `cache` and `filecache` modes open other schemes as a chained URL, which
    would build the inner filesystem from the registry.
    """
    import gcsfs.core

    registered = fsspec.get_filesystem_class("gs")
    registered.clear_instance_cache()

    file_like = open_url(gcs_url, stream_mode=stream_mode, cache_storage=tmp_path)
    try:
        assert file_like.read() == _HDF5_BODY
    finally:
        file_like.close()
    # The registry's class is the HTTP-only one where gcsfs has no gRPC subclass.
    built = {type(fs) for fs in registered._cache.values()}
    assert built <= {gcsfs.core.GCSFileSystem}


@pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_open_url_gcs_in_forked_child(gcs_url):
    """A child forked after a `gs://` read frees what it inherited and reads too."""
    with open_url(gcs_url) as f:
        assert f.read() == _HDF5_BODY

    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            # fsspec dropped the parent's filesystems from its cache: free them.
            gc.collect()
            with open_url(gcs_url) as f:
                if f.read() == _HDF5_BODY:
                    code = 0
        finally:
            os._exit(code)

    deadline = time.monotonic() + 30
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung on a gs:// filesystem")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0


def test_open_url_invalid_stream_mode_raises_value_error(httpserver):
    """`open_url` raises ValueError (not RemoteIOError) for a bad stream_mode."""
    httpserver.expect_request("/data.slp").respond_with_data(_HDF5_BODY)
    url = httpserver.url_for("/data.slp")

    with pytest.raises(ValueError, match="Invalid stream_mode"):
        open_url(url, stream_mode="not-a-real-mode")


# ---------------------------------------------------------------------------
# Network: open_url stream modes + filesystem builder over HTTP
# ---------------------------------------------------------------------------


def test_build_fsspec_filesystem_http_sets_identity_encoding(httpserver):
    """`_build_fsspec_filesystem` sets Accept-Encoding: identity on requests (S5)."""
    encodings_seen: list[str | None] = []

    def _handler(request):
        encodings_seen.append(request.headers.get("Accept-Encoding"))
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/data").respond_with_handler(_handler)
    url = httpserver.url_for("/data")

    fs = _build_fsspec_filesystem("https", headers={"X-Custom": "1"})
    with fs.open(url, mode="rb") as f:
        assert f.read(8) == b"\x89HDF\r\n\x1a\n"

    assert encodings_seen
    assert all(enc == "identity" for enc in encodings_seen)


def test_identity_headers_user_cannot_override_accept_encoding():
    """User-supplied Accept-Encoding (any casing) cannot weaken identity (S5)."""
    # Exact-case override.
    assert _identity_headers({"Accept-Encoding": "gzip"}) == {
        "Accept-Encoding": "identity"
    }
    # Different casing (aiohttp coalesces header keys case-insensitively).
    merged = _identity_headers({"accept-encoding": "gzip, br", "X-Custom": "1"})
    assert merged["Accept-Encoding"] == "identity"
    assert "accept-encoding" not in merged
    assert merged["X-Custom"] == "1"
    # None headers still yields the identity guarantee.
    assert _identity_headers(None) == {"Accept-Encoding": "identity"}


def test_http_inner_options_forces_identity_encoding():
    """`_http_inner_options` forces identity even if the user passes gzip (S5)."""
    opts = _http_inner_options({"Accept-Encoding": "gzip"})
    assert opts["client_kwargs"]["headers"]["Accept-Encoding"] == "identity"


def test_open_url_download_mode_returns_bytesio(httpserver):
    """`stream_mode='download'` returns an in-memory BytesIO with the full body."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(url, stream_mode="download")
    data = file_like.read()
    assert data == _HDF5_BODY


def test_open_url_cache_mode_writes_marker(httpserver, tmp_path):
    """`stream_mode='cache'` (simplecache) writes the sleap-io cache marker."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(url, stream_mode="cache", cache_storage=tmp_path)
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()
    assert (tmp_path / _CACHE_MARKER_NAME).exists()


def test_open_url_filecache_mode_writes_marker(httpserver, tmp_path):
    """`stream_mode='filecache'` writes the marker and serves the content."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(
        url, stream_mode="filecache", cache_storage=tmp_path, cache_expiry=10
    )
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()
    assert (tmp_path / _CACHE_MARKER_NAME).exists()


def test_open_url_cache_mode_default_storage(httpserver):
    """`stream_mode='cache'` without an explicit cache_storage uses fsspec's default."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(url, stream_mode="cache")
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()


def test_open_url_filecache_mode_default_expiry(httpserver):
    """`stream_mode='filecache'` without cache_storage/cache_expiry serves content."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(url, stream_mode="filecache")
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()


def test_open_url_blockcache_reads_body(httpserver):
    """`stream_mode='auto'` -> blockcache reads the served body via Range GETs.

    Uses a Range-capable handler because fsspec's blockcache relies on ranged
    reads.
    """
    httpserver.expect_request("/data.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(url)  # auto -> blockcache
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()


def test_open_url_blockcache_explicit_max_blocks(httpserver):
    """Explicit `block_size`/`max_blocks` are accepted by the blockcache open."""
    httpserver.expect_request("/data.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/data.slp")

    file_like = open_url(
        url, stream_mode="blockcache", block_size=1 << 16, max_blocks=4
    )
    try:
        assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
    finally:
        file_like.close()


# ---------------------------------------------------------------------------
# fsspec instance-cache growth guard (skip_instance_cache on header-bearing
# filesystems so rotating per-request tokens do not accumulate fs instances).
# ---------------------------------------------------------------------------


def test_build_fsspec_filesystem_http_skips_instance_cache(httpserver):
    """Distinct per-request headers do not grow `HTTPFileSystem._cache`."""
    httpserver.expect_request("/data").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/data")

    before = len(HTTPFileSystem._cache)
    for i in range(5):
        fs = _build_fsspec_filesystem(
            "https", headers={"Authorization": f"Bearer t{i}"}
        )
        # The filesystem still works: a ranged read returns the served body.
        with fs.open(url, mode="rb") as f:
            assert f.read(8) == b"\x89HDF\r\n\x1a\n"
    assert len(HTTPFileSystem._cache) == before


def test_http_inner_options_marks_skip_instance_cache():
    """`_http_inner_options` opts the inner http fs out of the instance cache."""
    opts = _http_inner_options({"Authorization": "x"})
    assert opts["skip_instance_cache"] is True
    # The identity-encoding guarantee and client wiring are still present.
    assert opts["client_kwargs"]["headers"]["Accept-Encoding"] == "identity"
    assert "get_client" in opts


def test_open_url_cache_mode_does_not_grow_instance_cache(httpserver, tmp_path):
    """`cache` mode keeps both the SimpleCache and inner HTTP caches flat."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    simple_before = len(SimpleCacheFileSystem._cache)
    http_before = len(HTTPFileSystem._cache)
    for i in range(3):
        file_like = open_url(
            url,
            stream_mode="cache",
            cache_storage=tmp_path,
            headers={"Authorization": f"Bearer c{i}"},
        )
        try:
            assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
        finally:
            file_like.close()
    # Both halves of the chained simplecache::http open must stay bounded; an
    # outer-only skip would leak the inner HTTP filesystem cache.
    assert len(SimpleCacheFileSystem._cache) == simple_before
    assert len(HTTPFileSystem._cache) == http_before


def test_open_url_filecache_mode_does_not_grow_instance_cache(httpserver, tmp_path):
    """`filecache` mode keeps the WholeFileCache and inner HTTP caches flat."""
    httpserver.expect_request("/data.slp").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/data.slp")

    whole_before = len(WholeFileCacheFileSystem._cache)
    http_before = len(HTTPFileSystem._cache)
    for i in range(3):
        file_like = open_url(
            url,
            stream_mode="filecache",
            cache_storage=tmp_path,
            headers={"Authorization": f"Bearer f{i}"},
        )
        try:
            assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
        finally:
            file_like.close()
    assert len(WholeFileCacheFileSystem._cache) == whole_before
    assert len(HTTPFileSystem._cache) == http_before


def test_open_url_blockcache_does_not_grow_instance_cache(httpserver):
    """`blockcache` (auto) mode does not grow the HTTP instance cache."""
    httpserver.expect_request("/data.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/data.slp")

    before = len(HTTPFileSystem._cache)
    for i in range(3):
        file_like = open_url(url, headers={"Authorization": f"Bearer b{i}"})
        try:
            assert file_like.read(8) == b"\x89HDF\r\n\x1a\n"
        finally:
            file_like.close()
    assert len(HTTPFileSystem._cache) == before


# ---------------------------------------------------------------------------
# Google Drive: URL detection + file-id parsing (pure, no server)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://drive.google.com/file/d/ABC123/view", True),
        ("https://drive.google.com/uc?id=ABC123&export=download", True),
        ("https://docs.google.com/uc?id=ABC123", True),
        ("https://DRIVE.GOOGLE.COM/file/d/ABC/view", True),
        ("https://example.com/file/d/ABC/view", False),
        ("https://storage.googleapis.com/bucket/x.slp", False),
        ("s3://bucket/key.slp", False),
        ("not a url at all", False),
    ],
)
def test_is_gdrive_url(url, expected):
    """`_is_gdrive_url` recognizes drive/docs hostnames only."""
    assert _is_gdrive_url(url) is expected


@pytest.mark.parametrize(
    "url,expected_id",
    [
        # /file/d/<ID>/view (+ ?usp=sharing in the query).
        ("https://drive.google.com/file/d/FILEID/view", "FILEID"),
        ("https://drive.google.com/file/d/FILEID/view?usp=sharing", "FILEID"),
        ("https://drive.google.com/file/d/FILEID/edit", "FILEID"),
        # /file/d/<ID>/preview (in-browser preview address-bar shape).
        ("https://drive.google.com/file/d/FILEID/preview", "FILEID"),
        # Bare /file/d/<ID> with no trailing action segment (+ trailing slash).
        ("https://drive.google.com/file/d/FILEID", "FILEID"),
        ("https://drive.google.com/file/d/FILEID/", "FILEID"),
        # /file/u/<n>/d/<ID>/view per-account variant (+ /preview, bare).
        ("https://drive.google.com/file/u/0/d/FILEID/view", "FILEID"),
        ("https://drive.google.com/file/u/0/d/FILEID/preview", "FILEID"),
        ("https://drive.google.com/file/u/0/d/FILEID", "FILEID"),
        # id= query param, both orderings + /open?id=.
        ("https://drive.google.com/uc?id=FILEID&export=download", "FILEID"),
        ("https://drive.google.com/uc?export=download&id=FILEID", "FILEID"),
        ("https://drive.google.com/open?id=FILEID", "FILEID"),
    ],
)
def test_parse_gdrive_extracts_file_id(url, expected_id):
    """`_parse_gdrive` extracts the file ID from every supported URL shape."""
    file_id, is_folder = _parse_gdrive(url)
    assert file_id == expected_id
    assert is_folder is False


@pytest.mark.parametrize(
    "url",
    [
        "https://drive.google.com/drive/folders/FOLDERID",
        "https://drive.google.com/folders/FOLDERID",
        "https://drive.google.com/drive/folders/FOLDERID?usp=sharing",
    ],
)
def test_parse_gdrive_folder_raises(url):
    """Folder share links raise a clear ValueError."""
    with pytest.raises(ValueError, match="folder URLs are not supported"):
        _parse_gdrive(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://drive.google.com/",
        "https://drive.google.com/something/else",
        # A trailing path segment past the ID is not a recognized action.
        "https://drive.google.com/file/d/ABC/view/extra",
    ],
)
def test_parse_gdrive_unparsable_raises(url):
    """A URL with no recoverable file ID raises a clear ValueError."""
    with pytest.raises(ValueError, match="Could not parse a Google Drive file ID"):
        _parse_gdrive(url)


def test_parse_gdrive_redacts_credentials_in_error():
    """A token in an unparsable URL is redacted in the raised error."""
    with pytest.raises(ValueError) as ei:
        _parse_gdrive("https://drive.google.com/nope?token=SECRET")
    assert "SECRET" not in str(ei.value)


# ---------------------------------------------------------------------------
# Google Drive: confirmation-page scraping (pure, no server)
# ---------------------------------------------------------------------------


def test_url_from_confirmation_download_form_merges_params():
    """The #download-form action is merged with all hidden inputs."""
    html = (
        '<html><body><form id="download-form" '
        'action="https://drive.usercontent.google.com/download" method="get">'
        '<input type="hidden" name="id" value="FILEID">'
        '<input type="hidden" name="export" value="download">'
        '<input type="hidden" name="confirm" value="t">'
        '<input type="hidden" name="uuid" value="u-1-2-3">'
        "</form></body></html>"
    )
    url = _url_from_confirmation(html)
    parsed = urllib.parse.urlparse(url)
    assert parsed.netloc == "drive.usercontent.google.com"
    assert parsed.path == "/download"
    params = dict(urllib.parse.parse_qsl(parsed.query))
    assert params == {
        "id": "FILEID",
        "export": "download",
        "confirm": "t",
        "uuid": "u-1-2-3",
    }


def test_url_from_confirmation_download_form_skips_nameless_input():
    """Hidden inputs without a `name` attribute are ignored, not crashed on."""
    html = (
        '<form id="download-form" '
        'action="https://drive.usercontent.google.com/download" method="get">'
        '<input type="hidden" value="orphan">'  # no name= attribute
        '<input type="hidden" name="id" value="FILEID">'
        "</form>"
    )
    url = _url_from_confirmation(html)
    params = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    assert params == {"id": "FILEID"}


def test_url_from_confirmation_href_variant():
    """The small-file href variant is absolutized and unescaped."""
    html = '<a href="/uc?export=download&amp;id=ABC&amp;confirm=t">Download</a>'
    url = _url_from_confirmation(html)
    assert url == "https://docs.google.com/uc?export=download&id=ABC&confirm=t"


def test_url_from_confirmation_json_variant():
    r"""The "downloadUrl":"…" JSON variant unescapes =/&."""
    html = r'window.x = {"downloadUrl":"https://h/p?a=1&b=2=x"};'
    url = _url_from_confirmation(html)
    assert url == "https://h/p?a=1&b=2=x"


def test_url_from_confirmation_quota_error_raises():
    """A uc-error-subcaption quota page raises a clear RemoteIOError."""
    html = (
        '<p class="uc-error-subcaption">Too many users have viewed or '
        "downloaded this file recently.</p>"
    )
    with pytest.raises(RemoteIOError, match="Google Drive refused the download"):
        _url_from_confirmation(html)


def test_url_from_confirmation_no_link_raises():
    """A page with no recognizable download link raises ValueError."""
    with pytest.raises(ValueError, match="Could not find a Google Drive"):
        _url_from_confirmation("<html><body>nothing here</body></html>")


def test_url_from_confirmation_href_precedence_over_form():
    """When both an href and a form are present, the href wins (gdown order)."""
    html = (
        '<a href="/uc?export=download&amp;id=HREFID">link</a>'
        '<form id="download-form" action="https://drive.usercontent.google.com/'
        'download"><input name="id" value="FORMID"></form>'
    )
    url = _url_from_confirmation(html)
    assert "HREFID" in url
    assert "FORMID" not in url


# ---------------------------------------------------------------------------
# Google Drive: end-to-end two-hop resolution against pytest-httpserver
#
# The resolver hardcodes the start host (drive.google.com); these tests repoint
# it at the loopback test server by overriding the `_UC_URL_TEMPLATE` constant
# (the documented test seam) so NO request ever reaches real Google Drive.
# ---------------------------------------------------------------------------


def _serve_gdrive_two_hop(
    httpserver,
    *,
    file_bytes: bytes,
    set_cookie: str | None = None,
    cookie_seen: list[str | None] | None = None,
):
    """Wire a two-hop Drive flow (`/uc` interstitial -> `/download`) on a server.

    Args:
        httpserver: The `pytest-httpserver` instance to configure.
        file_bytes: The bytes served at the `/download` (usercontent) hop.
        set_cookie: If given, a `Set-Cookie` value emitted by the `/uc` hop.
        cookie_seen: If given, the `Cookie` header value received at `/download`
            is appended to this list (to assert cookie carry across the hop).

    Returns:
        The `/uc?id=...` start URL (a Drive-looking template is installed on
        `_gdrive._UC_URL_TEMPLATE` separately by the caller via the fixture).
    """
    download_url = httpserver.url_for("/download")
    form = (
        f'<html><body><form id="download-form" action="{download_url}" '
        'method="get">'
        '<input type="hidden" name="id" value="FILEID">'
        '<input type="hidden" name="export" value="download">'
        '<input type="hidden" name="confirm" value="t">'
        '<input type="hidden" name="uuid" value="u-1-2-3">'
        "</form></body></html>"
    )

    def _uc_handler(request):
        resp = Response(form, status=200, content_type="text/html")
        if set_cookie is not None:
            resp.headers["Set-Cookie"] = set_cookie
        return resp

    def _download_handler(request):
        if cookie_seen is not None:
            cookie_seen.append(request.headers.get("Cookie"))
        resp = Response(file_bytes, status=200)
        resp.headers["Content-Disposition"] = 'attachment; filename="data.bin"'
        return resp

    httpserver.expect_request("/uc").respond_with_handler(_uc_handler)
    httpserver.expect_request("/download").respond_with_handler(_download_handler)


@pytest.fixture
def gdrive_uc_template(monkeypatch, httpserver):
    """Repoint the Drive resolver's start URL at the loopback test server.

    Overrides the `_gdrive._UC_URL_TEMPLATE` module constant so
    `_open_gdrive(...)` begins its GET loop at the local `pytest-httpserver`'s
    `/uc` endpoint instead of `https://drive.google.com/uc`. This is the
    documented test seam from the resolver spec; no real Drive request is made.

    Yields:
        The httpserver (already installed as the resolver start host).
    """
    import sleap_io.io._gdrive as gdrive_mod

    template = httpserver.url_for("/uc") + "?id={file_id}"
    monkeypatch.setattr(gdrive_mod, "_UC_URL_TEMPLATE", template)
    return httpserver


def test_open_gdrive_two_hop_download_form(gdrive_uc_template):
    """`_open_gdrive` follows the interstitial #download-form to the bytes."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    bio = _open_gdrive("https://drive.google.com/file/d/FILEID/view")
    assert bio.read() == _HDF5_BODY


def test_open_url_routes_gdrive_to_resolver(gdrive_uc_template):
    """`open_url` detects a Drive link and routes it through the resolver.

    Exercises the Google Drive branch of `open_url` itself (not just the
    `_open_gdrive` helper): a `drive.google.com` URL is recognized by
    `_is_gdrive_url`, the streaming kwargs are bypassed, and the resolved bytes
    come back as a BytesIO.
    """
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    file_like = open_url(
        "https://drive.google.com/file/d/FILEID/view", stream_mode="blockcache"
    )
    assert file_like.read() == _HDF5_BODY


def test_open_gdrive_carries_cookie_across_hop(gdrive_uc_template):
    """The interstitial Set-Cookie is echoed back on the second (download) hop."""
    cookie_seen: list[str | None] = []
    _serve_gdrive_two_hop(
        gdrive_uc_template,
        file_bytes=_HDF5_BODY,
        set_cookie="download_warning=xyz; Path=/",
        cookie_seen=cookie_seen,
    )

    bio = _open_gdrive("https://drive.google.com/file/d/FILEID/view")
    assert bio.read() == _HDF5_BODY
    assert cookie_seen, "download hop was never reached"
    assert cookie_seen[0] is not None
    assert "download_warning=xyz" in cookie_seen[0]


def test_open_gdrive_direct_content_disposition_first_hop(gdrive_uc_template):
    """A first hop that already carries Content-Disposition returns immediately."""

    def _handler(request):
        resp = Response(_HDF5_BODY, status=200)
        resp.headers["Content-Disposition"] = 'attachment; filename="small.bin"'
        return resp

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_handler)

    bio = _open_gdrive("https://drive.google.com/uc?id=FILEID")
    assert bio.read() == _HDF5_BODY


def test_open_gdrive_non_html_first_hop(gdrive_uc_template):
    """A non-HTML first response is treated as the direct file."""
    gdrive_uc_template.expect_request("/uc").respond_with_data(
        _HDF5_BODY, content_type="application/octet-stream"
    )

    bio = _open_gdrive("https://drive.google.com/uc?id=FILEID")
    assert bio.read() == _HDF5_BODY


def test_open_gdrive_rejects_oversize_content_length(gdrive_uc_template):
    """An advertised Content-Length over the cap is rejected before reading."""
    # The two-hop helper's bytes download hop sets a concrete Content-Length.
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=b"x" * 1000)

    with pytest.raises(RemoteIOError, match="exceeds the maximum"):
        _open_gdrive("https://drive.google.com/file/d/FILEID/view", max_bytes=16)


def test_open_gdrive_rejects_oversize_streamed_body(gdrive_uc_template):
    """A body over the cap with NO Content-Length is caught by the running cap."""

    def _handler(request):
        # An iterator body makes werkzeug use chunked transfer with no
        # Content-Length, so only the running total can catch the overflow.
        def gen():
            yield b"x" * 5000
            yield b"y" * 5000

        resp = Response(gen(), status=200)
        resp.headers["Content-Disposition"] = 'attachment; filename="big.bin"'
        return resp

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_handler)

    with pytest.raises(RemoteIOError, match="exceeds the maximum"):
        _open_gdrive("https://drive.google.com/uc?id=FILEID", max_bytes=8)


def test_open_gdrive_accepts_body_within_cap(gdrive_uc_template):
    """A body at or under the cap downloads byte-exact (chunked reassembly)."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    bio = _open_gdrive("https://drive.google.com/file/d/FILEID/view", max_bytes=10_000)
    assert bio.read() == _HDF5_BODY


def test_open_gdrive_default_cap_allows_small_file(gdrive_uc_template):
    """With no explicit max_bytes the default cap is a no-op for normal files."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    bio = _open_gdrive("https://drive.google.com/file/d/FILEID/view")
    assert bio.read() == _HDF5_BODY


def test_open_gdrive_cap_boundary_exact_passes(gdrive_uc_template):
    """A body exactly equal to max_bytes is accepted (cap uses strict `>`)."""
    body = b"z" * 256
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=body)

    bio = _open_gdrive("https://drive.google.com/file/d/FILEID/view", max_bytes=256)
    assert bio.read() == body


def test_open_gdrive_cap_boundary_off_by_one_fails(gdrive_uc_template):
    """A body one byte over max_bytes is rejected (guards `>` vs `>=`)."""
    body = b"z" * 257
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=body)

    with pytest.raises(RemoteIOError, match="exceeds the maximum"):
        _open_gdrive("https://drive.google.com/file/d/FILEID/view", max_bytes=256)


def test_open_gdrive_quota_page_raises(gdrive_uc_template):
    """A quota interstitial surfaces as a RemoteIOError, not file bytes."""
    quota_html = (
        '<html><body><p class="uc-error-subcaption">Too many users have '
        "viewed or downloaded this file recently.</p></body></html>"
    )
    gdrive_uc_template.expect_request("/uc").respond_with_data(
        quota_html, content_type="text/html"
    )

    with pytest.raises(RemoteIOError, match="Google Drive refused the download"):
        _open_gdrive("https://drive.google.com/file/d/FILEID/view")


def test_open_gdrive_folder_url_raises():
    """`_open_gdrive` on a folder URL raises ValueError before any request."""
    with pytest.raises(ValueError, match="folder URLs are not supported"):
        _open_gdrive("https://drive.google.com/drive/folders/FID")


def test_open_gdrive_http_error_maps_to_remote_io_error(gdrive_uc_template):
    """A non-2xx first hop is normalized to a RemoteIOError with the status."""
    gdrive_uc_template.expect_request("/uc").respond_with_data("nope", status=404)

    with pytest.raises(RemoteIOError) as ei:
        _open_gdrive("https://drive.google.com/file/d/FILEID/view")
    assert ei.value.status == 404


def test_open_gdrive_non_convergent_raises(gdrive_uc_template):
    """If every hop returns interstitial HTML, resolution fails after the bound.

    The `/uc` interstitial's #download-form points back at `/uc` itself (a
    self-referential interstitial), so the loop runs out its hop budget and
    raises rather than spinning forever.
    """
    uc_url = gdrive_uc_template.url_for("/uc")
    loop_html = (
        f'<form id="download-form" action="{uc_url}" method="get">'
        '<input type="hidden" name="id" value="FILEID"></form>'
    )

    def _handler(request):
        return Response(loop_html, status=200, content_type="text/html")

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_handler)

    with pytest.raises(RemoteIOError, match="did not converge"):
        _open_gdrive("https://drive.google.com/file/d/FILEID/view")


def test_gdrive_rejects_foreign_host_next_hop(gdrive_uc_template):
    """A scraped `#download-form` action on a foreign host is refused (SSRF).

    The `/uc` interstitial (served on the allowed loopback template host) points
    its download form at a *different* host. The resolver must reject the hop
    with a `RemoteIOError` before issuing any GET, and the foreign host must
    never receive the user's `Authorization` header.
    """
    # A second server bound to `127.0.0.1` -- a different *hostname* than the
    # `localhost` template host, so it is NOT in the download-host allowlist.
    foreign = HTTPServer(host="127.0.0.1", port=0)
    foreign.start()
    auth_seen_at_foreign: list[str | None] = []

    def _foreign_handler(request):
        auth_seen_at_foreign.append(request.headers.get("Authorization"))
        return Response(_HDF5_BODY, status=200)

    try:
        foreign.expect_request("/steal").respond_with_handler(_foreign_handler)
        foreign_url = foreign.url_for("/steal")
        form = (
            f'<html><body><form id="download-form" action="{foreign_url}" '
            'method="get"><input type="hidden" name="id" value="FILEID"></form>'
            "</body></html>"
        )
        gdrive_uc_template.expect_request("/uc").respond_with_data(
            form, content_type="text/html"
        )

        with pytest.raises(RemoteIOError, match="unexpected host"):
            _open_gdrive(
                "https://drive.google.com/file/d/FILEID/view",
                headers={"Authorization": "Bearer SECRET"},
            )

        assert auth_seen_at_foreign == [], (
            "the foreign host was contacted; the SSRF guard did not fire"
        )
    finally:
        foreign.clear()
        if foreign.is_running():
            foreign.stop()


def test_gdrive_strips_sensitive_user_headers(gdrive_uc_template):
    """Authorization/Cookie are stripped; a non-sensitive header is forwarded.

    Drives a successful two-hop resolve with sensitive user headers and asserts
    neither the `/uc` interstitial nor the `/download` hop on the loopback Drive
    server received `Authorization`/`Cookie`, while a custom `X-Test` header is
    forwarded to both hops.
    """
    seen_auth: list[str | None] = []
    seen_cookie: list[str | None] = []
    seen_xtest: list[str | None] = []

    def _record(request):
        seen_auth.append(request.headers.get("Authorization"))
        seen_cookie.append(request.headers.get("Cookie"))
        seen_xtest.append(request.headers.get("X-Test"))

    download_url = gdrive_uc_template.url_for("/download")
    form = (
        f'<html><body><form id="download-form" action="{download_url}" '
        'method="get"><input type="hidden" name="id" value="FILEID">'
        '<input type="hidden" name="confirm" value="t"></form></body></html>'
    )

    def _uc_handler(request):
        _record(request)
        return Response(form, status=200, content_type="text/html")

    def _download_handler(request):
        _record(request)
        resp = Response(_HDF5_BODY, status=200)
        resp.headers["Content-Disposition"] = 'attachment; filename="data.bin"'
        return resp

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_uc_handler)
    gdrive_uc_template.expect_request("/download").respond_with_handler(
        _download_handler
    )

    bio = _open_gdrive(
        "https://drive.google.com/file/d/FILEID/view",
        headers={
            "Authorization": "Bearer SECRET",
            "Cookie": "x=1",
            "X-Test": "keep-me",
        },
    )

    assert bio.read() == _HDF5_BODY
    assert seen_auth and all(a is None for a in seen_auth), (
        "Authorization was forwarded to the Drive server (not stripped)"
    )
    assert seen_cookie and all(c is None for c in seen_cookie), (
        "Cookie was forwarded to the Drive server (not stripped)"
    )
    assert seen_xtest == ["keep-me", "keep-me"], (
        "a non-sensitive custom header should be forwarded to both hops"
    )


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("SLEAP_IO_RUN_LIVE"),
    reason="live-internet test; set SLEAP_IO_RUN_LIVE=1 to enable",
)
def test_sniff_over_http_live():
    """Optional: sniff a real public `.slp` URL.

    Skipped by default (CI has no guaranteed network); opt in with
    ``SLEAP_IO_RUN_LIVE=1`` and select ``-m live``.
    """
    assert _sniff_format("https://slp.sh/4M16VD/labels.slp") == "hdf5"


# ---------------------------------------------------------------------------
# download(): destination/filename resolution (pure, no network)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://host/data/labels.slp", "labels.slp"),
        ("https://host/labels.slp?token=abc#frag", "labels.slp"),
        ("https://host/a/b/c/my%20file.slp", "my file.slp"),
        ("s3://bucket/run/video.mp4", "video.mp4"),
        ("https://host/dir/", None),
        ("https://host", None),
        # Path-traversal vectors: encoded separators / dot-segments must NOT
        # survive into the result as real separators (would escape the dest dir).
        ("https://host/%2E%2E%2F%2E%2E%2Fevil.slp", "evil.slp"),
        ("https://host/foo%2F..%2F..%2Fevil.slp", "evil.slp"),
        ("https://host/%2Fetc%2Fpasswd", "passwd"),
        ("https://evil/a%5C..%5C..%5Cevil.slp", "evil.slp"),  # backslash sep
        ("https://host/files/..", None),
        ("https://host/files/.", None),
        ("https://host/%2E%2E", None),
    ],
)
def test_filename_from_url(url, expected):
    """`_filename_from_url` returns a safe decoded basename (or None)."""
    assert _filename_from_url(url) == expected


def test_resolve_target_path_none_dest_uses_filename():
    """`dest=None` writes the URL filename into the current directory."""
    assert _resolve_target_path(None, "labels.slp") == Path("labels.slp")


def test_resolve_target_path_none_dest_no_filename_is_none():
    """`dest=None` with no derivable filename returns None (caller must error)."""
    assert _resolve_target_path(None, None) is None


def test_resolve_target_path_existing_dir(tmp_path):
    """An existing-directory dest writes inside it using the filename."""
    assert _resolve_target_path(tmp_path, "labels.slp") == tmp_path / "labels.slp"


def test_resolve_target_path_trailing_slash_is_dir():
    """A dest string ending in a separator is treated as a directory."""
    assert _resolve_target_path("out/", "labels.slp") == Path("out/labels.slp")


def test_resolve_target_path_dir_without_filename_is_none(tmp_path):
    """A directory dest with no filename yet returns None."""
    assert _resolve_target_path(tmp_path, None) is None


def test_resolve_target_path_file_dest_is_literal(tmp_path):
    """A non-directory dest is used as the exact output path."""
    out = tmp_path / "sub" / "out.slp"
    assert _resolve_target_path(out, "ignored.slp") == out


@pytest.mark.parametrize("bad", ["/abs/local/path.slp", "relative/path.slp", "x.slp"])
def test_download_rejects_local_path(bad):
    """`download` raises ValueError for a non-URL input."""
    with pytest.raises(ValueError, match="expects a remote URL"):
        download(bad)


def test_download_no_filename_no_dest_raises():
    """A URL with no basename and no usable dest raises a clear ValueError."""
    with pytest.raises(ValueError, match="determine a destination filename"):
        download("https://host/dir/")


def test_download_url_traversal_contained(tmp_path):
    """A malicious encoded URL basename cannot escape a directory destination."""
    url = "https://host/%2E%2E%2F%2E%2E%2Fevil.slp"
    name = _filename_from_url(url)
    assert name == "evil.slp"
    target = _resolve_target_path(tmp_path, name)
    # The resolved target stays strictly inside the destination directory.
    assert target.parent.resolve() == tmp_path.resolve()
    assert tmp_path.resolve() in target.resolve().parents


def test_download_rejects_unsupported_scheme_and_redacts_credentials():
    """An unsupported scheme is rejected without leaking embedded credentials."""
    with pytest.raises(ValueError) as exc:
        download("ftp://user:s3cr3t@host/file.slp")
    msg = str(exc.value)
    assert "s3cr3t" not in msg
    assert "expects a remote URL" in msg


# ---------------------------------------------------------------------------
# download(): over HTTP (loopback pytest-httpserver)
# ---------------------------------------------------------------------------


def test_download_to_explicit_path(httpserver, tmp_path):
    """`download` writes the bytes to an explicit destination path."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    result = download(url, out, progress=False)

    assert result == out.resolve()
    assert out.read_bytes() == _HDF5_BODY


def test_download_default_dest_uses_url_basename(httpserver, tmp_path, monkeypatch):
    """`dest=None` writes the URL filename into the current directory."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    monkeypatch.chdir(tmp_path)

    result = download(url, progress=False)

    assert result == (tmp_path / "labels.slp").resolve()
    assert (tmp_path / "labels.slp").read_bytes() == _HDF5_BODY


def test_download_into_directory(httpserver, tmp_path):
    """A directory dest writes inside it using the URL filename."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out_dir = tmp_path / "downloads"
    out_dir.mkdir()

    result = download(url, out_dir, progress=False)

    assert result == (out_dir / "labels.slp").resolve()
    assert (out_dir / "labels.slp").read_bytes() == _HDF5_BODY


def test_download_creates_parent_dirs(httpserver, tmp_path):
    """Missing parent directories of the destination are created."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "a" / "b" / "out.slp"

    download(url, out, progress=False)

    assert out.read_bytes() == _HDF5_BODY


def test_download_skips_existing_without_network(httpserver, tmp_path):
    """An existing destination is returned without re-downloading (idempotent)."""
    hits: list[int] = []

    def _handler(request):
        hits.append(1)
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/labels.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"
    out.write_bytes(b"sentinel")

    result = download(url, out, progress=False)

    assert result == out.resolve()
    assert out.read_bytes() == b"sentinel"
    assert hits == [], "server was contacted despite an existing destination"


def test_download_overwrite_refetches(httpserver, tmp_path):
    """`overwrite=True` re-downloads over an existing destination."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"
    out.write_bytes(b"old")

    download(url, out, overwrite=True, progress=False)

    assert out.read_bytes() == _HDF5_BODY


def test_download_dir_collision_raises(httpserver, tmp_path):
    """A resolved target that is an existing directory raises IsADirectoryError."""
    httpserver.expect_request("/data").respond_with_data(_HDF5_BODY)
    url = httpserver.url_for("/data")  # basename "data"
    (tmp_path / "data").mkdir()

    with pytest.raises(IsADirectoryError, match="existing directory"):
        download(url, tmp_path, progress=False)


def test_download_no_part_file_left_on_success(httpserver, tmp_path):
    """A successful download leaves no `.part` temp file behind."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    download(url, out, progress=False)

    assert list(tmp_path.glob("*.part")) == []


def test_download_404_raises_and_cleans_up(httpserver, tmp_path):
    """A 404 raises RemoteIOError and leaves no file or `.part` behind."""
    httpserver.expect_request("/missing.slp").respond_with_data("no", status=404)
    url = httpserver.url_for("/missing.slp")
    out = tmp_path / "out.slp"

    with pytest.raises(RemoteIOError):
        download(url, out, progress=False, retries=0)

    assert not out.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_download_with_progress_bar(httpserver, tmp_path):
    """`progress=True` (default) still produces a correct file."""
    httpserver.expect_request("/labels.slp").respond_with_handler(
        _make_range_handler(_HDF5_BODY)
    )
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    download(url, out, progress=True)

    assert out.read_bytes() == _HDF5_BODY


def test_download_retries_then_succeeds(httpserver, tmp_path):
    """A transient 503 is retried and the download then succeeds."""
    state = {"n": 0}

    def _handler(request):
        state["n"] += 1
        if state["n"] == 1:
            return Response("busy", status=503)
        return Response(_HDF5_BODY, status=200)

    httpserver.expect_request("/flaky.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/flaky.slp")
    out = tmp_path / "out.slp"

    download(url, out, progress=False, retries=2)

    assert out.read_bytes() == _HDF5_BODY
    assert state["n"] >= 2


# ---------------------------------------------------------------------------
# download(): Google Drive
# ---------------------------------------------------------------------------


def test_filename_from_disposition_plain():
    """A plain `filename="..."` Content-Disposition is parsed."""
    assert _filename_from_disposition('attachment; filename="data.slp"') == "data.slp"


def test_filename_from_disposition_rfc5987():
    """An RFC 5987 `filename*=UTF-8''...` extended value is parsed and decoded."""
    value = "attachment; filename*=UTF-8''na%C3%AFve.slp"
    assert _filename_from_disposition(value) == "naïve.slp"


def test_filename_from_disposition_strips_path_components():
    """Directory components in the filename are stripped (path-traversal guard)."""
    assert _filename_from_disposition('attachment; filename="../../etc/x"') == "x"


@pytest.mark.parametrize("value", [None, "", "inline", "attachment"])
def test_filename_from_disposition_none(value):
    """Missing/filename-less Content-Disposition values yield None."""
    assert _filename_from_disposition(value) is None


@pytest.mark.parametrize(
    "value", ['attachment; filename="."', 'attachment; filename=".."']
)
def test_filename_from_disposition_dot_segments_rejected(value):
    """Bare dot-segment filenames are rejected (would target the dir itself)."""
    assert _filename_from_disposition(value) is None


def test_open_gdrive_with_name_returns_filename(gdrive_uc_template):
    """`_open_gdrive_with_name` returns the Content-Disposition filename."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    bio, name = _open_gdrive_with_name("https://drive.google.com/file/d/FILEID/view")

    assert bio.read() == _HDF5_BODY
    assert name == "data.bin"


def test_download_gdrive_uses_disposition_filename(gdrive_uc_template, tmp_path):
    """A Drive download into a directory uses the Content-Disposition filename."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)

    result = download("https://drive.google.com/file/d/FILEID/view", tmp_path)

    assert result == (tmp_path / "data.bin").resolve()
    assert (tmp_path / "data.bin").read_bytes() == _HDF5_BODY


def test_download_gdrive_explicit_dest(gdrive_uc_template, tmp_path):
    """A Drive download to an explicit path writes there."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)
    out = tmp_path / "labels.slp"

    result = download("https://drive.google.com/file/d/FILEID/view", out)

    assert result == out.resolve()
    assert out.read_bytes() == _HDF5_BODY


def test_download_gdrive_skips_existing_explicit_dest(gdrive_uc_template, tmp_path):
    """An existing explicit dest skips the Drive fetch entirely (idempotent)."""
    hits: list[int] = []

    def _uc_handler(request):
        hits.append(1)
        return Response("<html></html>", status=200, content_type="text/html")

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_uc_handler)
    out = tmp_path / "labels.slp"
    out.write_bytes(b"sentinel")

    result = download("https://drive.google.com/file/d/FILEID/view", out)

    assert result == out.resolve()
    assert out.read_bytes() == b"sentinel"
    assert hits == [], "Drive was contacted despite an existing destination"


def test_download_gdrive_dir_dest_skips_existing(gdrive_uc_template, tmp_path):
    """A dir-dest Drive download skips writing if the resolved name exists.

    The Drive filename is only known after fetching, so the existence check
    happens inside ``_download_gdrive`` (not the up-front path in ``download``).
    """
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)
    existing = tmp_path / "data.bin"
    existing.write_bytes(b"sentinel")

    result = download("https://drive.google.com/file/d/FILEID/view", tmp_path)

    assert result == existing.resolve()
    assert existing.read_bytes() == b"sentinel"


def test_download_gdrive_dir_collision_raises(gdrive_uc_template, tmp_path):
    """A Drive filename that collides with an existing subdir raises clearly."""
    _serve_gdrive_two_hop(gdrive_uc_template, file_bytes=_HDF5_BODY)
    (tmp_path / "data.bin").mkdir()  # collides with the Content-Disposition name

    with pytest.raises(IsADirectoryError, match="existing directory"):
        download("https://drive.google.com/file/d/FILEID/view", tmp_path)


def test_download_gdrive_no_filename_dir_dest_raises(gdrive_uc_template, tmp_path):
    """A Drive file with no Content-Disposition filename + dir dest raises."""

    def _handler(request):
        # Reach the file directly (non-HTML) with NO Content-Disposition, so no
        # filename can be derived.
        return Response(_HDF5_BODY, status=200, content_type="application/octet-stream")

    gdrive_uc_template.expect_request("/uc").respond_with_handler(_handler)

    with pytest.raises(ValueError, match="determine a destination filename"):
        download("https://drive.google.com/uc?id=FILEID", tmp_path)


# ---------------------------------------------------------------------------
# HTTP client: timeouts + proxies
# ---------------------------------------------------------------------------


@pytest.fixture
def no_proxy_env(monkeypatch):
    """Clear proxy settings and netrc logins inherited from the environment."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("NETRC", os.devnull)
    return monkeypatch


def _chained_http_fs():
    """Build the HTTP filesystem behind `simplecache::`/`filecache::` opens."""
    return fsspec.filesystem("http", **_http_inner_options(None))


@pytest.mark.parametrize(
    "make_fs", [lambda: _build_fsspec_filesystem("https"), _chained_http_fs]
)
def test_http_client_has_no_total_timeout(make_fs):
    """A transfer may take any time, but connecting and stalls are bounded."""
    fs = make_fs()
    timeout = fsspec.asyn.sync(fs.loop, fs.set_session).timeout

    assert timeout.total is None
    assert timeout.connect and timeout.sock_connect and timeout.sock_read


def test_download_outlasts_the_stall_timeout_while_data_flows(
    httpserver, tmp_path, monkeypatch, no_proxy_env
):
    """The stall timeout restarts with every piece of data received."""
    monkeypatch.setattr(_remote, "_SOCK_READ_TIMEOUT", 0.6)

    def _trickle():
        for _ in range(10):
            time.sleep(0.1)
            yield b"x" * 10

    httpserver.expect_request("/slow.slp").respond_with_handler(
        lambda request: Response(_trickle(), headers={"Content-Length": "100"})
    )

    start = time.monotonic()
    path = download(httpserver.url_for("/slow.slp"), tmp_path, progress=False)

    assert time.monotonic() - start > 0.6
    assert path.read_bytes() == b"x" * 100


def test_download_stalled_transfer_fails(
    httpserver, tmp_path, monkeypatch, no_proxy_env
):
    """A connection that goes silent partway fails and leaves nothing behind."""
    monkeypatch.setattr(_remote, "_SOCK_READ_TIMEOUT", 0.3)
    release = threading.Event()

    def _stall():
        yield b"x" * 10
        release.wait(10)

    httpserver.expect_request("/dead.slp").respond_with_handler(
        lambda request: Response(_stall(), headers={"Content-Length": "100"})
    )

    try:
        with pytest.raises(RemoteIOError, match="timeout"):
            download(httpserver.url_for("/dead.slp"), tmp_path, progress=False)
    finally:
        release.set()
    assert list(tmp_path.iterdir()) == []


def test_download_uses_proxy_from_environment(httpserver, tmp_path, no_proxy_env):
    """`HTTP_PROXY` is respected (the host itself does not resolve)."""
    httpserver.expect_request("/labels.slp").respond_with_data(_HDF5_BODY)
    no_proxy_env.setenv("http_proxy", httpserver.url_for(""))

    path = download("http://files.invalid/labels.slp", tmp_path, progress=False)

    assert path.read_bytes() == _HDF5_BODY
    assert httpserver.log[0][0].host == "files.invalid"


def test_download_respects_no_proxy(httpserver, tmp_path, no_proxy_env):
    """A host listed in `NO_PROXY` is reached directly."""
    httpserver.expect_request("/labels.slp").respond_with_data(_HDF5_BODY)
    no_proxy_env.setenv("http_proxy", "http://proxy.invalid:3128")
    no_proxy_env.setenv("no_proxy", httpserver.host)

    path = download(httpserver.url_for("/labels.slp"), tmp_path, progress=False)

    assert path.read_bytes() == _HDF5_BODY


@pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer token"}])
def test_download_ignores_netrc(httpserver, tmp_path, no_proxy_env, headers):
    """Reading proxies from the environment does not bring in netrc logins."""
    netrc = tmp_path / "netrc"
    netrc.write_text("default login user password secret\n")
    netrc.chmod(0o600)
    no_proxy_env.setenv("NETRC", str(netrc))
    httpserver.expect_request("/labels.slp").respond_with_data(_HDF5_BODY)

    download(
        httpserver.url_for("/labels.slp"),
        tmp_path / "out.slp",
        headers=headers,
        progress=False,
    )

    sent = httpserver.log[0][0].headers.get("Authorization")
    assert sent == (headers or {}).get("Authorization")


def test_http_client_gives_up_proxies_if_netrc_cannot_be_blocked(monkeypatch):
    """If aiohttp drops its private netrc method, warn once and send no logins."""
    monkeypatch.delattr(aiohttp.ClientSession, "_get_netrc_auth")
    _warn_proxies_off.cache_clear()

    async def _trusts_env():
        async with await _safe_get_client() as session:
            return session.trust_env

    with pytest.warns(RuntimeWarning, match="ignoring proxy settings") as record:
        assert not asyncio.run(_trusts_env())
        assert not asyncio.run(_trusts_env())
    assert len(record) == 1
    _warn_proxies_off.cache_clear()


def test_download_gdrive_uses_shared_http_client(
    httpserver, tmp_path, monkeypatch, no_proxy_env
):
    """Drive downloads use the environment's proxy and fail only on a stall."""
    sessions = []
    release = threading.Event()

    async def _recording_client(**kwargs):
        sessions.append(await _safe_get_client(**kwargs))
        return sessions[-1]

    def _stall():
        yield b"x" * 10
        release.wait(10)

    httpserver.expect_request("/uc").respond_with_handler(
        lambda request: Response(_stall(), headers={"Content-Length": "100"})
    )
    monkeypatch.setattr(_gdrive, "_safe_get_client", _recording_client)
    monkeypatch.setattr(
        _gdrive, "_UC_URL_TEMPLATE", "http://drive.invalid/uc?id={file_id}"
    )
    monkeypatch.setattr(_remote, "_SOCK_READ_TIMEOUT", 0.3)
    no_proxy_env.setenv("http_proxy", httpserver.url_for(""))

    try:
        with pytest.raises(RemoteIOError, match="timeout"):
            download("https://drive.google.com/uc?id=FILEID", tmp_path / "a.slp")
    finally:
        release.set()
    assert httpserver.log[0][0].host == "drive.invalid"
    assert [session.timeout.total for session in sessions] == [None]


# ---------------------------------------------------------------------------
# Garbage collection during a remote HDF5 read
# ---------------------------------------------------------------------------

#: Reads an HDF5 file from a local server while garbage that owns an h5py object is
#: waiting for the collector, which is made to run on fsspec's thread. Run in a process
#: of its own: when it deadlocks, no exception or signal handler can get it out.
_GC_DURING_READ = """
import gc, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fsspec.implementations.http as http
import h5py

from sleap_io.io import _remote

path = sys.argv[1]
body = open(path, "rb").read()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self, head=False):
        span = self.headers.get("Range")
        start, end = 0, len(body) - 1
        if span:
            start, end = (int(x) for x in span.split("=")[1].split("-"))
            end = min(end, len(body) - 1)
        self.send_response(206 if span else 200)
        self.send_header("Accept-Ranges", "bytes")
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        if not head:
            self.wfile.write(body[start : end + 1])


class Cycle:
    pass


def make_garbage():
    cycle = Cycle()
    cycle.itself, cycle.file = cycle, h5py.File(path, "r")


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()

gc.collect()
gc.set_threshold(100_000)  # Not before the request below.
make_garbage()
n_requests = 0
fetch_range = http.HTTPFile.async_fetch_range


async def fetch_and_allocate(self, start, end):
    # Allocate enough for an automatic collection on this thread.
    global n_requests
    n_requests += 1
    gc.set_threshold(10, 1, 1)
    kept = [[] for _ in range(10_000)]
    gc.set_threshold(100_000)
    return await fetch_range(self, start, end)


http.HTTPFile._fetch_range = http.sync_wrapper(fetch_and_allocate)

url = f"http://127.0.0.1:{server.server_port}/labels.slp"
with h5py.File(_remote.open_url(url, block_size=2**12), "r") as f:
    names = []
    f.visit(names.append)
assert names and n_requests > 1 and gc.isenabled()
print("done")
"""


def test_gc_during_remote_hdf5_read_does_not_deadlock(slp_minimal_pkg):
    """A collection on fsspec's thread would wait for h5py's lock forever."""
    result = subprocess.run(
        [sys.executable, "-c", _GC_DURING_READ, str(slp_minimal_pkg)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_gc_pause_restores_the_previous_state():
    """Nested and overlapping pauses resume once, and only if gc was enabled."""
    assert gc.isenabled()
    with _remote._gc_paused:
        assert not gc.isenabled()
        with _remote._gc_paused:
            assert not gc.isenabled()
        assert not gc.isenabled()
    assert gc.isenabled()

    with pytest.raises(OSError):
        with _remote._gc_paused:
            raise OSError
    assert gc.isenabled()

    gc.disable()
    try:
        with _remote._gc_paused:
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_pause_is_reset_in_a_forked_child(enabled):
    """What a child runs: nobody there would end the pauses of the parent's threads."""
    pause = _remote._PauseGC()
    if not enabled:
        gc.disable()
    try:
        pause.__enter__()
        assert not gc.isenabled()
        pause._after_fork()
        assert gc.isenabled() == enabled
        assert pause._depth == 0
        pause._after_fork()  # Forked outside a pause: nothing to undo.
        assert gc.isenabled() == enabled
    finally:
        gc.enable()


def test_pause_gc_in_fetches_without_a_loop_or_a_cache():
    """A filesystem without an event loop fetches as is; other files are left alone."""
    seen = []

    def fetch(start, end):
        seen.append((start, end, gc.isenabled()))
        return b"data"

    file_like = SimpleNamespace(cache=SimpleNamespace(fetcher=fetch), fs=None)
    assert _remote._pause_gc_in_fetches(file_like) is file_like
    assert file_like.cache.fetcher(0, 4) == b"data"
    assert seen == [(0, 4, False)]
    assert gc.isenabled()

    in_memory = io.BytesIO(b"data")
    assert _remote._pause_gc_in_fetches(in_memory) is in_memory


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_gc_pause_does_not_outlive_a_fork():
    """A process forked during a pause collects garbage again."""
    with _remote._gc_paused:
        pid = os.fork()
        if pid == 0:
            os._exit(0 if gc.isenabled() and _remote._gc_paused._depth == 0 else 1)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
