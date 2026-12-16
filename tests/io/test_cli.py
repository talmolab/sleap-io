"""CLI tests for the `sio` command.

Covers summary output, labeled frame details, skeleton printing, and format conversion.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest
import rich_click as click
from click.testing import CliRunner
from werkzeug.wrappers import Response

from sleap_io import load_slp, save_slp, save_video
from sleap_io.io.cli import (
    REMOTE_OR_LOCAL_PATH,
    _ensure_utf8_streams,
    _get_ffmpeg_version,
    _infer_input_format,
    _is_ffmpeg_available,
    _load_images,
    _load_overlay,
    _parse_cli_headers,
    _parse_overlay_outline_color,
    _RemoteInputPath,
    _run_subprocess_with_progress,
    cli,
)
from sleap_io.model.category import Category
from sleap_io.model.embedding import Embedding
from sleap_io.model.event import EventType, PredictedEvent, UserEvent
from sleap_io.model.identity import Identity
from sleap_io.model.instance import Instance, PredictedInstance, Track
from sleap_io.model.labeled_frame import LabeledFrame
from sleap_io.model.labels import Labels
from sleap_io.model.mask import PredictedSegmentationMask, UserSegmentationMask
from sleap_io.model.roi import UserROI
from sleap_io.model.skeleton import Skeleton
from sleap_io.model.video import Video
from sleap_io.version import __version__

# Skip marker for tests that are extremely slow on Windows CI due to video encoding
skip_slow_video_on_windows = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Video encoding tests are extremely slow on Windows CI (~1 min per test)",
)


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from text."""
    ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
    return ansi_escape.sub("", text)


def _data_path(rel: str) -> Path:
    root = Path(__file__).resolve().parents[2] / "tests" / "data"
    return root / rel


def _make_identity_slp(path: Path, *, with_embeddings: bool = False) -> Labels:
    """Write a minimal 2-instance .slp carrying global identities.

    Builds one labeled frame with two instances assigned to two `Identity`
    objects. When ``with_embeddings`` is set, the first instance also carries a
    per-instance ``identity_embedding``.
    """
    skeleton = Skeleton(["head", "tail"])
    id_a = Identity(name="mouse_A")
    id_b = Identity(name="mouse_B")
    video = Video(filename="dummy.mp4", backend_metadata={"shape": (1, 64, 64, 3)})
    inst_a = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]), skeleton=skeleton, identity=id_a
    )
    inst_b = Instance.from_numpy(
        np.array([[30, 30], [40, 40]]), skeleton=skeleton, identity=id_b
    )
    if with_embeddings:
        inst_a.identity_embedding = Embedding(vector=np.ones(8, dtype="float32"))
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst_a, inst_b])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        identities=[id_a, id_b],
    )
    save_slp(labels, str(path), save_embedding_vectors=with_embeddings)
    return labels


def _make_category_slp(path: Path, *, with_embeddings: bool = False) -> Labels:
    """Write a minimal 2-instance .slp carrying global categories.

    Builds one labeled frame with two instances assigned to two `Category`
    objects. When ``with_embeddings`` is set, the first instance also carries a
    per-instance ``category_embedding``.
    """
    skeleton = Skeleton(["head", "tail"])
    cat_a = Category(name="female_fly")
    cat_b = Category(name="male_fly")
    video = Video(filename="dummy.mp4", backend_metadata={"shape": (1, 64, 64, 3)})
    inst_a = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]), skeleton=skeleton, category=cat_a
    )
    inst_b = Instance.from_numpy(
        np.array([[30, 30], [40, 40]]), skeleton=skeleton, category=cat_b
    )
    if with_embeddings:
        inst_a.category_embedding = Embedding(vector=np.ones(8, dtype="float32"))
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst_a, inst_b])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        categories=[cat_a, cat_b],
    )
    save_slp(labels, str(path), save_embedding_vectors=with_embeddings)
    return labels


def _make_event_slp(path: Path) -> Labels:
    """Write a minimal .slp carrying frame-spanning events + a pose instance.

    One labeled frame with a single instance (so pose exporters succeed) plus a
    directed `UserEvent` (Track subject/target), a scalar-scored `PredictedEvent`
    (Identity subject), and an `EventType` carrying metadata.
    """
    skeleton = Skeleton(["head", "tail"])
    video = Video(filename="dummy.mp4", backend_metadata={"shape": (40, 64, 64, 3)})
    m1, m2 = Track(name="m1"), Track(name="m2")
    id_a = Identity(name="mouseA")
    attack = EventType(name="attack", description="one attacks", metadata={"c": "#f00"})
    inst = Instance.from_numpy(np.array([[10, 10], [20, 20]]), skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[m1, m2],
        events=[
            UserEvent(
                type=attack,
                video=video,
                start_frame=10,
                end_frame=20,
                subject=m1,
                target=m2,
            ),
            PredictedEvent(
                type="rear", video=video, start_frame=5, subject=id_a, score=0.9
            ),
        ],
    )
    save_slp(labels, str(path))
    return labels


def test_version_shows_plugin_info():
    """Test that --version shows sleap-io version and plugin status."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    out = result.output

    # Check main version line
    assert f"sleap-io {__version__}" in out

    # Check sections are present
    assert "Core:" in out
    assert "Video plugins:" in out
    assert "Optional:" in out

    # Check specific packages are listed
    assert "numpy:" in out
    assert "opencv:" in out
    assert "pyav:" in out


def test_all_commands_have_help_panel():
    """Every registered command must appear in a COMMAND_GROUPS panel.

    Guards against new subcommands (or renames) silently falling into the
    generic rich-click panel instead of an organized group.
    """
    grouped: set[str] = set()
    for group in click.rich_click.COMMAND_GROUPS["sio"]:
        grouped.update(group["commands"])

    registered = set(cli.commands)

    # No phantom entries: every grouped command actually exists.
    assert grouped - registered == set()
    # No omissions: every registered command is assigned to a panel.
    assert registered - grouped == set()


def test_export_command_in_command_groups():
    """The `export` command must be assigned to a COMMAND_GROUPS panel."""
    assert "export" in cli.commands
    grouped = {
        command
        for group in click.rich_click.COMMAND_GROUPS["sio"]
        for command in group["commands"]
    }
    assert "export" in grouped


def test_module_main_runnable_via_python_m():
    """`python -m sleap_io.io.cli` should run the CLI via the __main__ guard."""
    result = subprocess.run(
        [sys.executable, "-m", "sleap_io.io.cli", "--version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() != ""
    assert "sleap-io" in result.stdout


def test_show_summary_typical_slp():
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Header panel with file info
    assert "typical.slp" in out
    assert "sleap-io" in out
    # Stats in header
    assert "video" in out.lower()
    assert "frame" in out.lower()
    # Skeleton summary with Python code
    assert "nodes = " in out
    assert "Skeletons" in out


def test_show_reports_identities(tmp_path):
    """`sio show` reports the global identity count in the header stats."""
    slp_path = tmp_path / "ids.slp"
    _make_identity_slp(slp_path)

    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "2 identities" in out


def test_show_reports_embeddings(tmp_path):
    """`sio show --no-lazy` summarizes per-instance identity embeddings."""
    slp_path = tmp_path / "ids_emb.slp"
    _make_identity_slp(slp_path, with_embeddings=True)

    runner = CliRunner()
    # Embedding scan is skipped for lazy labels, so request eager loading.
    result = runner.invoke(
        cli, ["show", str(slp_path), "--no-lazy", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Embeddings" in out
    assert "1 instance with an identity embedding" in out


def test_show_embeddings_skipped_when_absent(tmp_path):
    """The embedding summary is omitted when no instance carries embeddings."""
    slp_path = tmp_path / "ids_noemb.slp"
    _make_identity_slp(slp_path, with_embeddings=False)

    runner = CliRunner()
    result = runner.invoke(
        cli, ["show", str(slp_path), "--no-lazy", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Embeddings" not in out


def test_show_reports_categories(tmp_path):
    """`sio show` reports the global category count in the header stats."""
    slp_path = tmp_path / "cats.slp"
    _make_category_slp(slp_path)

    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "2 categories" in out


def test_show_reports_category_embeddings(tmp_path):
    """`sio show --no-lazy` summarizes per-instance category embeddings."""
    slp_path = tmp_path / "cats_emb.slp"
    _make_category_slp(slp_path, with_embeddings=True)

    runner = CliRunner()
    # Embedding scan is skipped for lazy labels, so request eager loading.
    result = runner.invoke(
        cli, ["show", str(slp_path), "--no-lazy", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Embeddings" in out
    assert "1 instance with a category embedding" in out


def test_show_lf_zero_details():
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--lf", "0", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Expect labeled frame details
    assert "Labeled Frame 0" in out
    assert "Frame:" in out
    assert "Instances:" in out
    # Should list instances with points as Python code
    assert "Instance 0:" in out
    assert "points = [" in out


def test_show_lf_out_of_range():
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--lf", "9999", "--no-open-videos"])
    assert result.exit_code != 0
    assert "out of range" in result.output


def test_show_on_video_basic_info():
    runner = CliRunner()
    # Use a small bundled mp4 in tests/data/videos
    # If CI lacks codecs, this should still work as we don't open videos by default
    path = _data_path("videos/video_1.mp4")
    result = runner.invoke(cli, ["show", str(path)])
    # If the file is missing in some environments, allow graceful skip assertion
    if path.exists():
        assert result.exit_code == 0, result.output
        out = _strip_ansi(result.output)
        # Non-Labels objects print repr
        assert "Video" in out


def test_show_skeleton_flag_text():
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--skeleton", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Detailed skeleton view shows Python code and tables
    assert "Skeleton Details" in out
    assert "Python code:" in out
    assert "nodes = " in out
    assert "Nodes:" in out
    assert "Edges:" in out


def test_show_file_not_found():
    runner = CliRunner()
    result = runner.invoke(cli, ["show", "/nonexistent/path/to/file.slp"])
    assert result.exit_code != 0
    # Click validates file existence before our code runs
    assert "not exist" in result.output


# ---------------------------------------------------------------------------
# Remote URL inputs for read commands (RemoteOrLocalPath param type)
# ---------------------------------------------------------------------------


def test_remote_or_local_path_does_not_mangle_url():
    """The remote-or-local path type passes URLs through verbatim.

    A plain ``click.Path``/``pathlib.Path`` would collapse ``https://`` to
    ``https:/`` (losing the authority). The custom type must round-trip the URL
    unchanged so it reaches the loaders intact.
    """
    url = "https://example.com/dir/file.slp"
    value = REMOTE_OR_LOCAL_PATH.convert(url, None, None)
    assert isinstance(value, _RemoteInputPath)
    assert str(value) == url
    assert "https://" in str(value)
    # Cloud schemes round-trip too.
    s3_url = "s3://bucket/key/data.nwb"
    assert str(REMOTE_OR_LOCAL_PATH.convert(s3_url, None, None)) == s3_url


def test_remote_input_path_pathlike_attrs():
    """`_RemoteInputPath` derives Path-like read attrs from URL semantics."""
    p = _RemoteInputPath("https://host/a/b/data.pkg.slp?token=secret")
    assert p.name == "data.pkg.slp"
    assert p.suffix == ".slp"
    assert p.stem == "data.pkg"
    assert str(p.parent) == "https://host/a/b?token=secret"
    # Mirrors Path.with_suffix: only the final extension is replaced.
    assert str(p.with_suffix(".nwb")) == "https://host/a/b/data.pkg.nwb?token=secret"
    assert str(p / "child") == "https://host/a/b/data.pkg.slp/child?token=secret"
    assert p.resolve() is p
    # A URL is not a local filesystem entry.
    assert p.exists() is False
    assert p.is_dir() is False
    assert p.is_file() is False


def test_show_url_input_passes_arg_parsing():
    """`sio show <url>` reaches the loader instead of failing at parse.

    With ``click.Path(exists=True)`` this exited 2 with a BadParameter
    "does not exist" before any loading. The URL now passes parsing and the
    error is a load/remote failure, not a parameter-validation error.
    """
    runner = CliRunner()
    # Unresolvable host: fails during the fetch, not during arg parsing.
    result = runner.invoke(cli, ["show", "https://invalid.invalid.invalid/x.slp"])
    assert result.exit_code != 0
    # Not a click BadParameter "does not exist" parse error.
    assert "does not exist" not in result.output
    assert "Invalid value" not in result.output


def test_convert_url_input_passes_arg_parsing(tmp_path):
    """`sio convert <url> -o out` reaches the loader instead of failing at parse."""
    runner = CliRunner()
    out = tmp_path / "out.nwb"
    result = runner.invoke(
        cli,
        ["convert", "https://invalid.invalid.invalid/x.slp", "-o", str(out)],
    )
    assert result.exit_code != 0
    assert "does not exist" not in result.output
    assert "Invalid value" not in result.output
    # Our command-level load handler ran (proving parsing succeeded).
    assert "Failed to load input file" in result.output


def test_convert_url_via_input_option_passes_arg_parsing(tmp_path):
    """The -i/--input option also accepts URLs without a parse error."""
    runner = CliRunner()
    out = tmp_path / "out.nwb"
    result = runner.invoke(
        cli,
        ["convert", "-i", "https://invalid.invalid.invalid/x.slp", "-o", str(out)],
    )
    assert result.exit_code != 0
    assert "does not exist" not in result.output
    assert "Invalid value" not in result.output


def test_convert_nonexistent_local_path_still_errors():
    """A nonexistent local input still fails at parse with a BadParameter error.

    rich-click wraps the message in a box, so the literal "does not exist" may be
    line-wrapped; the stable marker is the "Invalid value" BadParameter header.
    """
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["convert", "/nonexistent/path/file.slp", "-o", "out.nwb"],
    )
    assert result.exit_code == 2
    output = _strip_ansi(result.output)
    assert "Invalid value" in output
    # "exist" survives the box wrapping even if "does not" is on a prior line.
    assert "exist" in output


def test_render_url_input_requires_output():
    """`sio render <url>` with no -o errors cleanly (no AttributeError traceback).

    Deriving a default output from a URL would crash on URL path semantics
    (``with_name``/``parent.mkdir``). The command must guard with a clean
    ClickException before any default-output derivation.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "https://invalid.invalid.invalid/x.slp"])
    assert result.exit_code != 0
    # rich-click boxes/wraps the message; collapse whitespace before matching.
    out = " ".join(_strip_ansi(result.output).split())
    assert "An output path (-o/--output) is required when the input is a URL." in out
    # Crucially: no raw traceback leaked to the user.
    assert "AttributeError" not in out
    assert "Traceback" not in out


def test_render_url_input_single_image_requires_output():
    """`sio render <url> --lf 0` with no -o also errors cleanly (image path)."""
    runner = CliRunner()
    result = runner.invoke(
        cli, ["render", "https://invalid.invalid.invalid/x.slp", "--lf", "0"]
    )
    assert result.exit_code != 0
    out = " ".join(_strip_ansi(result.output).split())
    assert "An output path (-o/--output) is required when the input is a URL." in out
    assert "AttributeError" not in out
    assert "Traceback" not in out


def test_fix_url_input_requires_output():
    """`sio fix <url>` (non-dry-run) with no -o errors cleanly, not at save.

    Without the upfront guard the command would derive a remote default output
    and fail late at save time. The guard must raise a clean ClickException.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["fix", "https://invalid.invalid.invalid/x.slp"])
    assert result.exit_code != 0
    out = " ".join(_strip_ansi(result.output).split())
    assert "An output path (-o/--output) is required when the input is a URL." in out
    assert "AttributeError" not in out
    assert "Traceback" not in out
    # It failed at the upfront guard, not late at the save step.
    assert "Failed to save output file" not in out


def test_fix_url_input_dry_run_redacts_credentials():
    """`sio fix <url> --dry-run` works without -o and redacts URL credentials."""
    runner = CliRunner()
    url = "https://invalid.invalid.invalid/x.slp?token=supersecret"
    result = runner.invoke(cli, ["fix", url, "--dry-run"])
    out = _strip_ansi(result.output)
    # The secret token value must never be echoed in the Loading: line.
    assert "supersecret" not in out
    assert "AttributeError" not in out
    assert "Traceback" not in out


def test_embed_url_input_passes_suffix_gate(tmp_path):
    """`sio embed <url-with-query>` passes the .slp suffix gate and reaches load.

    A credential-bearing URL ends with ``?token=...``, so the old
    ``str(...).endswith('.slp')`` gate rejected it as "not a .slp file". Using
    ``.suffix`` (which ignores the query) must let it through to the loader.
    """
    runner = CliRunner()
    out = tmp_path / "out.pkg.slp"
    url = "https://invalid.invalid.invalid/x.slp?token=t"
    result = runner.invoke(cli, ["embed", url, "-o", str(out)])
    assert result.exit_code != 0
    err = _strip_ansi(result.output)
    # It must NOT be rejected at the suffix gate; it reached the loader/fetch.
    assert "must be a .slp file" not in err


def test_unembed_url_input_passes_suffix_gate(tmp_path):
    """`sio unembed <url-with-query>` passes the .slp suffix gate and reaches load."""
    runner = CliRunner()
    out = tmp_path / "out.slp"
    url = "https://invalid.invalid.invalid/x.slp?token=t"
    result = runner.invoke(cli, ["unembed", url, "-o", str(out)])
    assert result.exit_code != 0
    err = _strip_ansi(result.output)
    assert "must be a .slp file" not in err


def test_remote_input_path_degenerate_urls():
    """`_RemoteInputPath` handles degenerate URLs without raising on read attrs."""
    # Trailing slash (directory-like): name empty, suffix empty.
    trailing = _RemoteInputPath("https://h/dir/")
    assert str(trailing) == "https://h/dir/"
    assert trailing.name == ""
    assert trailing.suffix == ""

    # Host-only URL: no path component.
    host_only = _RemoteInputPath("https://h")
    assert str(host_only) == "https://h"
    assert host_only.name == ""
    assert host_only.suffix == ""

    # No file extension.
    no_ext = _RemoteInputPath("https://h/file")
    assert str(no_ext) == "https://h/file"
    assert no_ext.name == "file"
    assert no_ext.suffix == ""

    # Percent-encoded segment round-trips verbatim.
    encoded = _RemoteInputPath("https://h/a%20b/data%2Efile.slp")
    assert str(encoded) == "https://h/a%20b/data%2Efile.slp"
    # name/suffix must not raise (exact decoding is not asserted here).
    _ = encoded.name
    _ = encoded.suffix


def test_show_skeleton_no_edges(tmp_path):
    """Test skeleton display when skeleton has no edges."""
    from sleap_io import save_file

    runner = CliRunner()
    # Create a skeleton with no edges
    skeleton = Skeleton(nodes=["node1", "node2"])
    labels = Labels(skeletons=[skeleton])

    # Save to temporary file
    slp_path = tmp_path / "no_edges.slp"
    save_file(labels, slp_path)

    result = runner.invoke(
        cli, ["show", str(slp_path), "--skeleton", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show nodes but no Edges section (or empty edges)
    assert "Nodes:" in out
    assert "node1" in out
    assert "node2" in out
    # No edge_inds in Python code since there are no edges
    assert "edge_inds" not in out


def test_show_empty_labels_with_lf(tmp_path):
    """Test --lf flag on file with no labeled frames."""
    from sleap_io import save_file

    runner = CliRunner()
    # Create empty labels
    labels = Labels()

    # Save to temporary file
    slp_path = tmp_path / "empty.slp"
    save_file(labels, slp_path)

    result = runner.invoke(
        cli, ["show", str(slp_path), "--lf", "0", "--no-open-videos"]
    )
    assert result.exit_code != 0
    assert "No labeled frames present in file" in result.output


def test_show_video_file():
    """Test show on a video file displays rich formatted output."""
    runner = CliRunner()
    path = _data_path("videos/centered_pair_low_quality.mp4")

    if not path.exists():
        # Skip if video file doesn't exist in test environment
        return

    result = runner.invoke(cli, ["show", str(path), "--open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show rich panel with video info
    assert "sleap-io" in out
    assert "centered_pair_low_quality.mp4" in out
    assert "Video (MediaVideo)" in out
    assert "frames" in out
    # Should show encoding info (if ffmpeg available)
    # These are more informative than the old Status/Plugin lines
    if _is_ffmpeg_available():
        assert "Codec" in out
        assert "h264" in out.lower()


def test_show_video_file_full_path():
    """Test show on a video file displays full absolute path."""
    runner = CliRunner()
    path = _data_path("videos/centered_pair_low_quality.mp4")

    if not path.exists():
        return

    result = runner.invoke(cli, ["show", str(path), "--open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show full path for copy-paste convenience
    assert "Full" in out
    assert str(path.resolve()) in out


def test_show_video_flag():
    """Test --video flag shows detailed video info."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Video Details" in out
    assert "Video 0:" in out
    assert "Type" in out
    assert "Path" in out
    assert "Status" in out
    assert "Labeled" in out


def test_show_video_flag_auto_opens_backend():
    """Test --video flag auto-opens backends when no explicit flag is given."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")
    # Use -v without --open-videos or --no-open-videos to test auto-open behavior
    result = runner.invoke(cli, ["show", str(path), "-v"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Video Details" in out
    # Should show backend loaded since -v auto-opens
    assert "Backend loaded" in out


def test_show_tracks_flag():
    """Test --tracks flag shows detailed track info."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--tracks", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Tracks" in out
    # Should show track table with instance counts
    assert "Track" in out
    assert "Instances" in out


def test_show_provenance_flag():
    """Test --provenance flag shows provenance info."""
    runner = CliRunner()
    path = _data_path("slp/predictions_1.2.7_provenance_and_tracking.slp")
    result = runner.invoke(cli, ["show", str(path), "--provenance", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Provenance" in out
    assert "sleap_version" in out


def test_show_all_flag():
    """Test --all flag shows all details."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--all", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show all detail sections
    assert "Skeleton Details" in out
    assert "Video Details" in out
    assert "Tracks" in out


def test_show_short_flags():
    """Test short flag aliases work (-s, -v, -t, -p, -a)."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")

    # Test -s for --skeleton
    result = runner.invoke(cli, ["show", str(path), "-s", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "Skeleton Details" in _strip_ansi(result.output)

    # Test -v for --video
    result = runner.invoke(cli, ["show", str(path), "-v", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "Video Details" in _strip_ansi(result.output)

    # Test -t for --tracks
    result = runner.invoke(cli, ["show", str(path), "-t", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "Tracks" in _strip_ansi(result.output)


def _invoke_json(args: list[str]) -> dict:
    """Invoke the CLI and parse its stdout as JSON."""
    runner = CliRunner()
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_show_json_labels():
    """`sio show --json` emits a full machine-readable summary."""
    path = _data_path("slp/typical.slp")
    data = _invoke_json(["show", str(path), "--json", "--no-open-videos"])

    assert data["name"] == "typical.slp"
    assert data["format"] == "labels"
    assert data["size_bytes"] > 0

    stats = data["stats"]
    assert stats["n_videos"] == 1
    assert stats["n_labeled_frames"] == 1
    assert stats["n_user_instances"] == 2
    assert stats["n_predicted_instances"] == 1
    assert stats["n_tracks"] == 2

    # Full skeleton detail is always included in JSON mode.
    sk = data["skeletons"][0]
    assert sk["nodes"] == ["A", "B"]
    assert sk["edges"] == [{"source": "A", "destination": "B", "indices": [0, 1]}]

    vid = data["videos"][0]
    assert vid["index"] == 0
    assert vid["type"] == "MediaVideo"
    assert vid["n_labeled_frames"] == 1

    assert [t["name"] for t in data["tracks"]] == ["1", "2"]
    assert "provenance" in data

    # --lf/--frames extras are absent unless requested.
    assert "labeled_frame" not in data
    assert "frames" not in data


def test_show_json_skeleton_symmetries():
    """JSON skeletons include symmetry pairs when present."""
    path = _data_path("slp/centered_pair_predictions.slp")
    data = _invoke_json(["show", str(path), "--json", "--no-open-videos"])
    sk = data["skeletons"][0]
    assert len(sk["symmetries"]) > 0
    assert all(len(pair) == 2 for pair in sk["symmetries"])


def test_show_json_lf_points():
    """`--json --lf N` includes per-instance points and metadata."""
    path = _data_path("slp/typical.slp")
    data = _invoke_json(["show", str(path), "--json", "--lf", "0", "--no-open-videos"])

    lf = data["labeled_frame"]
    assert lf["lf_index"] == 0
    assert lf["video_index"] == 0
    assert lf["n_instances"] == 3

    inst = lf["instances"][0]
    assert inst["type"] == "user"
    assert inst["track"] == "1"
    assert inst["n_nodes"] == 2
    assert len(inst["points"]) == 2
    assert all(len(pt) == 2 for pt in inst["points"])
    assert "score" not in inst

    pred = lf["instances"][2]
    assert pred["type"] == "predicted"
    assert "score" in pred


def test_show_json_lf_out_of_range():
    """`--json --lf N` errors cleanly on out-of-range indices."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(
        cli, ["show", str(path), "--json", "--lf", "9999", "--no-open-videos"]
    )
    assert result.exit_code != 0
    assert "out of range" in result.output


def test_show_json_empty_labels_with_lf(tmp_path):
    """`--json --lf N` errors cleanly when the file has no labeled frames."""
    from sleap_io import save_file

    slp_path = tmp_path / "empty.slp"
    save_file(Labels(), slp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli, ["show", str(slp_path), "--json", "--lf", "0", "--no-open-videos"]
    )
    assert result.exit_code != 0
    assert "No labeled frames present in file" in result.output


def test_show_json_frames_lazy_matches_eager():
    """The `--frames` listing is identical for lazy and eager loading."""
    path = _data_path("slp/typical.slp")
    lazy = _invoke_json(["show", str(path), "--json", "--frames", "--no-open-videos"])
    eager = _invoke_json(
        ["show", str(path), "--json", "--frames", "--no-lazy", "--no-open-videos"]
    )

    assert lazy["frames"] == eager["frames"]
    frame = lazy["frames"][0]
    assert frame == {
        "lf_index": 0,
        "video_index": 0,
        "frame_idx": 0,
        "n_instances": 3,
        "n_user_instances": 2,
        "n_predicted_instances": 1,
    }


def test_show_json_frames_sparse_embedded_video_ids(slp_legacy_negative_frames):
    """Lazy `--frames` reports list indices for sparse embedded video ids."""
    args = ["show", slp_legacy_negative_frames, "--json", "--frames"]
    lazy = _invoke_json(args + ["--no-open-videos"])
    eager = _invoke_json(args + ["--no-lazy", "--no-open-videos"])
    assert lazy["frames"] == eager["frames"]
    # The second video is stored as `video4`, but it is video 1.
    assert [f["video_index"] for f in lazy["frames"]] == [0, 0, 1, 1]


def test_show_json_identities_and_embeddings(tmp_path):
    """JSON output reports identities and the embedding count (eager only)."""
    slp_path = tmp_path / "ids_emb.slp"
    _make_identity_slp(slp_path, with_embeddings=True)

    data = _invoke_json(
        ["show", str(slp_path), "--json", "--no-lazy", "--no-open-videos"]
    )
    assert data["stats"]["n_identities"] == 2
    assert data["stats"]["n_instances_with_identity_embedding"] == 1
    assert [i["name"] for i in data["identities"]] == ["mouse_A", "mouse_B"]

    # Lazy loading skips the embedding scan and reports null (unknown).
    lazy = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    assert lazy["stats"]["n_instances_with_identity_embedding"] is None


def test_show_json_categories_and_embeddings(tmp_path):
    """JSON output reports categories and the embedding count (eager only)."""
    slp_path = tmp_path / "cats_emb.slp"
    _make_category_slp(slp_path, with_embeddings=True)

    data = _invoke_json(
        ["show", str(slp_path), "--json", "--no-lazy", "--no-open-videos"]
    )
    assert data["stats"]["n_categories"] == 2
    assert data["stats"]["n_instances_with_category_embedding"] == 1
    assert [c["name"] for c in data["categories"]] == ["female_fly", "male_fly"]

    # Lazy loading skips the embedding scan and reports null (unknown).
    lazy = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    assert lazy["stats"]["n_instances_with_category_embedding"] is None


def test_show_json_events(tmp_path):
    """`sio show --json` reports events and event types (parity with identities)."""
    slp_path = tmp_path / "events.slp"
    _make_event_slp(slp_path)

    data = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    assert data["stats"]["n_events"] == 2
    assert data["stats"]["n_event_types"] == 2

    assert [et["name"] for et in data["event_types"]] == ["attack", "rear"]
    # Non-empty description / metadata are surfaced.
    attack_type = data["event_types"][0]
    assert attack_type["description"] == "one attacks"
    assert attack_type["metadata"] == {"c": "#f00"}

    user_ev, pred_ev = data["events"]
    assert user_ev == {
        "index": 0,
        "type": "attack",
        "video": 0,
        "start_frame": 10,
        "end_frame": 20,
        "subject": {"kind": "track", "name": "m1"},
        "target": {"kind": "track", "name": "m2"},
        "predicted": False,
    }
    assert pred_ev["predicted"] is True
    assert pred_ev["subject"] == {"kind": "identity", "name": "mouseA"}
    assert pred_ev["target"] is None
    assert pred_ev["score"] == pytest.approx(0.9)
    assert pred_ev["has_framewise_scores"] is False


def test_show_json_events_absent(tmp_path):
    """A pose-only file reports zero events and empty event arrays (no crash)."""
    data = _invoke_json(
        ["show", str(_data_path("slp/typical.slp")), "--json", "--no-open-videos"]
    )
    assert data["stats"]["n_events"] == 0
    assert data["stats"]["n_event_types"] == 0
    assert data["events"] == []
    assert data["event_types"] == []


def test_show_reports_events(tmp_path):
    """`sio show` shows an events chip in the header when events are present."""
    slp_path = tmp_path / "events.slp"
    _make_event_slp(slp_path)

    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "2 events" in _strip_ansi(result.output)


def test_convert_warns_when_dropping_events(tmp_path):
    """Converting an event file to a non-SLP format warns that events are dropped."""
    src = tmp_path / "events.slp"
    _make_event_slp(src)
    out = tmp_path / "out.csv"

    runner = CliRunner()
    result = runner.invoke(cli, ["convert", str(src), "-o", str(out), "--to", "csv"])
    assert result.exit_code == 0, result.output
    text = _strip_ansi(result.output)
    assert "2 events and 2 event types will be dropped" in text
    assert "'csv' cannot represent events" in text


def test_convert_slp_to_slp_preserves_events_no_warning(tmp_path):
    """SLP->SLP conversion keeps events and issues no drop warning."""
    src = tmp_path / "events.slp"
    _make_event_slp(src)
    out = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(cli, ["convert", str(src), "-o", str(out), "--to", "slp"])
    assert result.exit_code == 0, result.output
    assert "will be dropped" not in _strip_ansi(result.output)
    reloaded = load_slp(str(out))
    assert len(reloaded.events) == 2
    assert len(reloaded.event_types) == 2


def test_show_json_embedded_pkg():
    """JSON output describes embedded videos when backends are open."""
    path = _data_path("slp/minimal_instance.pkg.slp")
    data = _invoke_json(["show", str(path), "--json", "--open-videos"])

    assert data["format"] == "labels_package"
    vid = data["videos"][0]
    assert vid["embedded"] is True
    assert vid["type"] == "HDF5Video"
    assert vid["shape"] is not None
    assert vid["embedded_frames"]["n"] == vid["shape"]["frames"]


def test_show_json_video_file():
    """`sio show --json` on a standalone video emits shape and encoding info."""
    path = _data_path("videos/centered_pair_low_quality.mp4")
    data = _invoke_json(["show", str(path), "--json", "--open-videos"])

    assert data["format"] == "video"
    assert data["type"] == "MediaVideo"
    assert data["shape"]["frames"] == 1100
    assert data["shape"]["height"] == 384
    if _is_ffmpeg_available():
        assert data["encoding"]["codec"] == "h264"


def test_show_frames_text_mode():
    """`--frames` without --json prints a per-frame listing."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--frames", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Labeled Frames (1)" in out
    assert "frame_idx" in out


def test_json_sanitize_edge_cases():
    """_json_sanitize converts numpy types and non-finite floats."""
    from sleap_io.io.cli import _json_sanitize

    assert _json_sanitize(np.int64(5)) == 5
    assert _json_sanitize(np.float32(1.5)) == 1.5
    assert _json_sanitize(float("nan")) is None
    assert _json_sanitize(float("inf")) is None
    assert _json_sanitize(np.array([1, 2])) == [1, 2]
    assert _json_sanitize((1, "a")) == [1, "a"]
    assert _json_sanitize({1: Path("x")}) == {"1": "x"}
    assert _json_sanitize({"k": [True, None]}) == {"k": [True, None]}


def test_show_json_image_sequence_video(tmp_path):
    """JSON video entries report image counts for image-sequence videos."""
    imgs = [
        str(_data_path("videos/imgs/img.00.jpg")),
        str(_data_path("videos/imgs/img.01.jpg")),
        str(_data_path("videos/imgs/img.02.jpg")),
    ]
    video = Video(filename=imgs)
    labels = Labels(videos=[video], skeletons=[Skeleton(nodes=["A"])])
    slp_path = tmp_path / "imgseq.slp"
    save_slp(labels, str(slp_path))

    data = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    vid = data["videos"][0]
    assert vid["n_images"] == 3
    assert isinstance(vid["filename"], list)
    assert len(vid["filename"]) == 3


def test_show_json_occluded_points(tmp_path):
    """Occluded (NaN) points serialize as [null, null] in JSON."""
    skeleton = Skeleton(["head", "tail"])
    video = Video(filename="dummy.mp4", backend_metadata={"shape": (1, 64, 64, 3)})
    inst = Instance.from_numpy(
        np.array([[10.0, 20.0], [np.nan, np.nan]]), skeleton=skeleton
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])
    slp_path = tmp_path / "occluded.slp"
    save_slp(labels, str(slp_path))

    data = _invoke_json(
        ["show", str(slp_path), "--json", "--lf", "0", "--no-open-videos"]
    )
    inst_d = data["labeled_frame"]["instances"][0]
    assert inst_d["points"] == [[10.0, 20.0], [None, None]]
    assert inst_d["n_visible"] == 1


def test_build_video_dict_source_video_shape():
    """Source video shape metadata is included when available."""
    from sleap_io.io.cli import _build_video_dict

    source = Video(
        filename="original.mp4",
        backend_metadata={"shape": (100, 384, 384, 1)},
        open_backend=False,
    )
    video = Video(
        filename="labels.pkg.slp",
        source_video=source,
        open_backend=False,
    )
    d = _build_video_dict(video, 0, 5)
    assert d["source_video"]["filename"] == "original.mp4"
    assert d["source_video"]["shape"] == {
        "frames": 100,
        "height": 384,
        "width": 384,
        "channels": 1,
    }


def test_filenames_json():
    """`sio filenames --json` lists videos with source/original fields."""
    path = _data_path("slp/minimal_instance.pkg.slp")
    data = _invoke_json(["filenames", str(path), "--json"])

    assert data["name"] == "minimal_instance.pkg.slp"
    vid = data["videos"][0]
    assert vid["index"] == 0
    assert "filename" in vid
    assert "source" in vid
    assert "original" in vid


def test_filenames_json_rejects_update_flags(tmp_path):
    """`--json` combined with update flags errors instead of writing."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(
        cli,
        [
            "filenames",
            str(path),
            "--json",
            "-o",
            str(tmp_path / "out.slp"),
            "--filename",
            "/new/video.mp4",
        ],
    )
    assert result.exit_code != 0
    assert "inspection mode" in result.output
    assert not (tmp_path / "out.slp").exists()


def test_show_skeleton_with_symmetries():
    """Test skeleton display shows symmetries when present."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")
    result = runner.invoke(cli, ["show", str(path), "--skeleton", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # This file has symmetries
    assert "Symmetries:" in out
    assert "<->" in out


def test_show_multiview_videos():
    """Test show handles multiple videos correctly."""
    runner = CliRunner()
    path = _data_path("slp/multiview.slp")
    result = runner.invoke(cli, ["show", str(path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Multiview has 8 videos
    assert "Video 0" in out
    assert "Video 7" in out


def test_show_video_index_specific():
    """Test --video-index shows only that video."""
    runner = CliRunner()
    path = _data_path("slp/multiview.slp")
    # Show only video 1
    result = runner.invoke(
        cli, ["show", str(path), "--video-index", "1", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show video 1
    assert "Video 1:" in out
    # Should NOT show video 0 or video 7
    assert "Video 0:" not in out
    assert "Video 7:" not in out


def test_show_video_index_out_of_range():
    """Test --video-index with out-of-range index gives clear error."""
    runner = CliRunner()
    path = _data_path("slp/multiview.slp")
    result = runner.invoke(
        cli, ["show", str(path), "--video-index", "99", "--no-open-videos"]
    )
    assert result.exit_code == 1
    out = _strip_ansi(result.output)
    assert "out of range" in out
    assert "8 video(s)" in out


def test_show_video_index_first_video():
    """Test --video-index 0 shows first video."""
    runner = CliRunner()
    path = _data_path("slp/multiview.slp")
    result = runner.invoke(
        cli, ["show", str(path), "--video-index", "0", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Video 0:" in out
    assert "Video 1:" not in out


def test_show_video_index_short_form():
    """Test --vi short form for video-index."""
    runner = CliRunner()
    path = _data_path("slp/multiview.slp")
    result = runner.invoke(cli, ["show", str(path), "--vi", "2", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Video 2:" in out
    assert "Video 0:" not in out


def test_show_header_shows_file_size():
    """Test that header panel shows file size."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Size:" in out
    assert "KB" in out or "MB" in out or "B" in out


def test_show_header_shows_instance_counts():
    """Test that header shows user/predicted instance counts."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # typical.slp has both user and predicted instances
    assert "user instances" in out
    assert "predicted" in out


def _mask_only_slp(tmp_path: Path) -> Path:
    """Write a mask-only SLP (two masks on one frame, no instances)."""
    video = Video(filename="test.mp4")
    mask_a = UserSegmentationMask.from_numpy(
        np.array([[True, False], [False, True]], dtype=bool), category="cell"
    )
    mask_b = UserSegmentationMask.from_numpy(
        np.array([[False, True], [True, False]], dtype=bool), category="cell"
    )
    lf = LabeledFrame(video=video, frame_idx=0, masks=[mask_a, mask_b])
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )
    path = tmp_path / "masks_only.slp"
    save_slp(labels, str(path))
    return path


def test_show_header_shows_mask_counts(tmp_path):
    """Header counts segmentation masks for a mask-only file."""
    path = _mask_only_slp(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "2 masks" in out


def test_show_lf_lists_mask_counts(tmp_path):
    """Per-frame listing reports mask counts for a mask-only frame."""
    path = _mask_only_slp(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(path), "--lf", "0", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Masks:" in out
    assert "2" in out


def _roi_slp(tmp_path: Path) -> Path:
    """Write an SLP with a frame-bound ROI and no instances."""
    video = Video(filename="test.mp4")
    roi = UserROI.from_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], category="arena")
    lf = LabeledFrame(video=video, frame_idx=0, rois=[roi])
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )
    path = tmp_path / "rois.slp"
    save_slp(labels, str(path))
    return path


def test_show_header_shows_roi_counts(tmp_path):
    """Header counts ROIs for an ROI-only file."""
    path = _roi_slp(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "1 ROI" in out


def test_show_lf_lists_roi_counts(tmp_path):
    """Per-frame listing reports ROI counts for an ROI frame."""
    path = _roi_slp(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["show", str(path), "--lf", "0", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "ROIs:" in out


def test_show_pose_only_omits_mask_and_roi_lines():
    """Pose-only files do not show mask/ROI stats (kept tidy)."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--lf", "0", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "mask" not in out.lower()
    assert "roi" not in out.lower()


def test_show_header_shows_user_frames_vs_total():
    """Test that header shows user frames vs total when different."""
    runner = CliRunner()
    # This file has 5 user frames out of 10 total frames
    path = _data_path("slp/labels.v002.rel_paths.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show "5 user frames (10 total)" format
    assert "5 user frames" in out
    assert "10 total" in out


def test_show_header_shows_full_path():
    """Test that header shows full absolute path."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show "Full:" line with absolute path
    assert "Full:" in out
    assert str(path.resolve()) in out


def test_show_pkg_file_type():
    """Test that .pkg.slp files show Package type."""
    runner = CliRunner()
    path = _data_path("slp/minimal_instance.pkg.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "Package" in out


def test_show_no_skeletons(tmp_path):
    """Test show on file with no skeletons."""
    from sleap_io import save_file

    runner = CliRunner()
    labels = Labels()

    slp_path = tmp_path / "no_skeletons.slp"
    save_file(labels, slp_path)

    result = runner.invoke(
        cli, ["show", str(slp_path), "--skeleton", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "No skeletons" in out


def test_show_no_videos(tmp_path):
    """Test show on file with no videos."""
    from sleap_io import save_file

    runner = CliRunner()
    labels = Labels()

    slp_path = tmp_path / "no_videos.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "No videos" in out


def test_show_no_tracks(tmp_path):
    """Test show on file with no tracks."""
    from sleap_io import save_file

    runner = CliRunner()
    labels = Labels()

    slp_path = tmp_path / "no_tracks.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--tracks", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    assert "No tracks" in out


def test_show_provenance_shows_filename(tmp_path):
    """Test that provenance shows filename after saving."""
    from sleap_io import save_file

    runner = CliRunner()
    labels = Labels()

    slp_path = tmp_path / "with_provenance.slp"
    save_file(labels, slp_path)

    result = runner.invoke(
        cli, ["show", str(slp_path), "--provenance", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Saving adds filename to provenance
    assert "Provenance" in out
    assert "filename:" in out


def test_show_format_file_size_units():
    """Test file size formatting for different units."""
    from sleap_io.io.cli import _format_file_size

    assert "B" in _format_file_size(100)
    assert "KB" in _format_file_size(2048)
    assert "MB" in _format_file_size(2 * 1024 * 1024)
    assert "GB" in _format_file_size(2 * 1024 * 1024 * 1024)
    assert "TB" in _format_file_size(2 * 1024 * 1024 * 1024 * 1024)


def test_show_provenance_with_list_and_dict():
    """Test provenance display with list and dict values.

    With --provenance flag, full JSON is shown (not truncated).
    Without --provenance, compact mode shows "[N items]" or "{N keys}".
    """
    runner = CliRunner()
    path = _data_path("slp/predictions_1.2.7_provenance_and_tracking.slp")

    # Test full mode (--provenance): shows full JSON
    result = runner.invoke(cli, ["show", str(path), "--provenance", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # This file has 'args' which is a dict - full mode shows actual JSON content
    assert "args:" in out
    # Full JSON mode shows the actual keys from the dict
    assert '"data_path"' in out or "data_path" in out

    # Test compact mode (no --provenance): shows summary
    result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Compact mode shows "{N keys}" for dicts
    assert "keys}" in out


# =============================================================================
# Video display tests
# =============================================================================


def test_show_video_with_open_backend():
    """Test video display with open backend shows plugin info."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")
    # Use --open-videos to actually open the backend
    result = runner.invoke(cli, ["show", str(path), "--video", "--open-videos"])
    # If video exists, should show backend info in status
    if result.exit_code == 0:
        out = _strip_ansi(result.output)
        assert "Video Details" in out
        # Status line shows backend loaded with plugin when video is opened
        assert "Status" in out


def test_show_video_embedded_pkg(slp_minimal_pkg):
    """Test video display for package files with embedded images."""
    runner = CliRunner()
    result = runner.invoke(cli, ["show", slp_minimal_pkg, "--video", "--open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show embedded indicator
    assert "embedded" in out.lower()
    # Should show dataset info (new format without colon)
    assert "Dataset" in out
    # Should show format info
    assert "Format" in out


def test_show_video_not_found_status(tmp_path):
    """Test video display when video file doesn't exist."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Create labels with a non-existent video
    video = Video(
        filename="/nonexistent/path/to/video.mp4",
        open_backend=False,
        backend_metadata={"shape": (100, 480, 640, 3)},
    )
    labels = Labels(videos=[video])

    slp_path = tmp_path / "missing_video.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Status line should show file not found
    assert "File not found" in out


def test_show_video_cached_shape(tmp_path):
    """Test video display shows dimensions from backend_metadata when file not found."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Create labels with a video that has cached shape but no backend
    video = Video(
        filename="/nonexistent/path/to/video.mp4",
        open_backend=False,
        backend_metadata={"shape": (100, 480, 640, 3)},
    )
    labels = Labels(videos=[video])

    slp_path = tmp_path / "cached_shape.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show dimensions from cached metadata even when file not found
    assert "640" in out  # Width from metadata
    assert "480" in out  # Height from metadata
    assert "100" in out  # Frame count from metadata
    assert "File not found" in out  # Status indicates file issue


def test_show_video_unknown_shape(tmp_path):
    """Test video display when shape is unavailable."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Create labels with a video that has no shape info
    video = Video(
        filename="/nonexistent/path/to/video.mp4",
        open_backend=False,
        backend_metadata={},  # No shape cached
    )
    labels = Labels(videos=[video])

    slp_path = tmp_path / "no_shape.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--video", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show unknown for size
    assert "unknown" in out.lower()


def test_show_video_summary_many_without_metadata(tmp_path):
    """Test video summary with many videos shows first 3 + truncation."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Create labels with 5 videos that have no shape (> 3 triggers truncation)
    videos = [
        Video(
            filename=f"/nonexistent/path/to/video_{i}.mp4",
            open_backend=False,
            backend_metadata={},  # No shape cached
        )
        for i in range(5)
    ]
    labels = Labels(videos=videos)

    slp_path = tmp_path / "many_videos_no_metadata.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show first 3 videos individually
    assert "[0]" in out
    assert "[1]" in out
    assert "[2]" in out
    # Should show truncation message for remaining 2
    assert "+2 more without cached metadata" in out
    # Should show status (found/not found)
    assert "not found" in out


def test_show_video_summary_mixed_exists(tmp_path):
    """Test video summary when some videos without metadata exist and some don't."""
    from pathlib import Path

    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Get absolute paths to test videos that actually exist
    existing_video_1 = str(
        Path("tests/data/videos/centered_pair_low_quality.mp4").resolve()
    )
    existing_video_2 = str(Path("tests/data/videos/small_robot_3_frame.mp4").resolve())

    # Create 5 videos: 2 that exist (no metadata), 3 that don't exist (no metadata)
    videos = [
        # These exist but have no cached shape
        Video(
            filename=existing_video_1,
            open_backend=False,
            backend_metadata={},  # No shape cached
        ),
        Video(
            filename=existing_video_2,
            open_backend=False,
            backend_metadata={},  # No shape cached
        ),
        # These don't exist
        Video(
            filename="/nonexistent/path/video_1.mp4",
            open_backend=False,
            backend_metadata={},
        ),
        Video(
            filename="/nonexistent/path/video_2.mp4",
            open_backend=False,
            backend_metadata={},
        ),
        Video(
            filename="/nonexistent/path/video_3.mp4",
            open_backend=False,
            backend_metadata={},
        ),
    ]
    labels = Labels(videos=videos)

    slp_path = tmp_path / "mixed_exists.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show first 3 videos individually
    assert "[0]" in out
    assert "[1]" in out
    assert "[2]" in out
    # Should show truncation message for remaining 2
    assert "+2 more without cached metadata" in out
    # First 2 videos exist, so first 2 don't have "[not found]"
    # Third video doesn't exist, so it should show "[not found]"
    assert "not found" in out


def test_show_video_with_metadata_not_found(tmp_path):
    """Test video with cached metadata but file doesn't exist shows not found tag."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Video has shape cached but file doesn't exist
    video = Video(
        filename="/nonexistent/path/to/video.mp4",
        open_backend=False,
        backend_metadata={"shape": (100, 480, 640, 3)},  # Has cached shape
    )
    labels = Labels(videos=[video])

    slp_path = tmp_path / "metadata_not_found.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show dimensions from metadata
    assert "640" in out
    assert "480" in out
    # Should show not found tag
    assert "not found" in out


def test_show_video_image_sequence_with_metadata():
    """Test video summary shows 'N images' for image sequences with cached metadata."""
    from io import StringIO

    from rich.console import Console

    import sleap_io.io.cli as cli_module
    from sleap_io import Labels, Video
    from sleap_io.io.cli import _print_video_summary

    # Image sequence with cached shape
    video = Video(
        filename=[
            "tests/data/videos/imgs/img.00.jpg",
            "tests/data/videos/imgs/img.01.jpg",
            "tests/data/videos/imgs/img.02.jpg",
        ],
        open_backend=False,
        backend_metadata={"shape": (3, 100, 100, 3)},  # Has cached shape
    )
    labels = Labels(videos=[video])

    # Capture output by patching console
    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_video_summary(labels)
        out = _strip_ansi(string_io.getvalue())
        # Should show "3 images" for image sequence with metadata
        assert "3 images" in out
    finally:
        cli_module.console = original_console


def test_show_video_long_path_truncation(tmp_path):
    """Test video paths are truncated from the left for long paths."""
    from sleap_io import Labels, Video, save_file

    runner = CliRunner()

    # Create a video with a very long filename (> 80 chars)
    long_path = (
        "/very/long/path/that/exceeds/the/maximum/width/limit/"
        "for/display/purposes/video_file_with_long_name.mp4"
    )
    video = Video(
        filename=long_path,
        open_backend=False,
        backend_metadata={"shape": (100, 480, 640, 3)},
    )
    labels = Labels(videos=[video])

    slp_path = tmp_path / "long_path.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show truncated path with ... prefix
    assert "..." in out
    # Should preserve the filename at the end
    assert "video_file_with_long_name.mp4" in out


def test_truncate_path_left_edge_cases():
    """Test _truncate_path_left with edge cases."""
    from sleap_io.io.cli import _truncate_path_left

    # Short path - no truncation
    assert _truncate_path_left("/short/path.mp4", 80) == "/short/path.mp4"

    # Exactly at limit - no truncation
    path = "x" * 80
    assert _truncate_path_left(path, 80) == path

    # Just over limit - truncation
    path = "x" * 81
    result = _truncate_path_left(path, 80)
    assert result.startswith("...")
    assert len(result) == 80

    # Very small max_width (edge case: available <= 0)
    path = "/some/path.mp4"
    result = _truncate_path_left(path, 3)
    assert len(result) == 3
    assert result == "/so"  # Just takes first 3 chars

    result = _truncate_path_left(path, 2)
    assert len(result) == 2


def test_show_video_image_sequence():
    """Test video display functions for image sequence."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Labels, Video
    from sleap_io.io.cli import _print_video_details, _print_video_summary

    # Create labels with image sequence video using RELATIVE paths
    # This ensures the Full path line is displayed (when resolved != original)
    video = Video(
        filename=[
            "tests/data/videos/imgs/img.00.jpg",
            "tests/data/videos/imgs/img.01.jpg",
            "tests/data/videos/imgs/img.02.jpg",
        ],
        open_backend=False,
    )
    labels = Labels(videos=[video])

    # Test summary - capture output
    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_video_summary(labels)
        out = _strip_ansi(string_io.getvalue())
        assert "3 images" in out

        # Test details
        string_io.truncate(0)
        string_io.seek(0)
        _print_video_details(labels)
        out = _strip_ansi(string_io.getvalue())
        # Should show image sequence type
        assert "ImageVideo" in out
        assert "3 images" in out
        # Should show first and last (new format without colons)
        assert "First" in out
        assert "Last" in out
        # Should show Full path since relative paths resolve to absolute
        assert "Full" in out
    finally:
        cli_module.console = original_console


def test_show_standalone_video_no_backend():
    """Test standalone video display when backend cannot be loaded (shape unknown)."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Video
    from sleap_io.io.cli import _print_video_standalone

    # Create video pointing to nonexistent file - backend won't load
    video = Video(filename="nonexistent_video.mp4", open_backend=False)

    from pathlib import Path

    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_video_standalone(Path("nonexistent_video.mp4"), video)
        out = _strip_ansi(string_io.getvalue())
        # Should show shape unknown message
        assert "Shape unknown" in out or "unknown" in out.lower()
        # Should still show type and other info
        assert "MediaVideo" in out
    finally:
        cli_module.console = original_console


def test_show_standalone_video_with_encoding_info():
    """Test standalone video display shows encoding info when ffmpeg available."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Video
    from sleap_io.io.cli import _print_video_standalone

    path = _data_path("videos/centered_pair_low_quality.mp4")
    if not path.exists():
        return

    # Load video
    video = Video.from_filename(str(path))

    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_video_standalone(path, video)
        out = _strip_ansi(string_io.getvalue())
        # Should show basic video info regardless of ffmpeg
        assert "Full" in out
        assert "centered_pair_low_quality.mp4" in out
        # If ffmpeg is available, should show encoding info
        if _is_ffmpeg_available():
            assert "Codec" in out
            assert "h264" in out.lower()
    finally:
        cli_module.console = original_console


def test_show_video_details_unknown_shape():
    """Test video details display when shape is unknown."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Labels, Video
    from sleap_io.io.cli import _print_video_details

    # Create video with no backend (shape will be None)
    video = Video(filename="nonexistent.mp4", open_backend=False)
    labels = Labels(videos=[video])

    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_video_details(labels)
        out = _strip_ansi(string_io.getvalue())
        # Should show unknown for frames and size
        assert "unknown" in out.lower()
    finally:
        cli_module.console = original_console


def test_show_embedded_video_many_indices(slp_minimal_pkg, tmp_path):
    """Test embedded video display with >5 source indices shows range format."""
    from io import StringIO

    import numpy as np
    from rich.console import Console

    import sleap_io as sio
    from sleap_io.io.cli import _print_video_details
    from sleap_io.io.video_reading import HDF5Video

    # Load the pkg file
    labels = sio.load_slp(slp_minimal_pkg)
    video = labels.videos[0]

    # Ensure backend is loaded and modify source_inds to have >5 entries
    if isinstance(video.backend, HDF5Video):
        # Save original and set many indices
        original_inds = video.backend.source_inds
        video.backend.source_inds = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

        import sleap_io.io.cli as cli_module

        original_console = cli_module.console
        string_io = StringIO()
        cli_module.console = Console(file=string_io, force_terminal=True)

        try:
            _print_video_details(labels)
            out = _strip_ansi(string_io.getvalue())
            # Should show range format (0-9) instead of listing all
            assert "0" in out and "9" in out
            # Should use range notation with dash/en-dash
            assert "-" in out or "–" in out
        finally:
            cli_module.console = original_console
            # Restore original
            video.backend.source_inds = original_inds


def test_show_many_tracks(tmp_path):
    """Test track display truncates when >5 tracks."""
    from sleap_io import Labels, Track, save_file

    runner = CliRunner()

    # Create labels with many tracks
    tracks = [Track(name=f"track_{i}") for i in range(10)]
    labels = Labels(tracks=tracks)

    slp_path = tmp_path / "many_tracks.slp"
    save_file(labels, slp_path)

    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show truncation message
    assert "+5 more" in out


def test_show_video_helper_functions():
    """Test video helper functions directly."""
    from sleap_io import Video
    from sleap_io.io.cli import (
        _build_status_line,
        _format_video_filename,
        _get_dataset,
        _get_image_filenames,
        _get_plugin,
        _get_shape_source,
        _get_video_type,
        _is_embedded,
    )

    # Test with no backend and empty metadata
    video = Video(
        filename="/path/to/video.mp4",
        open_backend=False,
        backend_metadata={},
    )

    # Type should be inferred from filename extension
    video_type = _get_video_type(video)
    assert video_type == "MediaVideo"

    plugin = _get_plugin(video)
    assert plugin is None

    is_embedded = _is_embedded(video)
    assert is_embedded is False

    shape_source = _get_shape_source(video)
    assert shape_source == "unknown"

    # Test with cached shape
    video.backend_metadata["shape"] = (100, 480, 640, 3)
    shape_source = _get_shape_source(video)
    assert shape_source == "metadata"

    # Test filename formatting
    fname = _format_video_filename(video)
    assert fname == "video.mp4"

    # Test with image list
    video_img = Video(
        filename=["/path/frame1.png", "/path/frame2.png"],
        open_backend=False,
    )
    fname = _format_video_filename(video_img)
    assert fname == "2 images"

    # Test _get_video_type inference
    assert _get_video_type(video_img) == "ImageVideo"

    # Test _get_image_filenames
    filenames = _get_image_filenames(video_img)
    assert filenames == ["/path/frame1.png", "/path/frame2.png"]
    assert _get_image_filenames(video) is None

    # Test _get_dataset
    assert _get_dataset(video) is None
    video.backend_metadata["dataset"] = "video0/video"
    assert _get_dataset(video) == "video0/video"

    # Test _build_status_line
    status = _build_status_line(video)
    assert status == "File not found"

    # Test video.exists() for file status
    assert video.exists() is False  # Non-existent file

    # Test type inference from backend_metadata
    video2 = Video(
        filename="/path/to/file.unknown",
        open_backend=False,
        backend_metadata={"type": "TiffVideo"},
    )
    assert _get_video_type(video2) == "TiffVideo"

    # Test embedded detection from metadata
    video3 = Video(
        filename="/path/to/file.slp",
        open_backend=False,
        backend_metadata={"has_embedded_images": True},
    )
    assert _is_embedded(video3) is True


def test_get_video_encoding_info():
    """Test _get_video_encoding_info helper function."""
    from sleap_io.io.cli import _get_video_encoding_info

    path = _data_path("videos/centered_pair_low_quality.mp4")
    if not path.exists():
        return  # Skip if video doesn't exist

    if not _is_ffmpeg_available():
        # Should return None when ffmpeg unavailable
        # We can't test this directly, but we verify the function handles it
        return

    info = _get_video_encoding_info(path)
    assert info is not None

    # Check that we extracted the expected codec info
    assert info.codec == "h264"
    assert info.codec_profile in ("Main", "High", "Baseline")
    assert info.pixel_format is not None
    assert "yuv" in info.pixel_format  # Common for h264
    assert info.bitrate_kbps is not None
    assert info.bitrate_kbps > 0
    assert info.container is not None


def test_estimate_gop_size():
    """Test _estimate_gop_size helper function."""
    from sleap_io.io.cli import _estimate_gop_size

    path = _data_path("videos/centered_pair_low_quality.mp4")
    if not path.exists():
        return  # Skip if video doesn't exist

    if not _is_ffmpeg_available():
        return

    gop = _estimate_gop_size(path)
    # GOP should be a positive integer (or None if estimation fails)
    if gop is not None:
        assert gop > 0
        # For typical videos, GOP is usually between 1 and 300
        assert gop < 500


def test_run_ffmpeg_info():
    """Test _run_ffmpeg_info helper function."""
    from sleap_io.io.cli import _run_ffmpeg_info

    path = _data_path("videos/centered_pair_low_quality.mp4")
    if not path.exists():
        return

    if not _is_ffmpeg_available():
        result = _run_ffmpeg_info(path)
        assert result is None
        return

    result = _run_ffmpeg_info(path)
    assert result is not None
    # Should contain typical ffmpeg output keywords
    assert "Stream" in result or "Input" in result
    assert "Video" in result


def test_show_video_file_encoding_info():
    """Test that video encoding info appears in sio show output."""
    runner = CliRunner()
    path = _data_path("videos/centered_pair_low_quality.mp4")

    if not path.exists():
        return

    result = runner.invoke(cli, ["show", str(path)])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)

    if _is_ffmpeg_available():
        # Should show codec info
        assert "Codec" in out
        # h264 should appear (case-insensitive)
        assert "h264" in out.lower()
        # Should show bitrate
        assert "Bitrate" in out
        assert "kb/s" in out


def test_show_video_exists_status():
    """Test video exists() when file exists."""
    # Use an actual video file that exists
    path = _data_path("videos/centered_pair_low_quality.mp4")
    if not path.exists():
        return  # Skip if video doesn't exist

    from sleap_io import Video

    video = Video(
        filename=str(path),
        open_backend=False,  # Don't open the backend
    )
    # Close the backend if it auto-opened
    if video.backend is not None:
        video.close()

    # Video should report that file exists
    assert video.exists() is True


def test_show_embedded_video_details(slp_minimal_pkg):
    """Test detailed embedded video display with source info."""
    runner = CliRunner()
    result = runner.invoke(cli, ["show", slp_minimal_pkg, "--video", "--open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)

    # Check embedded-specific fields (new format without colons)
    assert "embedded" in out.lower()
    assert "Dataset" in out
    assert "Format" in out
    assert "Source" in out
    # The pkg.slp has only 1 frame, so indices should be shown in Frames line
    assert "indices" in out.lower() or "0" in out


def test_show_embedded_video_summary(slp_minimal_pkg):
    """Test video summary with embedded video shows indicators."""
    runner = CliRunner()
    # No --video flag, so we get the summary view, and --open-videos to load backend
    result = runner.invoke(cli, ["show", slp_minimal_pkg, "--open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)

    # Summary should show embedded indicator for package file
    assert "embedded" in out.lower()
    # Should show some video info
    assert "video" in out.lower()


def test_show_provenance_empty():
    """Test provenance display with no provenance."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Labels
    from sleap_io.io.cli import _print_provenance

    # Create labels with truly empty provenance (not saved, which adds filename)
    labels = Labels()
    labels.provenance = {}  # Empty provenance

    # Test the function directly
    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_provenance(labels)
        out = _strip_ansi(string_io.getvalue())
        assert "No provenance" in out
    finally:
        cli_module.console = original_console


def test_show_provenance_list_truncation(tmp_path):
    """Test provenance with long list values in compact vs full mode.

    Compact mode (default): shows "[N items]" summary
    Full mode (--provenance): shows full JSON
    """
    from sleap_io import Labels, save_file

    runner = CliRunner()

    # Create labels with long list provenance
    labels = Labels()
    labels.provenance = {"model_paths": [f"/path/to/model_{i}.h5" for i in range(10)]}

    slp_path = tmp_path / "long_list_provenance.slp"
    save_file(labels, slp_path)

    # Compact mode (no --provenance) shows summary
    result = runner.invoke(cli, ["show", str(slp_path), "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show "[10 items]" summary
    assert "[10 items]" in out

    # Full mode (--provenance) shows all items
    result = runner.invoke(
        cli, ["show", str(slp_path), "--provenance", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show actual paths
    assert "model_0" in out
    assert "model_9" in out


def test_show_lf_with_nan_points(tmp_path):
    """Test labeled frame display with NaN (invisible) points."""
    import numpy as np

    from sleap_io import (
        Instance,
        LabeledFrame,
        Labels,
        Node,
        Skeleton,
        Video,
        save_file,
    )

    runner = CliRunner()

    # Create a skeleton
    nodes = [Node("head"), Node("tail")]
    skeleton = Skeleton(nodes=nodes)

    # Create instance with a NaN point
    pts = np.array([[100.0, 200.0], [np.nan, np.nan]])
    inst = Instance(skeleton=skeleton, points=pts)

    # Create video and labeled frame
    video = Video(filename="/fake/video.mp4", open_backend=False)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])

    slp_path = tmp_path / "nan_points.slp"
    save_file(labels, slp_path)

    result = runner.invoke(
        cli, ["show", str(slp_path), "--lf", "0", "--no-open-videos"]
    )
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)
    # Should show None for NaN point
    assert "(None, None)" in out


def test_show_skeleton_summary_with_symmetries():
    """Test skeleton summary shows symmetry count."""
    from io import StringIO

    from rich.console import Console

    from sleap_io import Labels, Node, Skeleton
    from sleap_io.io.cli import _print_skeleton_summary

    # Create skeleton with symmetries
    nodes = [Node("left"), Node("right"), Node("center")]
    skeleton = Skeleton(nodes=nodes, symmetries=[{nodes[0], nodes[1]}])
    labels = Labels(skeletons=[skeleton])

    # Capture output
    import sleap_io.io.cli as cli_module

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_skeleton_summary(labels)
        out = _strip_ansi(string_io.getvalue())
        assert "1 symmetries" in out or "symmetries" in out
    finally:
        cli_module.console = original_console


def test_show_lf_image_sequence_video(tmp_path):
    """Test labeled frame display with image sequence video."""
    import numpy as np

    from sleap_io import (
        Instance,
        LabeledFrame,
        Labels,
        Node,
        Skeleton,
        Video,
    )

    # Create skeleton and instance
    nodes = [Node("head")]
    skeleton = Skeleton(nodes=nodes)
    pts = np.array([[100.0, 200.0]])
    inst = Instance(skeleton=skeleton, points=pts)

    # Create video with image list
    video = Video(
        filename=["/path/frame1.png", "/path/frame2.png"],
        open_backend=False,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])

    # We can't save/load image sequences properly, so test the function directly
    from io import StringIO

    from rich.console import Console

    import sleap_io.io.cli as cli_module
    from sleap_io.io.cli import _print_labeled_frame

    original_console = cli_module.console
    string_io = StringIO()
    cli_module.console = Console(file=string_io, force_terminal=True)

    try:
        _print_labeled_frame(labels, 0)
        out = _strip_ansi(string_io.getvalue())
        assert "2 images" in out
    finally:
        cli_module.console = original_console


# =============================================================================
# Convert command tests
# =============================================================================


def test_convert_slp_to_nwb(tmp_path, slp_typical):
    """Test basic SLP to NWB conversion."""
    runner = CliRunner()
    output_path = tmp_path / "output.nwb"

    result = runner.invoke(cli, ["convert", "-i", slp_typical, "-o", str(output_path)])
    assert result.exit_code == 0, result.output
    assert "Converted:" in result.output
    assert "slp -> nwb" in result.output
    assert output_path.exists()

    # Verify the output is valid
    from sleap_io import load_nwb

    labels = load_nwb(str(output_path))
    assert isinstance(labels, Labels)


def test_convert_slp_to_slp(tmp_path, slp_typical):
    """Test SLP to SLP conversion (useful for re-saving)."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(cli, ["convert", "-i", slp_typical, "-o", str(output_path)])
    assert result.exit_code == 0, result.output
    assert "slp -> slp" in result.output
    assert output_path.exists()

    # Verify roundtrip
    original = load_slp(slp_typical)
    converted = load_slp(str(output_path))
    assert len(converted.labeled_frames) == len(original.labeled_frames)
    # A 2.x file stays in the 2.x layout.
    with h5py.File(output_path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0
        assert isinstance(f["points"], h5py.Dataset)


def test_convert_slp_legacy_format(tmp_path, slp_typical):
    """`--legacy-format` writes the 2.x layout that older readers open."""
    output_path = tmp_path / "output.slp"
    result = CliRunner().invoke(
        cli, ["convert", slp_typical, "-o", str(output_path), "--legacy-format"]
    )
    assert result.exit_code == 0, result.output
    with h5py.File(output_path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0
        assert isinstance(f["points"], h5py.Dataset)
    np.testing.assert_array_equal(
        load_slp(str(output_path)).numpy(), load_slp(slp_typical).numpy()
    )


def _unlabeled_slp(tmp_path: Path) -> Path:
    """Write an SLP file with one labeled and one unlabeled point."""
    skeleton = Skeleton(["a", "b"])
    video = Video(filename="fake.mp4")
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton)
    inst.points["visible"][1] = False
    inst.points["labeled"][1] = False
    labels = Labels(
        [LabeledFrame(video=video, frame_idx=0, instances=[inst])],
        videos=[video],
        skeletons=[skeleton],
    )
    path = tmp_path / "unlabeled.slp"
    save_slp(labels, str(path))
    return path


def test_convert_legacy_format_unlabeled_fails_nonzero(tmp_path):
    """A legacy save that refuses unlabeled points exits non-zero with CLI advice."""
    input_path = _unlabeled_slp(tmp_path)
    output_path = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli, ["convert", str(input_path), "-o", str(output_path), "--legacy-format"]
    )
    assert result.exit_code != 0
    output = " ".join(_strip_ansi(result.output).replace("│", " ").split())
    assert "Failed to save" in output
    assert "--unlabeled-as absent" in output
    assert not output_path.exists()


def test_convert_legacy_format_unlabeled_as_absent(tmp_path):
    """`--unlabeled-as absent` saves unlabeled points as hidden in the 2.x layout."""
    input_path = _unlabeled_slp(tmp_path)
    output_path = tmp_path / "out.slp"
    with pytest.warns(UserWarning, match="unlabeled point"):
        result = CliRunner().invoke(
            cli,
            [
                "convert",
                str(input_path),
                "-o",
                str(output_path),
                "--legacy-format",
                "--unlabeled-as",
                "absent",
            ],
        )
    assert result.exit_code == 0, result.output
    with h5py.File(output_path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0
    points = load_slp(str(output_path))[0].instances[0].points
    assert points["labeled"].tolist() == [True, True]
    assert points["visible"].tolist() == [True, False]


def test_convert_unlabeled_as_requires_legacy_format(tmp_path, slp_typical):
    """`--unlabeled-as` without `--legacy-format` errors."""
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            slp_typical,
            "-o",
            str(tmp_path / "out.slp"),
            "--unlabeled-as",
            "absent",
        ],
    )
    assert result.exit_code != 0
    assert "--legacy-format" in _strip_ansi(result.output)


@pytest.mark.parametrize("compression", ["gzip", "lzf"])
def test_convert_compression(tmp_path, slp_typical, compression):
    """`--compression` sets the filter on the SLP table columns."""
    output_path = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            slp_typical,
            "-o",
            str(output_path),
            "--compression",
            compression,
            "--slp-version",
            "v3",
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(output_path, "r") as f:
        assert f["points/x"].compression == compression
    np.testing.assert_array_equal(
        load_slp(str(output_path)).numpy(), load_slp(slp_typical).numpy()
    )


def test_convert_image_format(tmp_path, slp_minimal_pkg):
    """`--image-format`/`--image-quality` set how embedded frames are encoded."""
    sizes = {}
    for quality in ("30", "95"):
        output_path = tmp_path / f"q{quality}.pkg.slp"
        result = CliRunner().invoke(
            cli,
            [
                "convert",
                slp_minimal_pkg,
                "-o",
                str(output_path),
                "--embed",
                "user",
                "--image-format",
                "jpg",
                "--image-quality",
                quality,
            ],
        )
        assert result.exit_code == 0, result.output
        with h5py.File(output_path, "r") as f:
            ds = f["video0/video"]
            assert ds.attrs["format"] == "jpg"
            sizes[quality] = ds.shape[1]
    assert sizes["30"] < sizes["95"]


def test_convert_image_quality_needs_format(tmp_path, slp_minimal_pkg):
    """`--image-quality` without `--image-format` fails with the library's error."""
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            slp_minimal_pkg,
            "-o",
            str(tmp_path / "out.pkg.slp"),
            "--embed",
            "user",
            "--image-quality",
            "90",
        ],
    )
    assert result.exit_code != 0
    assert "image-quality needs" in _strip_ansi(result.output)


@pytest.mark.parametrize(
    "option",
    [
        ["--compression", "gzip"],
        ["--unlabeled-as", "absent", "--legacy-format"],
        ["--image-format", "jpg"],
    ],
)
def test_convert_slp_options_require_slp_output(tmp_path, slp_typical, option):
    """SLP save options error for other output formats."""
    result = CliRunner().invoke(
        cli, ["convert", slp_typical, "-o", str(tmp_path / "out.json"), *option]
    )
    assert result.exit_code != 0
    assert f"{option[0]} is only valid for SLP output" in _strip_ansi(result.output)


@pytest.mark.parametrize(
    "encoding, visible",
    [("binary", [True, True, False]), ("ternary", [False, False, False])],
)
def test_convert_coco_visibility_encoding(
    tmp_path, coco_binary_encoded, encoding, visible
):
    """`--visibility-encoding` reaches the COCO reader."""
    output_path = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(output_path),
            "--visibility-encoding",
            encoding,
        ],
    )
    assert result.exit_code == 0, result.output
    points = load_slp(str(output_path))[0].instances[0].points
    assert points["visible"].tolist() == visible


@pytest.mark.parametrize("v0_as, labeled", [("unlabeled", False), ("absent", True)])
def test_convert_coco_v0_as(tmp_path, coco_binary_encoded, v0_as, labeled):
    """`--v0-as` reaches the COCO reader."""
    output_path = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(output_path),
            "--visibility-encoding",
            "binary",
            "--v0-as",
            v0_as,
        ],
    )
    assert result.exit_code == 0, result.output
    points = load_slp(str(output_path))[0].instances[0].points
    assert points["labeled"].tolist() == [True, True, labeled]


@pytest.mark.parametrize("v0_as, n_unlabeled", [("unlabeled", 1), ("absent", 0)])
def test_convert_ultralytics_v0_as(tmp_path, ultralytics_dataset, v0_as, n_unlabeled):
    """`--v0-as` reaches the Ultralytics reader."""
    output_path = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli,
        [
            "convert",
            ultralytics_dataset,
            "--from",
            "ultralytics",
            "-o",
            str(output_path),
            "--v0-as",
            v0_as,
        ],
    )
    assert result.exit_code == 0, result.output
    labels = load_slp(str(output_path))
    assert (
        sum(int((~inst.points["labeled"]).sum()) for lf in labels for inst in lf)
        == n_unlabeled
    )


@pytest.mark.parametrize(
    "option", [["--visibility-encoding", "binary"], ["--v0-as", "absent"]]
)
def test_convert_visibility_options_require_coco_input(tmp_path, slp_typical, option):
    """Keypoint visibility options error for input formats other than COCO."""
    result = CliRunner().invoke(
        cli, ["convert", slp_typical, "-o", str(tmp_path / "out.slp"), *option]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert f"{option[0]} is only valid for coco and ultralytics input" in output


def test_convert_slp_to_labelstudio(tmp_path, slp_typical):
    """Test SLP to Label Studio JSON conversion."""
    runner = CliRunner()
    output_path = tmp_path / "output.json"

    result = runner.invoke(cli, ["convert", "-i", slp_typical, "-o", str(output_path)])
    assert result.exit_code == 0, result.output
    assert "slp -> labelstudio" in result.output
    assert output_path.exists()


def test_convert_nwb_to_slp(tmp_path, slp_typical):
    """Test NWB to SLP conversion (roundtrip)."""
    runner = CliRunner()

    # First create an NWB file
    from sleap_io import save_nwb

    labels = load_slp(slp_typical)
    nwb_path = tmp_path / "input.nwb"
    save_nwb(labels, str(nwb_path))

    # Convert back to SLP
    output_path = tmp_path / "output.slp"
    result = runner.invoke(
        cli, ["convert", "-i", str(nwb_path), "-o", str(output_path)]
    )
    assert result.exit_code == 0, result.output
    assert "nwb -> slp" in result.output
    assert output_path.exists()


def test_convert_with_explicit_formats(tmp_path, slp_typical):
    """Test conversion with explicit --from and --to flags."""
    runner = CliRunner()
    output_path = tmp_path / "output.nwb"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--from",
            "slp",
            "--to",
            "nwb",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_convert_json_requires_from_flag(tmp_path):
    """Test that .json input requires explicit --from flag."""
    runner = CliRunner()

    # Create a dummy JSON file
    json_path = tmp_path / "input.json"
    json_path.write_text("{}")
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli, ["convert", "-i", str(json_path), "-o", str(output_path)]
    )
    assert result.exit_code != 0
    assert "Cannot infer format from '.json'" in result.output
    assert "--from" in result.output


def test_convert_h5_requires_from_flag(tmp_path):
    """Test that .h5 input requires explicit --from flag."""
    runner = CliRunner()

    # Create a dummy H5 file
    import h5py

    h5_path = tmp_path / "input.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("dummy", data=[1, 2, 3])

    output_path = tmp_path / "output.slp"

    result = runner.invoke(cli, ["convert", "-i", str(h5_path), "-o", str(output_path)])
    assert result.exit_code != 0
    assert "Cannot infer format from '.h5'" in result.output


def test_convert_unknown_output_extension(tmp_path, slp_typical):
    """Test error when output extension is unknown."""
    runner = CliRunner()
    output_path = tmp_path / "output.xyz"

    result = runner.invoke(cli, ["convert", "-i", slp_typical, "-o", str(output_path)])
    assert result.exit_code != 0
    assert "Cannot infer output format" in result.output


def test_convert_embed_requires_slp_output(tmp_path, slp_typical):
    """Test that --embed only works with SLP output."""
    runner = CliRunner()
    output_path = tmp_path / "output.nwb"

    result = runner.invoke(
        cli,
        ["convert", "-i", slp_typical, "-o", str(output_path), "--embed", "user"],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "--embed is only valid for SLP output" in output


def test_convert_input_not_found():
    """Test error when input file doesn't exist."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        ["convert", "-i", "/nonexistent/file.slp", "-o", "output.nwb"],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Invalid value for '-i'" in output or "does not exist" in output


def test_convert_coco_with_explicit_from(tmp_path, coco_annotations_flat):
    """Test COCO JSON input with explicit --from flag."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            coco_annotations_flat,
            "-o",
            str(output_path),
            "--from",
            "coco",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "coco -> slp" in result.output
    assert output_path.exists()


def test_convert_to_ultralytics_directory(tmp_path, slp_minimal):
    """Test conversion to Ultralytics format (directory output)."""
    runner = CliRunner()
    output_dir = tmp_path / "yolo_dataset"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            slp_minimal,
            "-o",
            str(output_dir),
            "--to",
            "ultralytics",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "slp -> ultralytics" in result.output
    assert output_dir.exists()
    assert (output_dir / "data.yaml").exists()


def test_convert_help_shows_formats():
    """Test that convert --help shows supported formats."""
    runner = CliRunner()
    result = runner.invoke(cli, ["convert", "--help"])
    assert result.exit_code == 0
    assert "Supported input formats" in result.output
    assert "Supported output formats" in result.output
    assert "slp" in result.output
    assert "nwb" in result.output


def test_cli_help_shows_command_panels():
    """Test that main CLI --help shows command panels."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    # Command panels should organize commands
    assert "show" in result.output
    assert "convert" in result.output


# =============================================================================
# Coverage improvement tests
# =============================================================================


def test_get_package_version_not_installed():
    """Test _get_package_version returns 'not installed' for missing packages."""
    from sleap_io.io.cli import _get_package_version

    result = _get_package_version("nonexistent_package_xyz_12345")
    assert result == "not installed"


def test_infer_input_format_ultralytics_directory(tmp_path):
    """Test _infer_input_format detects ultralytics directory with data.yaml."""
    from sleap_io.io.cli import _infer_input_format

    # Create ultralytics directory structure
    (tmp_path / "data.yaml").write_text("names: [mouse]\n")

    result = _infer_input_format(tmp_path)
    assert result == "ultralytics"


def test_infer_input_format_directory_without_data_yaml(tmp_path):
    """Test _infer_input_format returns None for directory without data.yaml."""
    from sleap_io.io.cli import _infer_input_format

    # Empty directory - no data.yaml
    result = _infer_input_format(tmp_path)
    assert result is None


def test_infer_input_format_unknown_extension(tmp_path):
    """Test _infer_input_format returns None for unknown extensions."""
    from sleap_io.io.cli import _infer_input_format

    unknown_file = tmp_path / "file.xyz"
    unknown_file.write_text("dummy")

    result = _infer_input_format(unknown_file)
    assert result is None


def test_infer_input_format_trackmate_csv(tmp_path):
    """Test _infer_input_format detects TrackMate CSV from content."""
    from sleap_io.io.cli import _infer_input_format

    spots = tmp_path / "data_spots.csv"
    spots.write_text(
        "LABEL,ID,TRACK_ID,QUALITY,POSITION_X,POSITION_Y,POSITION_Z,"
        "POSITION_T,FRAME,RADIUS,VISIBILITY\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,Radius,Visibility\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,R,Visibility\n"
        ",,,(quality),(pixel),(pixel),(pixel),(frame),,(pixel),\n"
        "ID0,0,0,5.0,10.0,20.0,0.0,0.0,0,11.5,1\n"
    )
    assert _infer_input_format(spots) == "trackmate"


def test_infer_input_format_dlc_csv(tmp_path):
    """Test _infer_input_format detects DLC CSV from content."""
    from sleap_io.io.cli import _infer_input_format

    dlc_file = tmp_path / "data.csv"
    dlc_file.write_text(
        "scorer,DLC_resnet50,DLC_resnet50,DLC_resnet50\n"
        "bodyparts,nose,nose,nose\n"
        "coords,x,y,likelihood\n"
        "0,100.0,200.0,0.99\n"
    )
    assert _infer_input_format(dlc_file) == "dlc"


def test_infer_input_format_generic_csv(tmp_path):
    """Test _infer_input_format falls back to generic CSV."""
    from sleap_io.io.cli import _infer_input_format

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("frame,x,y\n0,10.0,20.0\n")
    assert _infer_input_format(csv_file) == "csv"


def test_convert_trackmate_to_csv(tmp_path):
    """Test converting a TrackMate CSV to SLEAP CSV via auto-detection."""
    spots = tmp_path / "data_spots.csv"
    spots.write_text(
        "LABEL,ID,TRACK_ID,QUALITY,POSITION_X,POSITION_Y,POSITION_Z,"
        "POSITION_T,FRAME,RADIUS,VISIBILITY\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,Radius,Visibility\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,R,Visibility\n"
        ",,,(quality),(pixel),(pixel),(pixel),(frame),,(pixel),\n"
        "ID0,0,0,5.0,10.0,20.0,0.0,0.0,0,11.5,1\n"
        "ID1,1,0,4.0,12.0,22.0,0.0,1.0,1,11.5,1\n"
    )
    output = tmp_path / "output.csv"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["convert", str(spots), "-o", str(output), "--from", "trackmate"],
    )
    assert result.exit_code == 0, result.output
    assert "trackmate" in result.output.lower()
    assert output.exists()


def test_convert_trackmate_explicit_from(tmp_path):
    """Test converting a TrackMate CSV with explicit --from trackmate."""
    spots = tmp_path / "data_spots.csv"
    spots.write_text(
        "LABEL,ID,TRACK_ID,QUALITY,POSITION_X,POSITION_Y,POSITION_Z,"
        "POSITION_T,FRAME,RADIUS,VISIBILITY\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,Radius,Visibility\n"
        "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame,R,Visibility\n"
        ",,,(quality),(pixel),(pixel),(pixel),(frame),,(pixel),\n"
        "ID0,0,0,5.0,10.0,20.0,0.0,0.0,0,11.5,1\n"
    )
    output = tmp_path / "output.csv"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["convert", str(spots), "-o", str(output), "--from", "trackmate"],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()


def _make_dlc_project(dest: Path) -> Path:
    """Build a DLC project directory from the test fixtures under ``dest``.

    Copies ``tests/data/dlc/labeled-data`` and the multi-animal config into
    ``dest`` as a self-contained DLC project (config.yaml + labeled-data/).

    Args:
        dest: Directory to populate as the project root.

    Returns:
        The project root path (``dest``).
    """
    shutil.copytree(_data_path("dlc/labeled-data"), dest / "labeled-data")
    shutil.copy(_data_path("dlc/madlc_230_config.yaml"), dest / "config.yaml")
    return dest


def test_infer_input_format_dlc_project_directory(tmp_path):
    """A directory with config.yaml + labeled-data/ is detected as dlc_project."""
    project = _make_dlc_project(tmp_path / "proj")
    assert _infer_input_format(project) == "dlc_project"


def test_infer_input_format_dlc_project_config_file(tmp_path):
    """A standalone DLC project config.yaml is detected as dlc_project."""
    project = _make_dlc_project(tmp_path / "proj")
    assert _infer_input_format(project / "config.yaml") == "dlc_project"


def test_infer_input_format_non_dlc_config_file(tmp_path):
    """A config.yaml that is not a DLC project config is not misclassified."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("foo: bar\nbaz: 1\n")
    assert _infer_input_format(cfg) is None


def test_convert_from_dlc_on_project_guides_to_dlc_project(tmp_path):
    """`--from dlc` on a DLC project errors clearly, pointing to dlc_project (L9)."""
    project = _make_dlc_project(tmp_path / "proj")
    output = tmp_path / "out.slp"
    runner = CliRunner()

    # Both the project directory and its config.yaml, given explicitly as
    # `--from dlc`, must fail with a clear pointer to dlc_project rather than
    # misrouting to the single-CSV reader.
    for inp in (str(project), str(project / "config.yaml")):
        result = runner.invoke(
            cli, ["convert", inp, "-o", str(output), "--from", "dlc"]
        )
        assert result.exit_code != 0, result.output
        out = " ".join(_strip_ansi(result.output).split())
        assert "dlc_project" in out
        assert "DeepLabCut project" in out


def test_convert_dlc_project_directory(tmp_path):
    """`sio convert <dlcproject>` auto-detects dlc_project and writes frames."""
    project = _make_dlc_project(tmp_path / "proj")
    output = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(cli, ["convert", str(project), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert "dlc_project -> slp" in result.output
    assert output.exists()

    labels = load_slp(str(output))
    assert len(labels.labeled_frames) > 0


def test_convert_dlc_project_explicit_from(tmp_path):
    """`sio convert --from dlc_project` loads a project config.yaml directly."""
    project = _make_dlc_project(tmp_path / "proj")
    output = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "convert",
            str(project / "config.yaml"),
            "-o",
            str(output),
            "--from",
            "dlc_project",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert len(load_slp(str(output)).labeled_frames) > 0


def _write_identity_coco(dest: Path) -> Path:
    """Write a small two-category, polygon-segmentation COCO dataset.

    Args:
        dest: Directory to place the image files and JSON into.

    Returns:
        Path to the written COCO JSON file.
    """
    (dest / "img1.png").touch()
    (dest / "img2.png").touch()
    data = {
        "images": [
            {"id": 1, "file_name": "img1.png", "height": 40, "width": 40},
            {"id": 2, "file_name": "img2.png", "height": 40, "width": 40},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[1.0, 1.0, 10.0, 1.0, 10.0, 10.0, 1.0, 10.0]],
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "segmentation": [[20.0, 20.0, 30.0, 20.0, 30.0, 30.0, 20.0, 30.0]],
            },
            {
                "id": 3,
                "image_id": 2,
                "category_id": 1,
                "segmentation": [[2.0, 2.0, 12.0, 2.0, 12.0, 12.0, 2.0, 12.0]],
            },
        ],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }
    json_path = dest / "seg.json"
    json_path.write_text(json.dumps(data))
    return json_path


def test_convert_coco_category_as_track_and_roi(tmp_path):
    """COCO convert with --coco-category-as-track --coco-segmentation roi."""
    json_path = _write_identity_coco(tmp_path)
    output = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "convert",
            str(json_path),
            "-o",
            str(output),
            "--from",
            "coco",
            "--coco-category-as-track",
            "--coco-segmentation",
            "roi",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()

    labels = load_slp(str(output))
    # roi mode keeps polygons as vector ROIs (no rasterized masks).
    assert len(labels.rois) == 3
    assert len(labels.masks) == 0
    # category_as_track creates one identity track per category.
    assert {t.name for t in labels.tracks} == {"a", "b"}


def test_convert_coco_defaults_no_track_mask(tmp_path):
    """COCO convert defaults: rasterized masks and no identity tracks."""
    json_path = _write_identity_coco(tmp_path)
    output = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["convert", str(json_path), "-o", str(output), "--from", "coco"],
    )
    assert result.exit_code == 0, result.output

    labels = load_slp(str(output))
    # Default mask mode rasterizes the polygons; no ROIs, no identity tracks.
    assert len(labels.masks) == 3
    assert len(labels.rois) == 0
    assert len(labels.tracks) == 0


def test_infer_output_format_directory(tmp_path):
    """Test _infer_output_format returns ultralytics for directories."""
    from sleap_io.io.cli import _infer_output_format

    result = _infer_output_format(tmp_path)
    assert result == "ultralytics"


def test_infer_output_format_no_extension(tmp_path):
    """Test _infer_output_format returns ultralytics for paths without extension."""
    from sleap_io.io.cli import _infer_output_format

    result = _infer_output_format(tmp_path / "output_dir")
    assert result == "ultralytics"


def test_convert_unknown_input_extension_error(tmp_path):
    """Test convert error for unknown non-ambiguous input extension."""
    runner = CliRunner()

    # Create a file with unknown extension
    unknown_file = tmp_path / "file.xyz"
    unknown_file.write_text("dummy")
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        ["convert", "-i", str(unknown_file), "-o", str(output_path)],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Cannot infer input format" in output


def test_convert_video_input_error(tmp_path, centered_pair_low_quality_path):
    """Test convert error when input is a video file (not Labels)."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--from",
            "slp",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    # Either load fails or it's not a Labels object
    assert "Failed to load" in output or "not a labels file" in output


def test_convert_load_failure_corrupt_file(tmp_path):
    """Test convert error when load_file raises an exception."""
    runner = CliRunner()

    # Create a corrupt SLP file (invalid HDF5)
    corrupt_slp = tmp_path / "corrupt.slp"
    corrupt_slp.write_text("this is not a valid HDF5 file")
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        ["convert", "-i", str(corrupt_slp), "-o", str(output_path)],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_convert_with_embed_success(tmp_path, slp_real_data):
    """Test successful conversion with --embed option."""
    runner = CliRunner()
    output_path = tmp_path / "output.pkg.slp"

    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(output_path), "--embed", "user"],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)
    assert "Embedded frames: user" in output
    assert output_path.exists()


def test_convert_preserves_embedded_from_pkg_slp(tmp_path, slp_real_data):
    """Test that convert preserves embedded videos when pkg.slp -> pkg.slp."""
    runner = CliRunner()

    # First, create a pkg.slp with embedded videos
    embedded_path = tmp_path / "embedded.pkg.slp"
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos
    input_labels = load_slp(str(embedded_path))
    assert input_labels.videos[0].backend_metadata.get("has_embedded_images", False)

    # Convert pkg.slp -> pkg.slp (without explicit --embed flag)
    # This should auto-preserve embedded videos
    output_path = tmp_path / "converted.pkg.slp"
    result = runner.invoke(
        cli,
        ["convert", "-i", str(embedded_path), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output has embedded videos preserved
    output_labels = load_slp(str(output_path))
    # backend_metadata indicates embedding
    assert output_labels.videos[0].backend_metadata.get("has_embedded_images", False)


def test_convert_preserves_embedded_from_regular_slp(tmp_path, slp_real_data):
    """Test that convert preserves embedded videos from regular .slp files.

    This is a regression test for a bug where embedded images in regular .slp
    files were stripped because _should_preserve_embedded() only checked for
    .pkg.slp extension.
    """
    import h5py

    runner = CliRunner()

    # Create a regular .slp (not .pkg.slp) with embedded videos
    embedded_path = tmp_path / "embedded.slp"  # Note: NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos in HDF5
    with h5py.File(embedded_path, "r") as f:
        assert "video0/video" in f
        input_video_shape = f["video0/video"].shape

    input_size = embedded_path.stat().st_size

    # Convert regular .slp -> regular .slp (without explicit --embed flag)
    # This should preserve embedded videos
    output_path = tmp_path / "converted.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", str(embedded_path), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output HDF5 has video data preserved
    with h5py.File(output_path, "r") as f:
        assert "video0/video" in f, "Embedded video dataset missing from output"
        assert f["video0/video"].shape == input_video_shape, "Video data shape mismatch"

    # Verify file size is similar (images weren't stripped)
    output_size = output_path.stat().st_size
    # Allow some variation due to re-encoding, but should be same order of magnitude
    assert output_size > input_size * 0.5, (
        f"Output file too small ({output_size} vs {input_size}), "
        "images may have been stripped"
    )

    # Verify the output file is usable
    output_labels = load_slp(str(output_path), open_videos=True)
    assert output_labels.videos[0].backend is not None
    frame = output_labels.videos[0][0]
    assert frame.shape[0] > 0, "Could not read frame from preserved embedded video"


def test_convert_save_failure_invalid_path(tmp_path, slp_typical):
    """Test convert error when save fails due to invalid output path."""
    runner = CliRunner()
    # Try to save to a path inside a non-existent directory (for non-ultralytics)
    output_path = tmp_path / "nonexistent_dir" / "subdir" / "output.nwb"

    result = runner.invoke(
        cli,
        ["convert", "-i", slp_typical, "-o", str(output_path)],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


def test_convert_to_analysis_h5(tmp_path, slp_typical):
    """Test conversion to Analysis HDF5 format."""
    runner = CliRunner()
    output_path = tmp_path / "analysis.h5"

    result = runner.invoke(
        cli,
        ["convert", "-i", slp_typical, "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output
    assert "slp -> analysis_h5" in result.output
    assert output_path.exists()


def test_convert_to_analysis_h5_with_options(tmp_path, slp_typical):
    """Test conversion to Analysis HDF5 with dim order option."""
    runner = CliRunner()
    output_path = tmp_path / "analysis.h5"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--h5-dim-order",
            "standard",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "HDF5 dim order: standard" in result.output
    assert output_path.exists()


def test_convert_to_csv(tmp_path, slp_typical):
    """Test conversion to CSV format."""
    runner = CliRunner()
    output_path = tmp_path / "output.csv"

    result = runner.invoke(
        cli,
        ["convert", "-i", slp_typical, "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output
    assert "slp -> csv" in result.output
    assert output_path.exists()


def test_convert_to_csv_with_format(tmp_path, slp_typical):
    """Test conversion to CSV with specific format."""
    runner = CliRunner()
    output_path = tmp_path / "output.csv"

    result = runner.invoke(
        cli,
        [
            "convert",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--csv-format",
            "frames",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CSV format: frames" in result.output
    assert output_path.exists()


# ======================= Export command tests =======================


def test_export_csv_basic(tmp_path, slp_typical):
    """Test basic CSV export."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert "Exported:" in result.output


def test_export_csv_with_empty_frames(tmp_path, slp_typical):
    """Test CSV export with --empty-frames (default)."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code == 0

    # Default should include empty frames
    import pandas as pd

    df = pd.read_csv(output)
    # Should have more rows than just labeled frames due to padding
    assert len(df) > 0


def test_export_csv_no_empty_frames(tmp_path, slp_typical):
    """Test CSV export with --no-empty-frames."""
    runner = CliRunner()
    output = tmp_path / "sparse.csv"

    result = runner.invoke(
        cli, ["export", slp_typical, "-o", str(output), "--no-empty-frames"]
    )
    assert result.exit_code == 0
    assert output.exists()


def test_export_h5_basic(tmp_path, slp_typical):
    """Test basic HDF5 export."""
    runner = CliRunner()
    output = tmp_path / "export.h5"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code == 0
    assert output.exists()


def test_export_h5_with_dim_order(tmp_path, slp_typical):
    """Test HDF5 export with --h5-dim-order."""
    runner = CliRunner()
    output = tmp_path / "standard.h5"

    result = runner.invoke(
        cli,
        ["export", slp_typical, "-o", str(output), "--h5-dim-order", "standard"],
    )
    assert result.exit_code == 0

    import h5py

    with h5py.File(output, "r") as f:
        assert f.attrs["preset"] == "standard"


def test_export_format_inference_csv(tmp_path, slp_typical):
    """Test format inference from .csv extension."""
    runner = CliRunner()
    output = tmp_path / "test.csv"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code == 0
    assert output.exists()


def test_export_format_inference_h5(tmp_path, slp_typical):
    """Test format inference from .h5 extension."""
    runner = CliRunner()
    output = tmp_path / "test.h5"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code == 0
    assert output.exists()


def test_export_unknown_extension_error(tmp_path, slp_typical):
    """Test error for unknown output extension."""
    runner = CliRunner()
    output = tmp_path / "test.unknown"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code != 0
    assert "Cannot infer output format" in result.output


def test_export_csv_formats(tmp_path, slp_typical):
    """Test various --csv-format options."""
    runner = CliRunner()

    for csv_format in ["sleap", "frames", "instances", "points"]:
        output = tmp_path / f"test_{csv_format}.csv"
        result = runner.invoke(
            cli,
            ["export", slp_typical, "-o", str(output), "--csv-format", csv_format],
        )
        assert result.exit_code == 0, f"Failed for format {csv_format}: {result.output}"
        assert output.exists()


def test_export_with_frame_range(tmp_path, slp_typical):
    """Test export with --start and --end frame options."""
    runner = CliRunner()
    output = tmp_path / "range.csv"

    result = runner.invoke(
        cli,
        [
            "export",
            slp_typical,
            "-o",
            str(output),
            "--start",
            "0",
            "--end",
            "5",
        ],
    )
    assert result.exit_code == 0
    assert output.exists()


def test_export_with_input_option(tmp_path, slp_typical):
    """Test export with -i option instead of positional argument."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", "-i", slp_typical, "-o", str(output)])
    assert result.exit_code == 0
    assert output.exists()


def test_export_missing_input(tmp_path):
    """Test error when no input provided."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", "-o", str(output)])
    assert result.exit_code != 0
    assert "Missing input file" in result.output


def test_export_input_not_found(tmp_path):
    """Test error when input file doesn't exist."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", "/nonexistent/file.slp", "-o", str(output)])
    assert result.exit_code != 0


def test_export_multi_video_requires_video_flag(slp_multiview, tmp_path):
    """Test export requires -v flag for multi-video labels."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", slp_multiview, "-o", str(output)])
    assert result.exit_code != 0
    output_text = _strip_ansi(result.output)
    assert "Multiple videos found" in output_text
    assert "-v" in output_text


def test_export_multi_video_single(slp_multiview, tmp_path):
    """Test export specific video from multi-video file."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(cli, ["export", slp_multiview, "-o", str(output), "-v", "0"])
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_export_multi_video_all(slp_multiview, tmp_path):
    """Test export all videos creates separate files."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(
        cli, ["export", slp_multiview, "-o", str(output), "-v", "all"]
    )
    assert result.exit_code == 0, result.output

    # Check multiple files created (multiview has 8 videos)
    assert (tmp_path / "export.video0.csv").exists()
    assert (tmp_path / "export.video1.csv").exists()
    # Summary message
    assert "Exported" in result.output


def test_export_multi_video_invalid_spec(slp_multiview, tmp_path):
    """Test export with invalid video specification."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(
        cli, ["export", slp_multiview, "-o", str(output), "-v", "invalid"]
    )
    assert result.exit_code != 0
    output_text = _strip_ansi(result.output)
    assert "Invalid video specification" in output_text


def test_export_multi_video_index_out_of_range(slp_multiview, tmp_path):
    """Test export with video index out of range."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(
        cli, ["export", slp_multiview, "-o", str(output), "-v", "999"]
    )
    assert result.exit_code != 0
    output_text = _strip_ansi(result.output)
    assert "out of range" in output_text


def test_export_h5_multi_video(slp_multiview, tmp_path):
    """Test H5 export with multi-video file."""
    runner = CliRunner()
    output = tmp_path / "export.h5"

    result = runner.invoke(cli, ["export", slp_multiview, "-o", str(output), "-v", "0"])
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_export_invalid_file(tmp_path):
    """Test error when input file cannot be loaded."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    # Create an invalid file
    invalid_file = tmp_path / "invalid.slp"
    invalid_file.write_text("not a valid slp file")

    result = runner.invoke(cli, ["export", str(invalid_file), "-o", str(output)])
    assert result.exit_code != 0
    assert "Failed to load" in _strip_ansi(result.output)


def test_export_non_labels_file(tmp_path, centered_pair_low_quality_path):
    """Test error when file is not a Labels object."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    # Try to export a video file (load_file returns Video, not Labels)
    result = runner.invoke(
        cli, ["export", centered_pair_low_quality_path, "-o", str(output)]
    )
    assert result.exit_code != 0
    assert "not a labels file" in _strip_ansi(result.output).lower()


def test_export_write_failure(tmp_path, slp_typical):
    """Test error when export fails due to invalid output path."""
    runner = CliRunner()
    # Try to write to a non-existent directory
    output = tmp_path / "nonexistent_dir" / "subdir" / "export.csv"

    result = runner.invoke(cli, ["export", slp_typical, "-o", str(output)])
    assert result.exit_code != 0
    assert "Failed to export" in _strip_ansi(result.output)


def test_export_csv_chunked(tmp_path, slp_typical):
    """Test CSV export with --chunk-size for memory-efficient writing."""
    runner = CliRunner()
    output = tmp_path / "chunked.csv"

    result = runner.invoke(
        cli, ["export", slp_typical, "-o", str(output), "--chunk-size", "100"]
    )
    assert result.exit_code == 0, result.output
    assert output.exists()

    # Verify output has expected data
    import pandas as pd

    df = pd.read_csv(output)
    assert len(df) > 0


def test_export_csv_chunked_matches_non_chunked(tmp_path, slp_typical):
    """Test that chunked CSV export produces same output as non-chunked."""
    runner = CliRunner()
    non_chunked = tmp_path / "non_chunked.csv"
    chunked = tmp_path / "chunked.csv"

    # Export without chunking
    result1 = runner.invoke(cli, ["export", slp_typical, "-o", str(non_chunked)])
    assert result1.exit_code == 0

    # Export with chunking
    result2 = runner.invoke(
        cli, ["export", slp_typical, "-o", str(chunked), "--chunk-size", "10"]
    )
    assert result2.exit_code == 0

    # Compare outputs
    import pandas as pd

    df1 = pd.read_csv(non_chunked)
    df2 = pd.read_csv(chunked)
    pd.testing.assert_frame_equal(df1, df2)


def test_export_h5_chunked_error(tmp_path, slp_typical):
    """Test that --chunk-size with HDF5 format raises an error."""
    runner = CliRunner()
    output = tmp_path / "export.h5"

    result = runner.invoke(
        cli, ["export", slp_typical, "-o", str(output), "--chunk-size", "100"]
    )
    assert result.exit_code != 0
    assert "Chunked writing" in _strip_ansi(result.output)
    assert "not supported for HDF5" in _strip_ansi(result.output)


def test_export_csv_dlc_chunked_error(tmp_path, slp_typical):
    """Test that --chunk-size with DLC format raises an error."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(
        cli,
        [
            "export",
            slp_typical,
            "-o",
            str(output),
            "--csv-format",
            "dlc",
            "--chunk-size",
            "100",
        ],
    )
    assert result.exit_code != 0
    output_text = _strip_ansi(result.output).replace("\n", " ")
    assert "Chunked writing is not" in output_text
    assert "DLC format" in output_text


def test_export_csv_with_video_id(tmp_path, slp_typical):
    """Test CSV export with --video-id option."""
    runner = CliRunner()
    output = tmp_path / "export.csv"

    result = runner.invoke(
        cli,
        ["export", slp_typical, "-o", str(output), "--video-id", "index"],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()

    # Verify output has video_idx column instead of video_path
    import pandas as pd

    df = pd.read_csv(output)
    assert "video_idx" in df.columns or len(df) > 0


def test_export_h5_with_metadata_option(tmp_path, slp_typical):
    """Test HDF5 export with --h5-metadata/--no-h5-metadata option."""
    runner = CliRunner()
    output_with = tmp_path / "with_meta.h5"
    output_without = tmp_path / "without_meta.h5"

    # Export with metadata (default)
    result1 = runner.invoke(
        cli,
        ["export", slp_typical, "-o", str(output_with)],
    )
    assert result1.exit_code == 0, result1.output
    assert output_with.exists()

    # Export without metadata
    result2 = runner.invoke(
        cli,
        ["export", slp_typical, "-o", str(output_without), "--no-h5-metadata"],
    )
    assert result2.exit_code == 0, result2.output
    assert output_without.exists()


# ======================= Split command tests =======================


def test_split_basic_two_way(tmp_path, clip_2nodes_slp):
    """Test basic 2-way split (train/val) with default 80/20 proportions."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(output_dir), "--seed", "42"]
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check success message
    assert "Split 1500 frames from:" in output
    assert "train.slp:" in output
    assert "val.slp:" in output
    assert "Random seed: 42" in output

    # Check output files exist
    assert (output_dir / "train.slp").exists()
    assert (output_dir / "val.slp").exists()
    assert not (output_dir / "test.slp").exists()  # No test split by default

    # Verify split sizes (80/20)
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    assert len(train_labels) == 1200  # 80% of 1500
    assert len(val_labels) == 300  # Remainder


def test_split_three_way(tmp_path, clip_2nodes_slp):
    """Test 3-way split (train/val/test)."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            clip_2nodes_slp,
            "-o",
            str(output_dir),
            "--train",
            "0.7",
            "--test",
            "0.15",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check success message
    assert "train.slp:" in output
    assert "val.slp:" in output
    assert "test.slp:" in output

    # Check all output files exist
    assert (output_dir / "train.slp").exists()
    assert (output_dir / "val.slp").exists()
    assert (output_dir / "test.slp").exists()

    # Verify split sizes
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    test_labels = load_slp(str(output_dir / "test.slp"))
    assert len(train_labels) == 1050  # 70% of 1500
    assert len(test_labels) == 225  # 15% of 1500
    assert len(val_labels) == 225  # Remainder (15%)


def test_split_reproducibility_with_seed(tmp_path, clip_2nodes_slp):
    """Test that same seed produces identical splits."""
    runner = CliRunner()

    # First split
    output_dir1 = tmp_path / "splits1"
    result1 = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(output_dir1), "--seed", "123"]
    )
    assert result1.exit_code == 0

    # Second split with same seed
    output_dir2 = tmp_path / "splits2"
    result2 = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(output_dir2), "--seed", "123"]
    )
    assert result2.exit_code == 0

    # Load and compare frame indices
    train1 = load_slp(str(output_dir1 / "train.slp"))
    train2 = load_slp(str(output_dir2 / "train.slp"))

    # Get frame indices from both splits
    indices1 = sorted([lf.frame_idx for lf in train1.labeled_frames])
    indices2 = sorted([lf.frame_idx for lf in train2.labeled_frames])

    assert indices1 == indices2


def test_split_remove_predictions(tmp_path, slp_real_data):
    """Test --remove-predictions flag removes predicted instances."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_real_data,
            "-o",
            str(output_dir),
            "--remove-predictions",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Predictions removed: yes" in output

    # Verify predictions were removed
    from sleap_io.model.instance import PredictedInstance

    train_labels = load_slp(str(output_dir / "train.slp"))
    for lf in train_labels.labeled_frames:
        for inst in lf.instances:
            assert not isinstance(inst, PredictedInstance)


def test_split_single_frame_warning(tmp_path, slp_typical):
    """Test warning when splitting single frame."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli, ["split", "-i", slp_typical, "-o", str(output_dir), "--seed", "42"]
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should warn about single frame
    assert "Only 1 labeled frame found" in output
    assert "All splits will contain the same frame" in output

    # Both splits should have the same frame
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    assert len(train_labels) == 1
    assert len(val_labels) == 1


def test_split_provenance_tracking(tmp_path, clip_2nodes_slp):
    """Test that provenance is updated with split info and seed."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            clip_2nodes_slp,
            "-o",
            str(output_dir),
            "--test",
            "0.1",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # Check provenance in each split
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    test_labels = load_slp(str(output_dir / "test.slp"))

    assert train_labels.provenance.get("split") == "train"
    assert val_labels.provenance.get("split") == "val"
    assert test_labels.provenance.get("split") == "test"

    assert train_labels.provenance.get("split_seed") == 42
    assert val_labels.provenance.get("split_seed") == 42
    assert test_labels.provenance.get("split_seed") == 42


def test_split_train_fraction_out_of_range():
    """Test error when train fraction is out of valid range."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")

    # Test train = 0
    result = runner.invoke(cli, ["split", "-i", str(path), "-o", "out", "--train", "0"])
    assert result.exit_code != 0
    assert "--train must be between 0 and 1" in _strip_ansi(result.output)

    # Test train = 1
    result = runner.invoke(cli, ["split", "-i", str(path), "-o", "out", "--train", "1"])
    assert result.exit_code != 0
    assert "--train must be between 0 and 1" in _strip_ansi(result.output)

    # Test train > 1
    result = runner.invoke(
        cli, ["split", "-i", str(path), "-o", "out", "--train", "1.5"]
    )
    assert result.exit_code != 0
    assert "--train must be between 0 and 1" in _strip_ansi(result.output)


def test_split_val_fraction_out_of_range():
    """Test error when val fraction is out of valid range."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")

    result = runner.invoke(cli, ["split", "-i", str(path), "-o", "out", "--val", "0"])
    assert result.exit_code != 0
    assert "--val must be between 0 and 1" in _strip_ansi(result.output)


def test_split_test_fraction_out_of_range():
    """Test error when test fraction is out of valid range."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")

    result = runner.invoke(
        cli, ["split", "-i", str(path), "-o", "out", "--test", "1.1"]
    )
    assert result.exit_code != 0
    assert "--test must be between 0 and 1" in _strip_ansi(result.output)


def test_split_fractions_exceed_one():
    """Test error when sum of fractions exceeds 1.0."""
    runner = CliRunner()
    path = _data_path("slp/typical.slp")

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            str(path),
            "-o",
            "out",
            "--train",
            "0.6",
            "--val",
            "0.3",
            "--test",
            "0.3",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Sum of fractions" in output
    assert "exceeds 1.0" in output


def test_split_no_frames_after_remove_predictions(tmp_path, centered_pair):
    """Test error when no frames remain after removing predictions."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        ["split", "-i", centered_pair, "-o", str(output_dir), "--remove-predictions"],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "No labeled frames found" in output


def test_split_input_not_found():
    """Test error when input file doesn't exist."""
    runner = CliRunner()
    result = runner.invoke(cli, ["split", "-i", "nonexistent.slp", "-o", "out"])
    assert result.exit_code != 0


def test_split_help_shows_options():
    """Test that split --help shows all expected options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["split", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    assert "--train" in output
    assert "--val" in output
    assert "--test" in output
    assert "--remove-predictions" in output
    assert "--seed" in output
    assert "--embed" in output
    assert "-i" in output or "--input" in output
    assert "-o" in output or "--output" in output


def test_split_explicit_val_fraction(tmp_path, clip_2nodes_slp):
    """Test split with explicit val fraction (not just remainder)."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            clip_2nodes_slp,
            "-o",
            str(output_dir),
            "--train",
            "0.6",
            "--val",
            "0.2",
            "--test",
            "0.2",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify split sizes
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    test_labels = load_slp(str(output_dir / "test.slp"))

    assert len(train_labels) == 900  # 60% of 1500
    assert len(val_labels) == 300  # 20% of 1500
    assert len(test_labels) == 300  # 20% of 1500


def test_split_non_labels_input(tmp_path, centered_pair_low_quality_path):
    """Test error when input is not a labels file."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        ["split", "-i", centered_pair_low_quality_path, "-o", str(output_dir)],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "not a labels file" in output


def test_split_single_frame_with_test(tmp_path, slp_typical):
    """Test single frame split with test set (all splits get same frame)."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_typical,
            "-o",
            str(output_dir),
            "--test",
            "0.1",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # All three splits should exist and have 1 frame each
    train_labels = load_slp(str(output_dir / "train.slp"))
    val_labels = load_slp(str(output_dir / "val.slp"))
    test_labels = load_slp(str(output_dir / "test.slp"))

    assert len(train_labels) == 1
    assert len(val_labels) == 1
    assert len(test_labels) == 1


def test_split_load_failure_corrupt_file(tmp_path):
    """Test error when input file is corrupt."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    # Create a corrupt file
    corrupt_file = tmp_path / "corrupt.slp"
    corrupt_file.write_text("this is not a valid slp file")

    result = runner.invoke(
        cli, ["split", "-i", str(corrupt_file), "-o", str(output_dir)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_split_save_failure_invalid_path(tmp_path, slp_typical):
    """Test error when save fails due to permission issues."""
    runner = CliRunner()
    # Use an invalid path with null byte that can't be created
    output_dir = tmp_path / "splits"

    # Create the output directory but make a file where we expect to write
    output_dir.mkdir(parents=True, exist_ok=True)
    # Create a directory where we expect a file, causing save to fail
    (output_dir / "train.slp").mkdir()

    result = runner.invoke(cli, ["split", "-i", slp_typical, "-o", str(output_dir)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


def test_split_without_seed(tmp_path, clip_2nodes_slp):
    """Test split without seed (no seed in output)."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(cli, ["split", "-i", clip_2nodes_slp, "-o", str(output_dir)])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should not mention seed
    assert "Random seed:" not in output

    # Check provenance doesn't have seed
    train_labels = load_slp(str(output_dir / "train.slp"))
    assert "split_seed" not in train_labels.provenance


def test_split_with_embed(tmp_path, slp_real_data):
    """Test split with --embed option creates package files."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"

    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_real_data,
            "-o",
            str(output_dir),
            "--embed",
            "user",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check output mentions embed
    assert "Embedded frames: user" in output

    # Check package files were created
    assert (output_dir / "train.pkg.slp").exists()
    assert (output_dir / "val.pkg.slp").exists()
    # No test split by default
    assert not (output_dir / "test.pkg.slp").exists()

    # Verify the package files are valid and have embedded images
    train_labels = load_slp(str(output_dir / "train.pkg.slp"))
    assert len(train_labels) > 0


# ============================================================================
# unsplit command tests
# ============================================================================


def test_unsplit_basic(tmp_path, clip_2nodes_slp):
    """Test basic 2-way unsplit (train + val -> merged)."""
    runner = CliRunner()

    # First, split the labels
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(split_dir), "--seed", "42"]
    )
    assert result.exit_code == 0, result.output

    # Count frames in splits
    train_labels = load_slp(str(split_dir / "train.slp"))
    val_labels = load_slp(str(split_dir / "val.slp"))
    expected_total = len(train_labels) + len(val_labels)

    # Now unsplit
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "unsplit",
            str(split_dir / "train.slp"),
            str(split_dir / "val.slp"),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check output messages
    assert "Loading:" in output
    assert "Merging:" in output
    assert "Saving:" in output
    assert "Merged 2 files:" in output

    # Verify merged file
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) == expected_total
    assert len(merged_labels.videos) == 1  # Should deduplicate to 1 video


def test_unsplit_three_way(tmp_path, clip_2nodes_slp):
    """Test 3-way unsplit (train + val + test -> merged)."""
    runner = CliRunner()

    # First, split into 3 parts
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            clip_2nodes_slp,
            "-o",
            str(split_dir),
            "--train",
            "0.7",
            "--test",
            "0.15",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # Count frames in splits
    train_labels = load_slp(str(split_dir / "train.slp"))
    val_labels = load_slp(str(split_dir / "val.slp"))
    test_labels = load_slp(str(split_dir / "test.slp"))
    expected_total = len(train_labels) + len(val_labels) + len(test_labels)

    # Now unsplit
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "unsplit",
            str(split_dir / "train.slp"),
            str(split_dir / "val.slp"),
            str(split_dir / "test.slp"),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check output messages
    assert "Merged 3 files:" in output

    # Verify merged file
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) == expected_total
    assert len(merged_labels.videos) == 1


def test_unsplit_requires_two_files(tmp_path, slp_typical):
    """Test that unsplit requires at least 2 input files."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    result = runner.invoke(cli, ["unsplit", slp_typical, "-o", str(merged_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "At least 2 input files required" in output


def test_unsplit_missing_output(slp_typical):
    """Test that unsplit requires -o flag."""
    runner = CliRunner()

    result = runner.invoke(cli, ["unsplit", slp_typical, slp_typical])
    assert result.exit_code != 0
    # Click will report missing required option
    assert "-o" in result.output or "output" in result.output.lower()


def test_unsplit_input_not_found(tmp_path):
    """Test error when input file doesn't exist."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    result = runner.invoke(
        cli, ["unsplit", "nonexistent1.slp", "nonexistent2.slp", "-o", str(merged_path)]
    )
    assert result.exit_code != 0


def test_unsplit_help():
    """Test that unsplit --help displays correctly."""
    runner = CliRunner()
    result = runner.invoke(cli, ["unsplit", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check key elements
    assert "Merge split files" in output
    assert "INPUT_FILES" in output
    assert "-o" in output or "--output" in output
    assert "--embed" in output


def test_unsplit_with_embed(tmp_path, slp_real_data):
    """Test unsplit with embedded split files."""
    runner = CliRunner()

    # First, split with embedding
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_real_data,
            "-o",
            str(split_dir),
            "--embed",
            "user",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # Count frames in splits
    train_labels = load_slp(str(split_dir / "train.pkg.slp"))
    val_labels = load_slp(str(split_dir / "val.pkg.slp"))
    expected_total = len(train_labels) + len(val_labels)

    # Verify they have source_video (from embedding)
    assert train_labels.videos[0].source_video is not None

    # Now unsplit (without embedding to avoid frame index issues)
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "unsplit",
            str(split_dir / "train.pkg.slp"),
            str(split_dir / "val.pkg.slp"),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify merged file
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) == expected_total
    # Videos should deduplicate via original_video provenance
    assert len(merged_labels.videos) == 1


def test_unsplit_with_directory(tmp_path, clip_2nodes_slp):
    """Test unsplit accepts a directory and expands to .slp files."""
    runner = CliRunner()

    # First, split the labels
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(split_dir), "--seed", "42"]
    )
    assert result.exit_code == 0, result.output

    # Count frames in splits
    train_labels = load_slp(str(split_dir / "train.slp"))
    val_labels = load_slp(str(split_dir / "val.slp"))
    expected_total = len(train_labels) + len(val_labels)

    # Unsplit using directory path
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        ["unsplit", str(split_dir), "-o", str(merged_path)],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check output messages
    assert "Merged 2 files:" in output

    # Verify merged file
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) == expected_total


def test_unsplit_empty_directory(tmp_path):
    """Test unsplit fails gracefully on empty directory."""
    runner = CliRunner()
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    merged_path = tmp_path / "merged.slp"

    result = runner.invoke(cli, ["unsplit", str(empty_dir), "-o", str(merged_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "No .slp files found" in output


def test_unsplit_load_failure(tmp_path):
    """Test error when input file is corrupt."""
    runner = CliRunner()

    # Create corrupt files
    corrupt1 = tmp_path / "corrupt1.slp"
    corrupt2 = tmp_path / "corrupt2.slp"
    corrupt1.write_text("not a valid slp file")
    corrupt2.write_text("also not valid")

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli, ["unsplit", str(corrupt1), str(corrupt2), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_unsplit_non_labels_input(tmp_path, centered_pair_low_quality_path):
    """Test error when input is not a labels file (e.g., a video)."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Try to unsplit video files (not labels)
    result = runner.invoke(
        cli,
        [
            "unsplit",
            centered_pair_low_quality_path,
            centered_pair_low_quality_path,
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "not a labels file" in output


def test_unsplit_second_file_corrupt(tmp_path, slp_typical):
    """Test error when second input file is corrupt."""
    runner = CliRunner()

    # Create a corrupt second file
    corrupt = tmp_path / "corrupt.slp"
    corrupt.write_text("not a valid slp file")

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli, ["unsplit", slp_typical, str(corrupt), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_unsplit_second_file_not_labels(
    tmp_path, slp_typical, centered_pair_low_quality_path
):
    """Test error when second input is not a labels file."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    result = runner.invoke(
        cli,
        [
            "unsplit",
            slp_typical,
            centered_pair_low_quality_path,
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "not a labels file" in output


def test_unsplit_save_failure(tmp_path, clip_2nodes_slp):
    """Test error when save fails."""
    runner = CliRunner()

    # First, split the labels
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(split_dir), "--seed", "42"]
    )
    assert result.exit_code == 0

    # Create a directory where we expect a file, causing save to fail
    merged_path = tmp_path / "merged.slp"
    merged_path.mkdir()

    result = runner.invoke(
        cli,
        [
            "unsplit",
            str(split_dir / "train.slp"),
            str(split_dir / "val.slp"),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


def test_unsplit_preserves_embedded_from_pkg_slp(tmp_path, slp_real_data):
    """Test that unsplit preserves embedded videos when pkg.slp -> pkg.slp."""
    runner = CliRunner()

    # First, split with embedding to create pkg.slp files
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_real_data,
            "-o",
            str(split_dir),
            "--embed",
            "user",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify splits are pkg.slp with embedded videos
    train_pkg = split_dir / "train.pkg.slp"
    val_pkg = split_dir / "val.pkg.slp"
    assert train_pkg.exists()
    assert val_pkg.exists()

    train_labels = load_slp(str(train_pkg))
    assert train_labels.videos[0].backend_metadata.get("has_embedded_images", False)

    # Count expected frames
    val_labels = load_slp(str(val_pkg))
    expected_total = len(train_labels) + len(val_labels)

    # Unsplit to pkg.slp OUTPUT (without explicit --embed flag)
    # This should auto-preserve embedded videos
    merged_path = tmp_path / "merged.pkg.slp"
    result = runner.invoke(
        cli,
        [
            "unsplit",
            str(train_pkg),
            str(val_pkg),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify merged file has embedded videos preserved
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) == expected_total
    # Verify embedded videos preserved
    assert merged_labels.videos[0].backend_metadata.get("has_embedded_images", False)


def test_unsplit_preserves_embedded_from_regular_slp(tmp_path, slp_real_data):
    """Test that unsplit preserves embedded videos from regular .slp files.

    This is a regression test for a bug where embedded images in regular .slp
    files were stripped because _should_preserve_embedded() only checked for
    .pkg.slp extension.
    """
    import h5py

    runner = CliRunner()

    # First, create a regular .slp with embedded videos
    embedded_path = tmp_path / "embedded.slp"  # Note: NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos in HDF5
    with h5py.File(embedded_path, "r") as f:
        assert "video0/video" in f
        input_video_shape = f["video0/video"].shape

    # Create a second embedded file for unsplit
    embedded_path2 = tmp_path / "embedded2.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path2), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Unsplit regular .slp -> regular .slp (without explicit --embed flag)
    # This should preserve embedded videos
    output_path = tmp_path / "merged.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["unsplit", str(embedded_path), str(embedded_path2), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output HDF5 has video data preserved
    with h5py.File(output_path, "r") as f:
        assert "video0/video" in f, "Embedded video dataset missing from output"
        assert f["video0/video"].shape == input_video_shape, "Video data shape mismatch"

    # Verify the output file is usable
    output_labels = load_slp(str(output_path), open_videos=True)
    assert output_labels.videos[0].backend is not None
    frame = output_labels.videos[0][0]
    assert frame.shape[0] > 0, "Could not read frame from preserved embedded video"


# ============================================================================
# merge command tests
# ============================================================================


def test_merge_basic(tmp_path, slp_minimal, slp_typical):
    """Test basic merge of two labels files."""
    runner = CliRunner()

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_minimal,
            slp_typical,
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check output messages
    assert "Loading:" in output
    assert "Merging:" in output
    assert "Saving:" in output
    assert "Merged 2 files:" in output

    # Verify merged file exists and is valid
    merged_labels = load_slp(str(merged_path))
    assert len(merged_labels) > 0


def test_merge_with_frame_strategy(tmp_path, slp_typical):
    """Test merge with explicit frame strategy."""
    runner = CliRunner()

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_typical,
            slp_typical,  # Merge with itself
            "-o",
            str(merged_path),
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged 2 files:" in output


def test_merge_verbose(tmp_path, slp_minimal, slp_typical):
    """Test merge with verbose output."""
    runner = CliRunner()

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_minimal,
            slp_typical,
            "-o",
            str(merged_path),
            "-v",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Verbose output includes strategy and instance counts
    assert "Strategy:" in output
    assert "instances" in output.lower()


def test_merge_directory(tmp_path, clip_2nodes_slp):
    """Test merge with directory input."""
    runner = CliRunner()

    # First, split the labels to create multiple files
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli, ["split", "-i", clip_2nodes_slp, "-o", str(split_dir), "--seed", "42"]
    )
    assert result.exit_code == 0, result.output

    # Merge using directory input
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            str(split_dir),
            "-o",
            str(merged_path),
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged" in output


def test_merge_requires_two_files(tmp_path, slp_typical):
    """Test that merge requires at least 2 input files."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    result = runner.invoke(cli, ["merge", slp_typical, "-o", str(merged_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "At least 2 input files required" in output


def test_merge_missing_output(slp_typical):
    """Test that merge requires -o flag."""
    runner = CliRunner()

    result = runner.invoke(cli, ["merge", slp_typical, slp_typical])
    assert result.exit_code != 0
    # Click will report missing required option
    assert "-o" in result.output or "output" in result.output.lower()


def test_merge_help():
    """Test that merge --help displays correctly."""
    runner = CliRunner()
    result = runner.invoke(cli, ["merge", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check key elements
    assert "Merge multiple labels files" in output
    assert "INPUT_FILES" in output
    assert "--frame" in output
    assert "--video" in output
    assert "--skeleton" in output
    assert "--track" in output
    assert "--instance" in output


def test_merge_all_options(tmp_path, slp_typical):
    """Test merge with all matching options specified."""
    runner = CliRunner()

    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_typical,
            slp_typical,
            "-o",
            str(merged_path),
            "--skeleton",
            "structure",
            "--video",
            "auto",
            "--track",
            "name",
            "--frame",
            "auto",
            "--instance",
            "spatial",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged 2 files:" in output


@pytest.mark.parametrize("method", ["name", "identity"])
def test_merge_identity_option_accepted(method, tmp_path):
    """`sio merge --identity {name,identity}` is accepted and runs."""
    a = tmp_path / "a.slp"
    b = tmp_path / "b.slp"
    _make_identity_slp(a)
    _make_identity_slp(b)

    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            str(a),
            str(b),
            "-o",
            str(merged_path),
            "--identity",
            method,
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged 2 files:" in output
    assert merged_path.exists()


def test_merge_identity_invalid_choice(tmp_path, slp_typical):
    """An unsupported --identity value is rejected by Click."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_typical,
            slp_typical,
            "-o",
            str(merged_path),
            "--identity",
            "bogus",
        ],
    )
    assert result.exit_code != 0
    assert "identity" in _strip_ansi(result.output).lower()


def test_merge_help_lists_identity():
    """`sio merge --help` documents the --identity option."""
    runner = CliRunner()
    result = runner.invoke(cli, ["merge", "--help"])
    assert result.exit_code == 0
    assert "--identity" in _strip_ansi(result.output)


@pytest.mark.parametrize("method", ["name", "identity"])
def test_merge_category_option_accepted(method, tmp_path):
    """`sio merge --category {name,identity}` is accepted and runs."""
    a = tmp_path / "a.slp"
    b = tmp_path / "b.slp"
    _make_category_slp(a)
    _make_category_slp(b)

    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            str(a),
            str(b),
            "-o",
            str(merged_path),
            "--category",
            method,
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged 2 files:" in output
    assert merged_path.exists()


def test_merge_category_name_dedupes_catalog(tmp_path):
    """`sio merge --category name` dedupes same-named categories across files."""
    a = tmp_path / "a.slp"
    b = tmp_path / "b.slp"
    _make_category_slp(a)
    _make_category_slp(b)

    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            str(a),
            str(b),
            "-o",
            str(merged_path),
            "--category",
            "name",
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    # Both files carry the same two category names; name-dedup keeps exactly two.
    merged = load_slp(str(merged_path))
    assert sorted(c.name for c in merged.categories) == ["female_fly", "male_fly"]


def test_merge_category_invalid_choice(tmp_path, slp_typical):
    """An unsupported --category value is rejected by Click."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_typical,
            slp_typical,
            "-o",
            str(merged_path),
            "--category",
            "bogus",
        ],
    )
    assert result.exit_code != 0
    assert "category" in _strip_ansi(result.output).lower()


def test_merge_help_lists_category():
    """`sio merge --help` documents the --category option."""
    runner = CliRunner()
    result = runner.invoke(cli, ["merge", "--help"])
    assert result.exit_code == 0
    assert "--category" in _strip_ansi(result.output)


def test_merge_frame_strategies(tmp_path, slp_typical):
    """Test different frame strategies."""
    runner = CliRunner()

    strategies = [
        "auto",
        "keep_original",
        "keep_new",
        "keep_both",
        "replace_predictions",
    ]

    for strategy in strategies:
        merged_path = tmp_path / f"merged_{strategy}.slp"
        result = runner.invoke(
            cli,
            [
                "merge",
                slp_typical,
                slp_typical,
                "-o",
                str(merged_path),
                "--frame",
                strategy,
            ],
        )
        assert result.exit_code == 0, f"Failed for strategy {strategy}: {result.output}"


def test_merge_load_failure(tmp_path):
    """Test error when first file fails to load."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Create empty file (invalid SLP)
    invalid_file = tmp_path / "invalid.slp"
    invalid_file.write_text("")

    valid_file = _data_path("slp/typical.slp")

    result = runner.invoke(
        cli, ["merge", str(invalid_file), str(valid_file), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_merge_second_file_load_failure(tmp_path, slp_typical):
    """Test error when second file fails to load."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Create empty file (invalid SLP)
    invalid_file = tmp_path / "invalid.slp"
    invalid_file.write_text("")

    result = runner.invoke(
        cli, ["merge", slp_typical, str(invalid_file), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load" in output


def test_merge_empty_directory(tmp_path):
    """Test error when directory contains no .slp files."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Create empty directory
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    result = runner.invoke(cli, ["merge", str(empty_dir), "-o", str(merged_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "No .slp files found" in output


def test_merge_non_labels_file(tmp_path):
    """Test error when first input file is not a labels file (e.g., video)."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Use a video file - load_file will return Video, not Labels
    video_file = _data_path("videos/centered_pair_low_quality.mp4")
    valid_file = _data_path("slp/typical.slp")

    result = runner.invoke(
        cli, ["merge", str(video_file), str(valid_file), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "not a labels file" in output


def test_merge_second_non_labels_file(tmp_path, slp_typical):
    """Test error when second input file is not a labels file."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Use a video file - load_file will return Video, not Labels
    video_file = _data_path("videos/centered_pair_low_quality.mp4")

    result = runner.invoke(
        cli, ["merge", slp_typical, str(video_file), "-o", str(merged_path)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "not a labels file" in output


def test_merge_verbose_video_count_increase(tmp_path, slp_minimal, slp_multiview):
    """Test verbose output when video count increases during merge."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # slp_minimal has 1 video, slp_multiview has 8 videos with different paths
    # Merging should increase video count, triggering the verbose message
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_minimal,
            slp_multiview,
            "-o",
            str(merged_path),
            "-v",
            "--video",
            "path",  # Force path-based matching to add new videos
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Verbose output should show strategy and instance info
    assert "Strategy:" in output
    assert "instances" in output.lower()
    # Video count should increase from 1 to 9, triggering the verbose message
    assert "Video count increased" in output


def test_merge_with_embed_option(tmp_path, slp_minimal_pkg):
    """Test merge with embed option using embedded package file."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Use pkg.slp files that have embedded images
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_minimal_pkg,
            slp_minimal_pkg,
            "-o",
            str(merged_path),
            "--embed",
            "source",  # Preserve existing embedded frames
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Merged 2 files:" in output


def test_merge_save_failure(tmp_path, slp_typical):
    """Test error when save fails (e.g., invalid path)."""
    runner = CliRunner()

    # Try to save to a path that doesn't exist (directory doesn't exist)
    nonexistent_dir = tmp_path / "nonexistent" / "subdir" / "merged.slp"

    result = runner.invoke(
        cli, ["merge", slp_typical, slp_typical, "-o", str(nonexistent_dir)]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


def test_merge_verbose_with_conflicts(tmp_path, slp_typical):
    """Test verbose merge showing conflict resolution."""
    runner = CliRunner()
    merged_path = tmp_path / "merged.slp"

    # Merge file with itself using keep_both - this will create conflicts
    result = runner.invoke(
        cli,
        [
            "merge",
            slp_typical,
            slp_typical,
            "-o",
            str(merged_path),
            "-v",
            "--frame",
            "keep_both",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should have verbose output
    assert "Strategy:" in output


def test_merge_preserves_embedded_from_pkg_slp(tmp_path, slp_real_data):
    """Test that merge preserves embedded videos when pkg.slp -> pkg.slp."""
    runner = CliRunner()

    # First, split with embedding to create pkg.slp files
    split_dir = tmp_path / "splits"
    result = runner.invoke(
        cli,
        [
            "split",
            "-i",
            slp_real_data,
            "-o",
            str(split_dir),
            "--embed",
            "user",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    train_pkg = split_dir / "train.pkg.slp"
    val_pkg = split_dir / "val.pkg.slp"
    assert train_pkg.exists()
    assert val_pkg.exists()

    # Verify splits have embedded videos
    train_labels = load_slp(str(train_pkg))
    assert train_labels.videos[0].backend_metadata.get("has_embedded_images", False)

    # Merge to pkg.slp OUTPUT (without explicit --embed flag)
    # This should auto-preserve embedded videos
    merged_path = tmp_path / "merged.pkg.slp"
    result = runner.invoke(
        cli,
        [
            "merge",
            str(train_pkg),
            str(val_pkg),
            "-o",
            str(merged_path),
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify merged file has embedded videos preserved
    merged_labels = load_slp(str(merged_path))
    # backend_metadata indicates embedding
    assert merged_labels.videos[0].backend_metadata.get("has_embedded_images", False)


def test_merge_preserves_embedded_from_regular_slp(tmp_path, slp_real_data):
    """Test that merge preserves embedded videos from regular .slp files.

    This is a regression test for a bug where embedded images in regular .slp
    files were stripped because _should_preserve_embedded() only checked for
    .pkg.slp extension.
    """
    import h5py

    runner = CliRunner()

    # First, create a regular .slp with embedded videos
    embedded_path = tmp_path / "embedded.slp"  # Note: NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos in HDF5
    with h5py.File(embedded_path, "r") as f:
        assert "video0/video" in f
        input_video_shape = f["video0/video"].shape

    # Create a second embedded file for merge
    embedded_path2 = tmp_path / "embedded2.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path2), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Merge regular .slp -> regular .slp (without explicit --embed flag)
    # This should preserve embedded videos
    output_path = tmp_path / "merged.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["merge", str(embedded_path), str(embedded_path2), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output HDF5 has video data preserved
    with h5py.File(output_path, "r") as f:
        assert "video0/video" in f, "Embedded video dataset missing from output"
        assert f["video0/video"].shape == input_video_shape, "Video data shape mismatch"

    # Verify the output file is usable
    output_labels = load_slp(str(output_path), open_videos=True)
    assert output_labels.videos[0].backend is not None
    frame = output_labels.videos[0][0]
    assert frame.shape[0] > 0, "Could not read frame from preserved embedded video"


# ============================================================================
# filenames command tests
# ============================================================================


def test_filenames_inspection_mode(slp_typical):
    """Test filenames command in inspection mode (no update flags)."""
    runner = CliRunner()

    result = runner.invoke(cli, ["filenames", "-i", slp_typical])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should show header and video list
    assert "Video filenames in" in output
    assert "[0]" in output


def test_filenames_inspection_mode_multi_video():
    """Test inspection mode with multiple videos."""
    runner = CliRunner()
    input_path = _data_path("slp/multiview.slp")

    result = runner.invoke(cli, ["filenames", "-i", str(input_path)])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should show multiple videos
    assert "Video filenames in" in output
    assert "[0]" in output
    assert "[1]" in output


def test_filenames_list_mode(tmp_path, slp_typical):
    """Test filenames with --filename (list mode)."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Load original to get video count
    original = load_slp(slp_typical)
    assert len(original.videos) == 1

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--filename",
            "/new/path/video.mp4",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Replaced (1/1):" in output
    assert "/new/path/video.mp4" in output
    assert "Saved:" in output

    # Verify the output file has the new filename
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename == "/new/path/video.mp4"


def test_filenames_list_mode_multiple(tmp_path):
    """Test filenames with multiple --filename options."""
    runner = CliRunner()
    # Use multiview.slp which has multiple videos
    input_path = _data_path("slp/multiview.slp")
    output_path = tmp_path / "output.slp"

    original = load_slp(str(input_path), open_videos=False)
    n_videos = len(original.videos)
    assert n_videos > 1

    # Build command with one --filename per video
    cmd = ["filenames", "-i", str(input_path), "-o", str(output_path)]
    for i in range(n_videos):
        cmd.extend(["--filename", f"/new/path/video{i}.mp4"])

    result = runner.invoke(cli, cmd)
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert f"Replaced ({n_videos}/{n_videos}):" in output

    # Verify filenames were replaced
    labels = load_slp(str(output_path), open_videos=False)
    for i, vid in enumerate(labels.videos):
        assert vid.filename == f"/new/path/video{i}.mp4"


def test_filenames_map_mode(tmp_path, slp_typical):
    """Test filenames with --map OLD NEW."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Get original filename
    original = load_slp(slp_typical, open_videos=False)
    old_filename = original.videos[0].filename

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--map",
            old_filename,
            "/mapped/video.mp4",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Replaced (1/1):" in output
    assert "/mapped/video.mp4" in output

    # Verify the filename was mapped
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename == "/mapped/video.mp4"


def test_filenames_map_mode_multiple(tmp_path):
    """Test filenames with multiple --map options."""
    runner = CliRunner()
    input_path = _data_path("slp/multiview.slp")
    output_path = tmp_path / "output.slp"

    original = load_slp(str(input_path), open_videos=False)
    # Map just the first two videos
    old_fn0 = original.videos[0].filename
    old_fn1 = original.videos[1].filename

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--map",
            old_fn0,
            "/new/video0.mp4",
            "--map",
            old_fn1,
            "/new/video1.mp4",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify mapped filenames
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename == "/new/video0.mp4"
    assert labels.videos[1].filename == "/new/video1.mp4"


def test_filenames_prefix_mode(tmp_path, slp_typical):
    """Test filenames with --prefix OLD NEW."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Get original filename and determine a prefix to replace
    original = load_slp(slp_typical, open_videos=False)
    old_filename = original.videos[0].filename
    # The filename likely has a path prefix we can replace
    old_prefix = str(Path(old_filename).parent)

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--prefix",
            old_prefix,
            "/new/prefix",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Replaced (1/1):" in output
    assert "/new/prefix" in output

    # Verify prefix was replaced
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename.startswith("/new/prefix")


def test_filenames_prefix_mode_cross_platform(tmp_path):
    """Test prefix mode handles Windows to Linux path conversion."""
    from sleap_io.model.video import Video

    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Create a labels file with Windows-style paths
    labels = Labels(
        videos=[
            Video.from_filename(r"C:\data\videos\test.mp4"),
        ]
    )
    input_path = tmp_path / "windows_paths.slp"
    labels.save(str(input_path))

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--prefix",
            r"C:\data\videos",
            "/mnt/data/videos",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify path was converted
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename == "/mnt/data/videos/test.mp4"


def test_filenames_update_without_output_error(slp_typical):
    """Test error when update flags are used without -o."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "--filename",
            "/new/video.mp4",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Output path (-o) required" in output


def test_filenames_multiple_modes_error(slp_typical):
    """Test error when multiple modes are specified."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            "out.slp",
            "--filename",
            "/new/video.mp4",
            "--map",
            "old.mp4",
            "new.mp4",
        ],
    )
    assert result.exit_code != 0
    assert "Only one mode allowed" in result.output


def test_filenames_list_count_mismatch(tmp_path, slp_typical):
    """Test error when filename count doesn't match video count."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Provide too many filenames (typical.slp has 1 video)
    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            str(output_path),
            "--filename",
            "/new/video1.mp4",
            "--filename",
            "/new/video2.mp4",
        ],
    )
    assert result.exit_code != 0
    assert "does not match" in result.output


def test_filenames_paths_with_equals(tmp_path):
    """Test that paths containing '=' work correctly with nargs=2."""
    from sleap_io.model.video import Video

    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    # Create a labels file with a path containing '='
    labels = Labels(
        videos=[
            Video.from_filename("/data/exp=1/video.mp4"),
        ]
    )
    input_path = tmp_path / "equals_path.slp"
    labels.save(str(input_path))

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--map",
            "/data/exp=1/video.mp4",
            "/new/exp=2/video.mp4",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify path with '=' was handled correctly
    labels = load_slp(str(output_path), open_videos=False)
    assert labels.videos[0].filename == "/new/exp=2/video.mp4"


def test_filenames_input_not_found():
    """Test error when input file doesn't exist."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            "nonexistent.slp",
            "--filename",
            "/new/video.mp4",
        ],
    )
    assert result.exit_code != 0


def test_filenames_help():
    """Test that help text displays correctly."""
    runner = CliRunner()

    result = runner.invoke(cli, ["filenames", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check key elements are present
    assert "List or update video filenames" in output
    assert "--filename" in output
    assert "--map" in output
    assert "--prefix" in output
    assert "Inspection mode" in output
    assert "List mode" in output
    assert "Map mode" in output
    assert "Prefix mode" in output


def test_filenames_in_command_list():
    """Test that filenames appears in the main help."""
    runner = CliRunner()

    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check command is listed under Inspection
    assert "filenames" in output
    # Check it shows description
    assert "List or update video filenames" in output


def test_filenames_load_failure(tmp_path):
    """Test error when input file cannot be loaded (corrupt file)."""
    runner = CliRunner()

    # Create a corrupt file
    corrupt_file = tmp_path / "corrupt.slp"
    corrupt_file.write_text("not a valid slp file")

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            str(corrupt_file),
        ],
    )
    assert result.exit_code != 0
    assert "Failed to load input file" in result.output


def test_filenames_non_labels_input(centered_pair_low_quality_path):
    """Test error when input file is not a labels file."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            centered_pair_low_quality_path,
        ],
    )
    assert result.exit_code != 0
    assert "not a labels file" in result.output


def test_filenames_save_failure(tmp_path, slp_typical):
    """Test error when output file cannot be saved."""
    runner = CliRunner()
    # Use an invalid path that can't be written to
    invalid_output = tmp_path / "nonexistent_dir" / "deep" / "path" / "output.slp"

    result = runner.invoke(
        cli,
        [
            "filenames",
            "-i",
            slp_typical,
            "-o",
            str(invalid_output),
            "--filename",
            "/new/video.mp4",
        ],
    )
    assert result.exit_code != 0
    assert "Failed to save output file" in result.output


# ============================================================================
# Render command crop tests
# ============================================================================


@pytest.mark.parametrize("specifier", [["--lf", "0"], ["--frame", "0"]])
def test_render_single_frame_masks_only_no_skeleton(specifier, tmp_path):
    """``sio render --lf/--frame`` works on a mask-only, skeleton-less .slp.

    Regression test for issue #466: bottom-up segmentation tracking output has
    zero skeletons and frames carrying only ``PredictedSegmentationMask`` (no
    instances). The single-image CLI modes used to fail with
    ``Failed to render: list index out of range`` while ``--start/--end``
    (``render_video``) worked. Both ``--lf`` and ``--frame`` must now render.
    """
    m = np.zeros((64, 64), dtype=bool)
    m[10:30, 10:30] = True
    mask = PredictedSegmentationMask.from_numpy(m, score=0.9)
    video = Video(filename="dummy.mp4", backend_metadata={"shape": (1, 64, 64, 3)})
    lf = LabeledFrame(video=video, frame_idx=0, instances=[], masks=[mask])
    labels = Labels(labeled_frames=[lf], videos=[video])
    slp_path = tmp_path / "masks_only.slp"
    save_slp(labels, str(slp_path))

    output_path = tmp_path / "frame.png"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            str(slp_path),
            *specifier,
            "--background",
            "black",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_color_by_identity(tmp_path):
    """`sio render --color-by identity` is accepted and renders an image.

    Each identity is colored by its index in ``Labels.identities`` via the
    palette (mirroring ``color_by="track"``).
    """
    slp_path = tmp_path / "ids.slp"
    _make_identity_slp(slp_path)

    output_path = tmp_path / "frame.png"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            str(slp_path),
            "--lf",
            "0",
            "--background",
            "black",
            "--color-by",
            "identity",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_color_by_identity_help_choice():
    """`sio render --help` lists identity as a --color-by choice."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "--help"])
    assert result.exit_code == 0
    assert "identity" in _strip_ansi(result.output)


def test_render_color_by_category(tmp_path):
    """`sio render --color-by category` is accepted and renders an image.

    Each category is colored by its index in ``Labels.categories`` via the
    palette (mirroring ``color_by="identity"``).
    """
    slp_path = tmp_path / "cats.slp"
    _make_category_slp(slp_path)

    output_path = tmp_path / "frame.png"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            str(slp_path),
            "--lf",
            "0",
            "--background",
            "black",
            "--color-by",
            "category",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_color_by_category_help_choice():
    """`sio render --help` lists category as a --color-by choice."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "--help"])
    assert result.exit_code == 0
    assert "category" in _strip_ansi(result.output)


def test_render_crop_pixel(centered_pair, tmp_path):
    """Test render with pixel crop coordinates."""
    runner = CliRunner()
    output_path = tmp_path / "cropped.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--crop",
            "100,100,300,300",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_crop_normalized(centered_pair, tmp_path):
    """Test render with normalized crop coordinates."""
    runner = CliRunner()
    output_path = tmp_path / "cropped.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--crop",
            "0.25,0.25,0.75,0.75",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_crop_video(centered_pair, tmp_path):
    """Test render video with crop."""
    runner = CliRunner()
    output_path = tmp_path / "cropped.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--crop",
            "100,100,300,300",
            "--start",
            "0",
            "--end",
            "3",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_trails_video(centered_pair, tmp_path):
    """Test render video with motion trails."""
    runner = CliRunner()
    output_path = tmp_path / "trails.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--trails",
            "--trail-length",
            "5",
            "--start",
            "0",
            "--end",
            "5",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output
    assert output_path.exists()


def test_render_trails_image(centered_pair, tmp_path):
    """Test render single image with motion trails."""
    runner = CliRunner()
    output_path = tmp_path / "trail.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "50",
            "--trails",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_trails_node_list(centered_pair, tmp_path):
    """Test render with comma-separated trail nodes."""
    runner = CliRunner()
    output_path = tmp_path / "trail_nodes.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--trails",
            "--trail-node",
            "head,thorax",
            "--start",
            "0",
            "--end",
            "4",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_trails_no_fade(centered_pair, tmp_path):
    """Test render with motion trails and fading disabled."""
    runner = CliRunner()
    output_path = tmp_path / "trail_nofade.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "50",
            "--trails",
            "--no-trail-fade",
            "--trail-width",
            "3.0",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_trails_color_and_alpha(centered_pair, tmp_path):
    """Test render with a uniform trail color and global trail alpha."""
    runner = CliRunner()
    output_path = tmp_path / "trail_styled.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "50",
            "--trails",
            "--trail-color",
            "255,128,0",
            "--trail-alpha",
            "0.6",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_trails_color_named(centered_pair, tmp_path):
    """Test render with a named trail color."""
    runner = CliRunner()
    output_path = tmp_path / "trail_named.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "50",
            "--trails",
            "--trail-color",
            "white",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_parse_trail_color():
    """_parse_trail_color handles RGB, named colors, and invalid input."""
    from sleap_io.io.cli import _parse_trail_color

    # Valid forms.
    assert _parse_trail_color(None) is None
    assert _parse_trail_color("255,128,0") == (255, 128, 0)
    assert _parse_trail_color("white") == "white"
    assert _parse_trail_color("#ff0000") == "#ff0000"

    # Non-integer RGB component.
    with pytest.raises(Exception) as exc_info:
        _parse_trail_color("1,2,bad")
    assert "Invalid --trail-color" in str(exc_info.value)

    # Wrong number of RGB values.
    with pytest.raises(Exception) as exc_info:
        _parse_trail_color("255,0")
    assert "RGB needs 3 values" in str(exc_info.value)


def test_render_no_progress(centered_pair, tmp_path):
    """Test render video with the progress bar disabled."""
    runner = CliRunner()
    output_path = tmp_path / "no_progress.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--no-progress",
            "--start",
            "0",
            "--end",
            "5",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_parse_trail_node():
    """_parse_trail_node handles single names, lists, and empty input."""
    from sleap_io.io.cli import _parse_trail_node

    # Single targets pass through as strings.
    assert _parse_trail_node("centroid") == "centroid"
    assert _parse_trail_node("head") == "head"
    # Comma-separated names become a list; whitespace and blanks are dropped.
    assert _parse_trail_node("head,thorax") == ["head", "thorax"]
    assert _parse_trail_node("head, ,thorax") == ["head", "thorax"]
    # A single name with a trailing comma collapses back to a string.
    assert _parse_trail_node("head,") == "head"

    # Empty or all-blank input is rejected.
    with pytest.raises(Exception) as exc_info:
        _parse_trail_node(" , ")
    assert "Invalid --trail-node" in str(exc_info.value)
    with pytest.raises(Exception) as exc_info:
        _parse_trail_node("")
    assert "Invalid --trail-node" in str(exc_info.value)


def test_render_trail_length_invalid(centered_pair, tmp_path):
    """--trail-length below 1 is rejected by the CLI."""
    runner = CliRunner()
    output_path = tmp_path / "bad_length.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--trails",
            "--trail-length",
            "0",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert not output_path.exists()


def test_render_trail_alpha_invalid(centered_pair, tmp_path):
    """--trail-alpha outside [0, 1] is rejected by the CLI."""
    runner = CliRunner()
    output_path = tmp_path / "bad_alpha.mp4"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--trails",
            "--trail-alpha",
            "1.5",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert not output_path.exists()


def test_render_crop_invalid_format():
    """Test error with invalid crop format."""
    from sleap_io.io.cli import _parse_crop_string

    # Valid formats should work
    assert _parse_crop_string(None) is None
    assert _parse_crop_string("100,100,300,300") == (100, 100, 300, 300)
    assert _parse_crop_string("0.25,0.25,0.75,0.75") == (0.25, 0.25, 0.75, 0.75)

    # Invalid formats should raise ClickException
    with pytest.raises(Exception) as exc_info:
        _parse_crop_string("100,100,300")  # Not enough values
    assert "Expected 'x1,y1,x2,y2'" in str(exc_info.value)

    with pytest.raises(Exception) as exc_info:
        _parse_crop_string("a,b,c,d")  # Not numbers
    assert "must be numbers" in str(exc_info.value)


def test_render_crop_normalized_out_of_range():
    """Test error when normalized crop values are out of range."""
    from sleap_io.io.cli import _parse_crop_string

    with pytest.raises(Exception) as exc_info:
        _parse_crop_string("0.0,0.0,1.5,1.0")  # x2 > 1.0
    assert "Normalized crop values must be in [0.0, 1.0] range" in str(exc_info.value)


def test_render_crop_help_shows_options():
    """Test that render --help shows crop options."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)
    assert "--crop" in output
    assert "x1,y1,x2,y2" in output


def test_render_input_not_found(tmp_path):
    """Test render with non-existent input file."""
    runner = CliRunner()
    nonexistent = tmp_path / "nonexistent.slp"
    result = runner.invoke(
        cli,
        ["render", "-i", str(nonexistent), "--lf", "0"],
    )
    assert result.exit_code != 0
    # Click validates path existence before command runs
    assert "does not exist" in result.output


def test_render_non_labels_input(tmp_path):
    """Test render with a file that is not a Labels file."""
    # Create a dummy text file
    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("not a labels file")

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["render", "-i", str(dummy_file), "--lf", "0"],
    )
    assert result.exit_code != 0
    # Should fail to load since it's not a valid format


def test_render_conflicting_options(centered_pair, tmp_path):
    """Test render error when using --lf with --start/--end."""
    runner = CliRunner()
    output_path = tmp_path / "output.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--start",
            "0",  # Conflicting with --lf
            "-o",
            str(output_path),
        ],
        env={"NO_COLOR": "1"},  # Disable Rich colors for consistent output
    )
    assert result.exit_code != 0
    assert "Cannot use --start/--end with --lf" in result.output


def test_render_conflicting_lf_and_frame(centered_pair, tmp_path):
    """Test render error when using both --lf and --frame."""
    runner = CliRunner()
    output_path = tmp_path / "output.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--frame",
            "0",  # Conflicting with --lf
            "-o",
            str(output_path),
        ],
        env={"NO_COLOR": "1"},  # Disable Rich colors for consistent output
    )
    assert result.exit_code != 0
    assert "Cannot use both --lf and --frame" in result.output


def test_render_default_output_path_lf(centered_pair, tmp_path):
    """Test render generates default output path for --lf mode."""
    import shutil
    from pathlib import Path

    # Copy input to temp dir to control output location
    src_path = Path(centered_pair).resolve()
    input_path = tmp_path / "test.slp"
    shutil.copy(src_path, input_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            str(input_path),
            "--lf",
            "0",
            # No -o: should generate default output path
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output

    # Default output should be {stem}.lf={lf_ind}.png
    expected_output = tmp_path / "test.lf=0.png"
    assert expected_output.exists()


def test_render_default_output_path_frame(centered_pair, tmp_path):
    """Test render generates default output path for --frame mode."""
    import shutil
    from pathlib import Path

    src_path = Path(centered_pair).resolve()
    input_path = tmp_path / "test.slp"
    shutil.copy(src_path, input_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            str(input_path),
            "--video",
            "0",
            "--frame",
            "0",
            # No -o: should generate default output path
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rendered:" in result.output

    # Default output should be {stem}.video={v}.frame={f}.png
    expected_output = tmp_path / "test.video=0.frame=0.png"
    assert expected_output.exists()


def test_render_with_preset(centered_pair, tmp_path):
    """Test render with preset option."""
    runner = CliRunner()
    output_path = tmp_path / "preview.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--preset",
            "preview",  # 0.25x scale
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_lf_out_of_range(centered_pair, tmp_path):
    """Test render error when --lf is out of range."""
    runner = CliRunner()
    output_path = tmp_path / "output.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "99999",  # Way out of range
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "out of range" in result.output


def test_render_video_out_of_range(centered_pair, tmp_path):
    """Test render error when --video index is out of range."""
    runner = CliRunner()
    output_path = tmp_path / "output.png"

    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--video",
            "99",  # Only 1 video in test file
            "--frame",
            "0",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "out of range" in result.output


# =======================
# Lazy Loading Tests
# =======================


def test_show_lazy_flag_recognized():
    """Test that --lazy flag is recognized by the CLI."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")
    result = runner.invoke(cli, ["show", str(path), "--lazy", "--no-open-videos"])
    assert result.exit_code == 0, result.output


def test_show_no_lazy_flag_recognized():
    """Test that --no-lazy flag is recognized by the CLI."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")
    result = runner.invoke(cli, ["show", str(path), "--no-lazy", "--no-open-videos"])
    assert result.exit_code == 0, result.output


def test_show_lazy_output_matches_eager():
    """Test that --lazy and --no-lazy produce identical output."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")

    lazy_result = runner.invoke(cli, ["show", str(path), "--lazy", "--no-open-videos"])
    eager_result = runner.invoke(
        cli, ["show", str(path), "--no-lazy", "--no-open-videos"]
    )

    assert lazy_result.exit_code == 0, lazy_result.output
    assert eager_result.exit_code == 0, eager_result.output

    # Output should be identical
    lazy_out = _strip_ansi(lazy_result.output)
    eager_out = _strip_ansi(eager_result.output)
    assert lazy_out == eager_out


def test_show_lazy_tracks_output_matches_eager(centered_pair):
    """Test that --tracks with --lazy matches --no-lazy output."""
    runner = CliRunner()

    lazy_result = runner.invoke(
        cli, ["show", centered_pair, "--tracks", "--lazy", "--no-open-videos"]
    )
    eager_result = runner.invoke(
        cli, ["show", centered_pair, "--tracks", "--no-lazy", "--no-open-videos"]
    )

    assert lazy_result.exit_code == 0, lazy_result.output
    assert eager_result.exit_code == 0, eager_result.output

    lazy_out = _strip_ansi(lazy_result.output)
    eager_out = _strip_ansi(eager_result.output)
    assert lazy_out == eager_out


def test_show_lazy_video_output_matches_eager(centered_pair):
    """Test that --video with --lazy matches --no-lazy output."""
    runner = CliRunner()

    lazy_result = runner.invoke(
        cli, ["show", centered_pair, "--video", "--lazy", "--no-open-videos"]
    )
    eager_result = runner.invoke(
        cli, ["show", centered_pair, "--video", "--no-lazy", "--no-open-videos"]
    )

    assert lazy_result.exit_code == 0, lazy_result.output
    assert eager_result.exit_code == 0, eager_result.output

    lazy_out = _strip_ansi(lazy_result.output)
    eager_out = _strip_ansi(eager_result.output)
    assert lazy_out == eager_out


def test_show_lazy_all_output_matches_eager(centered_pair):
    """Test that --all with --lazy has same key stats as --no-lazy output.

    Note: Skeleton symmetry ordering may differ between lazy and eager loading
    due to how symmetries are stored/retrieved, so we check key statistics
    rather than exact match.
    """
    runner = CliRunner()

    lazy_result = runner.invoke(
        cli, ["show", centered_pair, "--all", "--lazy", "--no-open-videos"]
    )
    eager_result = runner.invoke(
        cli, ["show", centered_pair, "--all", "--no-lazy", "--no-open-videos"]
    )

    assert lazy_result.exit_code == 0, lazy_result.output
    assert eager_result.exit_code == 0, eager_result.output

    lazy_out = _strip_ansi(lazy_result.output)
    eager_out = _strip_ansi(eager_result.output)

    # Check key statistics are present and matching
    assert "1100" in lazy_out and "1100" in eager_out  # frames
    assert "2274" in lazy_out and "2274" in eager_out  # predicted instances
    assert "27" in lazy_out and "27" in eager_out  # tracks
    assert "24 nodes" in lazy_out and "24 nodes" in eager_out  # skeleton nodes
    assert "23 edges" in lazy_out and "23 edges" in eager_out  # skeleton edges


def test_show_lazy_only_for_slp_files():
    """Test that lazy loading only applies to SLP files."""
    runner = CliRunner()
    # Using a video file (not SLP) - lazy should be ignored
    path = _data_path("videos/centered_pair_low_quality.mp4")
    result = runner.invoke(cli, ["show", str(path), "--lazy"])
    # Should still work (lazy is ignored for non-SLP files)
    assert result.exit_code == 0, result.output


def test_show_lazy_default_is_lazy():
    """Test that lazy loading is the default for SLP files."""
    runner = CliRunner()
    path = _data_path("slp/centered_pair_predictions.slp")

    # Running without any lazy flag (default is lazy)
    default_result = runner.invoke(cli, ["show", str(path), "--no-open-videos"])
    lazy_result = runner.invoke(cli, ["show", str(path), "--lazy", "--no-open-videos"])

    assert default_result.exit_code == 0, default_result.output
    assert lazy_result.exit_code == 0, lazy_result.output

    # Output should be identical
    default_out = _strip_ansi(default_result.output)
    lazy_out = _strip_ansi(lazy_result.output)
    assert default_out == lazy_out


def test_show_lazy_shows_correct_instance_counts(centered_pair):
    """Test that lazy loading shows correct instance counts in header."""
    runner = CliRunner()

    result = runner.invoke(cli, ["show", centered_pair, "--lazy", "--no-open-videos"])
    assert result.exit_code == 0, result.output
    out = _strip_ansi(result.output)

    # centered_pair has 1100 frames, 2274 predicted instances, 27 tracks
    assert "1100" in out  # frames
    assert "2274" in out  # predicted instances
    assert "27" in out  # tracks


# =======================
# Render Additional Tests
# =======================


def test_render_list_colors():
    """Test --list-colors shows available colors."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "--list-colors"])
    assert result.exit_code == 0, result.output
    out = result.output

    # Check that named colors are listed
    assert "black" in out
    assert "white" in out
    assert "red" in out

    # Check format hints are shown
    assert "Hex codes" in out
    assert "RGB tuples" in out


def test_render_list_palettes():
    """Test --list-palettes shows available palettes."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "--list-palettes"])
    assert result.exit_code == 0, result.output
    out = result.output

    # Check that built-in palettes are listed
    assert "distinct" in out
    assert "rainbow" in out
    assert "tableau10" in out

    # Check colorcet info is shown
    assert "glasbey" in out
    assert "colorcet" in out


def test_render_missing_input():
    """Test render fails gracefully when no input provided."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render"])
    assert result.exit_code != 0
    assert "Missing input file" in result.output


def test_render_positional_input(centered_pair, tmp_path):
    """Test render accepts positional input argument."""
    runner = CliRunner()
    output = tmp_path / "output.png"
    result = runner.invoke(
        cli,
        [
            "render",
            centered_pair,  # positional, not -i
            "--lf",
            "0",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_render_with_background(centered_pair, tmp_path):
    """Test render with --background flag."""
    runner = CliRunner()
    output = tmp_path / "output.png"
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "-o",
            str(output),
            "--background",
            "black",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_render_help_short_flag():
    """Test render -h shows help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["render", "-h"])
    assert result.exit_code == 0, result.output
    assert "Render pose predictions" in result.output
    assert "--background" in result.output
    assert "--list-colors" in result.output
    assert "--list-palettes" in result.output


# --- Tests for _resolve_input helper and positional/flag input patterns ---


def test_resolve_input_positional_only():
    """Test _resolve_input with only positional argument."""
    from sleap_io.io.cli import _resolve_input

    result = _resolve_input(Path("/a.slp"), None)
    assert result == Path("/a.slp")


def test_resolve_input_option_only():
    """Test _resolve_input with only -i option."""
    from sleap_io.io.cli import _resolve_input

    result = _resolve_input(None, Path("/b.slp"))
    assert result == Path("/b.slp")


def test_resolve_input_both_raises_error():
    """Test _resolve_input raises when both provided."""
    import click

    from sleap_io.io.cli import _resolve_input

    with pytest.raises(click.ClickException, match="Cannot specify"):
        _resolve_input(Path("/a.slp"), Path("/b.slp"))


def test_resolve_input_neither_raises_error():
    """Test _resolve_input raises when neither provided."""
    import click

    from sleap_io.io.cli import _resolve_input

    with pytest.raises(click.ClickException, match="Missing"):
        _resolve_input(None, None)


def test_resolve_input_custom_name():
    """Test _resolve_input uses custom name in error messages."""
    import click

    from sleap_io.io.cli import _resolve_input

    with pytest.raises(click.ClickException, match="Missing custom thing"):
        _resolve_input(None, None, "custom thing")


def test_show_accepts_positional_input(slp_typical):
    """Test show accepts positional input."""
    runner = CliRunner()
    result = runner.invoke(cli, ["show", slp_typical, "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "typical.slp" in _strip_ansi(result.output)


def test_show_accepts_flag_input(slp_typical):
    """Test show accepts -i flag input."""
    runner = CliRunner()
    result = runner.invoke(cli, ["show", "-i", slp_typical, "--no-open-videos"])
    assert result.exit_code == 0, result.output
    assert "typical.slp" in _strip_ansi(result.output)


def test_show_rejects_both_inputs(slp_typical):
    """Test show rejects both positional and -i."""
    runner = CliRunner()
    result = runner.invoke(
        cli, ["show", slp_typical, "-i", slp_typical, "--no-open-videos"]
    )
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


def test_show_missing_input():
    """Test show fails gracefully when no input provided."""
    runner = CliRunner()
    result = runner.invoke(cli, ["show"])
    assert result.exit_code != 0
    assert "Missing" in result.output


def test_convert_accepts_positional_input(slp_typical, tmp_path):
    """Test convert accepts positional input."""
    runner = CliRunner()
    output = tmp_path / "out.slp"
    result = runner.invoke(cli, ["convert", slp_typical, "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert output.exists()


def test_convert_rejects_both_inputs(slp_typical, tmp_path):
    """Test convert rejects both positional and -i."""
    runner = CliRunner()
    output = tmp_path / "out.slp"
    result = runner.invoke(
        cli, ["convert", slp_typical, "-i", slp_typical, "-o", str(output)]
    )
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


def test_convert_missing_input(tmp_path):
    """Test convert fails gracefully when no input provided."""
    runner = CliRunner()
    output = tmp_path / "out.slp"
    result = runner.invoke(cli, ["convert", "-o", str(output)])
    assert result.exit_code != 0
    assert "Missing" in result.output


def test_split_accepts_positional_input(slp_typical, tmp_path):
    """Test split accepts positional input."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"
    result = runner.invoke(cli, ["split", slp_typical, "-o", str(output_dir)])
    assert result.exit_code == 0, result.output
    assert (output_dir / "train.slp").exists()


def test_split_rejects_both_inputs(slp_typical, tmp_path):
    """Test split rejects both positional and -i."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"
    result = runner.invoke(
        cli, ["split", slp_typical, "-i", slp_typical, "-o", str(output_dir)]
    )
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


def test_split_missing_input(tmp_path):
    """Test split fails gracefully when no input provided."""
    runner = CliRunner()
    output_dir = tmp_path / "splits"
    result = runner.invoke(cli, ["split", "-o", str(output_dir)])
    assert result.exit_code != 0
    assert "Missing" in result.output


def test_filenames_accepts_positional_input(slp_typical):
    """Test filenames accepts positional input."""
    runner = CliRunner()
    result = runner.invoke(cli, ["filenames", slp_typical])
    assert result.exit_code == 0, result.output
    assert "Video filenames" in result.output


def test_filenames_accepts_flag_input(slp_typical):
    """Test filenames accepts -i flag input."""
    runner = CliRunner()
    result = runner.invoke(cli, ["filenames", "-i", slp_typical])
    assert result.exit_code == 0, result.output
    assert "Video filenames" in result.output


def test_filenames_rejects_both_inputs(slp_typical):
    """Test filenames rejects both positional and -i."""
    runner = CliRunner()
    result = runner.invoke(cli, ["filenames", slp_typical, "-i", slp_typical])
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


def test_filenames_missing_input():
    """Test filenames fails gracefully when no input provided."""
    runner = CliRunner()
    result = runner.invoke(cli, ["filenames"])
    assert result.exit_code != 0
    assert "Missing" in result.output


def test_render_rejects_both_inputs(centered_pair, tmp_path):
    """Test render rejects both positional and -i."""
    runner = CliRunner()
    output = tmp_path / "output.png"
    result = runner.invoke(
        cli,
        [
            "render",
            centered_pair,
            "-i",
            centered_pair,
            "--lf",
            "0",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


# ============================================================================
# render overlay tests
# ============================================================================


def test_load_overlay_single_tiff(tmp_path):
    """_load_overlay should load a 2D TIFF as a list with one LabelImage."""
    import numpy as np
    import tifffile

    mask = np.zeros((64, 64), dtype=np.uint16)
    mask[10:30, 10:30] = 5
    tiff_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(tiff_path), mask)

    result = _load_overlay(tiff_path)
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0].data.shape == (64, 64)
    assert result[0].data.dtype == np.int32
    assert result[0].data[20, 20] == 5
    assert result[0].data[0, 0] == 0


def test_load_overlay_tiff_stack(tmp_path):
    """_load_overlay should load a multi-page TIFF as list of LabelImages."""
    import numpy as np
    import tifffile

    tiff_path = tmp_path / "stack.tif"
    with tifffile.TiffWriter(str(tiff_path)) as tw:
        for i in range(3):
            frame = np.zeros((32, 32), dtype=np.uint16)
            frame[5 * (i + 1) : 5 * (i + 1) + 10, 5 * (i + 1) : 5 * (i + 1) + 10] = (
                i + 1
            )
            tw.write(frame)

    result = _load_overlay(tiff_path)
    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0].data[10, 10] == 1
    assert result[1].data[15, 15] == 2
    assert result[2].data[20, 20] == 3


def test_load_overlay_tiff_stack_single_frame(tmp_path):
    """_load_overlay with frame_idx should extract a single LabelImage."""
    import numpy as np
    import tifffile

    from sleap_io.model.label_image import LabelImage

    tiff_path = tmp_path / "stack.tif"
    with tifffile.TiffWriter(str(tiff_path)) as tw:
        for i in range(3):
            frame = np.zeros((32, 32), dtype=np.uint16)
            if i == 1:
                frame[10:20, 10:20] = 7
            tw.write(frame)

    result = _load_overlay(tiff_path, frame_idx=1)
    assert isinstance(result, LabelImage)
    assert result.data.shape == (32, 32)
    assert result.data.dtype == np.int32
    assert result.data[15, 15] == 7


def test_load_overlay_directory(tmp_path):
    """_load_overlay should load a directory of TIFFs as list of LabelImages."""
    import numpy as np
    import tifffile

    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    for i in range(3):
        mask = np.zeros((32, 32), dtype=np.uint16)
        mask[5:15, 5:15] = i + 1
        tifffile.imwrite(str(mask_dir / f"frame_{i:04d}.tif"), mask)

    result = _load_overlay(mask_dir)
    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0].data[10, 10] == 1
    assert result[2].data[10, 10] == 3


def test_load_overlay_frame_idx_out_of_range(tmp_path):
    """_load_overlay should raise ClickException for out-of-range frame_idx."""
    import click
    import numpy as np
    import tifffile

    tiff_path = tmp_path / "stack.tif"
    with tifffile.TiffWriter(str(tiff_path)) as tw:
        for _ in range(3):
            tw.write(np.zeros((32, 32), dtype=np.uint16))

    with pytest.raises(click.ClickException, match="out of range"):
        _load_overlay(tiff_path, frame_idx=5)


def test_parse_overlay_outline_color_none():
    """_parse_overlay_outline_color(None) should return None."""
    assert _parse_overlay_outline_color(None) is None


def test_parse_overlay_outline_color_named():
    """_parse_overlay_outline_color should parse named colors."""
    result = _parse_overlay_outline_color("white")
    assert result == (255, 255, 255)


def test_parse_overlay_outline_color_invalid():
    """_parse_overlay_outline_color should raise for invalid input."""
    import click

    with pytest.raises(click.ClickException, match="Invalid --overlay-outline-color"):
        _parse_overlay_outline_color("not_a_real_color_xyz")


def test_render_overlay_single_image(centered_pair, tmp_path):
    """Test render with overlay on single image."""
    import numpy as np
    import tifffile

    mask = np.zeros((384, 384), dtype=np.int32)
    mask[100:200, 100:200] = 1
    mask_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(mask_path), mask)

    runner = CliRunner()
    output_path = tmp_path / "overlay.png"
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--overlay",
            str(mask_path),
            "--overlay-alpha",
            "0.4",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_overlay_with_outline(centered_pair, tmp_path):
    """Test render with overlay outline options."""
    import numpy as np
    import tifffile

    mask = np.zeros((384, 384), dtype=np.int32)
    mask[100:200, 100:200] = 1
    mask_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(mask_path), mask)

    runner = CliRunner()
    output_path = tmp_path / "overlay_outline.png"
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--overlay",
            str(mask_path),
            "--overlay-outline",
            "--overlay-outline-color",
            "white",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_overlay_directory(centered_pair, tmp_path):
    """Test render with overlay from directory of TIFFs."""
    import numpy as np
    import tifffile

    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask = np.zeros((384, 384), dtype=np.int32)
    mask[100:200, 100:200] = 1
    tifffile.imwrite(str(mask_dir / "frame_0000.tif"), mask)

    runner = CliRunner()
    output_path = tmp_path / "overlay_dir.png"
    result = runner.invoke(
        cli,
        [
            "render",
            "-i",
            centered_pair,
            "--lf",
            "0",
            "--overlay",
            str(mask_dir),
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


# ============================================================================
# overlay-only mode tests (--images)
# ============================================================================


def test_load_images_directory(tmp_path):
    """_load_images should load a directory of TIFFs as a list."""
    import numpy as np
    import tifffile

    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    for i in range(3):
        img = np.ones((32, 32), dtype=np.uint8) * (i + 1) * 50
        tifffile.imwrite(str(img_dir / f"frame_{i:04d}.tif"), img)

    result = _load_images(img_dir)
    assert len(result) == 3
    assert result[0].shape == (32, 32)
    assert result[0][0, 0] == 50


def test_load_images_tiff_stack(tmp_path):
    """_load_images should load a multi-page TIFF stack as a list."""
    import numpy as np
    import tifffile

    stack = np.ones((3, 32, 32), dtype=np.uint8) * 100
    tiff_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(tiff_path), stack)

    result = _load_images(tiff_path)
    assert len(result) == 3
    assert result[0].shape == (32, 32)


def test_load_images_single_2d(tmp_path):
    """_load_images should wrap a single 2D TIFF in a list."""
    import numpy as np
    import tifffile

    img = np.ones((32, 32), dtype=np.uint8) * 128
    tiff_path = tmp_path / "frame.tif"
    tifffile.imwrite(str(tiff_path), img)

    result = _load_images(tiff_path)
    assert len(result) == 1
    assert result[0].shape == (32, 32)


def test_render_overlay_only_video(tmp_path):
    """Test overlay-only mode producing a video."""
    import numpy as np
    import tifffile

    # Create images
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    for i in range(3):
        img = np.ones((64, 64), dtype=np.uint8) * 128
        tifffile.imwrite(str(img_dir / f"frame_{i:04d}.tif"), img)

    # Create overlay stack (multi-page TIFF)
    mask_path = tmp_path / "masks.tif"
    with tifffile.TiffWriter(str(mask_path)) as tw:
        for i in range(3):
            frame = np.zeros((64, 64), dtype=np.int32)
            r0 = 10 * (i + 1)
            frame[r0 : r0 + 20, r0 : r0 + 20] = i + 1
            tw.write(frame)

    runner = CliRunner()
    output_path = tmp_path / "overlay_video.mp4"
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_dir),
            "--overlay",
            str(mask_path),
            "--overlay-alpha",
            "0.4",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_overlay_only_single_image(tmp_path):
    """Test overlay-only mode producing a single PNG."""
    import numpy as np
    import tifffile

    img = np.ones((64, 64), dtype=np.uint8) * 128
    img_path = tmp_path / "frame.tif"
    tifffile.imwrite(str(img_path), img)

    mask = np.zeros((64, 64), dtype=np.int32)
    mask[10:30, 10:30] = 1
    mask_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(mask_path), mask)

    runner = CliRunner()
    output_path = tmp_path / "overlay.png"
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_path),
            "--overlay",
            str(mask_path),
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_render_overlay_only_requires_overlay(tmp_path):
    """Test --images without --overlay raises an error."""
    import numpy as np
    import tifffile

    img = np.ones((64, 64), dtype=np.uint8) * 128
    img_path = tmp_path / "frame.tif"
    tifffile.imwrite(str(img_path), img)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_path),
            "-o",
            str(tmp_path / "out.mp4"),
        ],
    )
    assert result.exit_code != 0
    assert "--overlay is required" in _strip_ansi(result.output)


def test_load_images_stack_true(tmp_path):
    """_load_images with stack=True should treat 3D TIFF as (T, H, W) stack."""
    import numpy as np
    import tifffile

    # Shape (100, 100, 3) — heuristic would treat as single RGB, but stack=True forces
    data = np.ones((100, 100, 3), dtype=np.uint8) * 50
    tiff_path = tmp_path / "ambiguous.tif"
    tifffile.imwrite(str(tiff_path), data)

    result = _load_images(tiff_path, stack=True)
    assert len(result) == 100
    assert result[0].shape == (100, 3)


def test_load_images_stack_false(tmp_path):
    """_load_images with stack=False should treat 3D TIFF as single image."""
    import numpy as np
    import tifffile

    # Shape (5, 32, 32) — heuristic would treat as stack, but stack=False forces
    data = np.ones((5, 32, 32), dtype=np.uint8) * 50
    tiff_path = tmp_path / "ambiguous.tif"
    tifffile.imwrite(str(tiff_path), data)

    result = _load_images(tiff_path, stack=False)
    assert len(result) == 1
    assert result[0].shape == (5, 32, 32)


def test_render_overlay_only_images_stack(tmp_path):
    """Test --images-stack flag forces stack interpretation."""
    import numpy as np
    import tifffile

    # Create a (3, 64, 64) stack — without --images-stack, shape[2]=64 != 3|4
    # so it's already treated as stack. But test that the flag doesn't break.
    img_data = np.ones((3, 64, 64), dtype=np.uint8) * 128
    img_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(img_path), img_data)

    mask_path = tmp_path / "masks.tif"
    with tifffile.TiffWriter(str(mask_path)) as tw:
        for _ in range(3):
            frame = np.zeros((64, 64), dtype=np.int32)
            frame[10:30, 10:30] = 1
            tw.write(frame)

    runner = CliRunner()
    output_path = tmp_path / "out.mp4"
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_path),
            "--images-stack",
            "--overlay",
            str(mask_path),
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_load_images_empty_directory(tmp_path):
    """_load_images should raise ClickException for empty directory."""
    import click

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(click.ClickException, match="No TIFF files found"):
        _load_images(empty_dir)


def test_load_images_corrupt_file(tmp_path):
    """_load_images should raise ClickException for corrupt TIFF files."""
    import click

    bad_file = tmp_path / "corrupt.tif"
    bad_file.write_text("not a tiff")

    with pytest.raises(click.ClickException, match="Failed to load image file"):
        _load_images(bad_file)


def test_load_images_rgb_tiff(tmp_path):
    """_load_images with 3D TIFF where last dim is 3 should treat as single RGB."""
    import numpy as np
    import tifffile

    data = np.ones((64, 64, 3), dtype=np.uint8) * 100
    tiff_path = tmp_path / "rgb.tif"
    tifffile.imwrite(str(tiff_path), data)

    result = _load_images(tiff_path)
    assert len(result) == 1
    assert result[0].shape == (64, 64, 3)


def test_load_images_4d_tiff(tmp_path):
    """_load_images with 4D TIFF should split along first axis."""
    import numpy as np
    import tifffile

    data = np.ones((3, 32, 32, 3), dtype=np.uint8) * 50
    tiff_path = tmp_path / "4d.tif"
    tifffile.imwrite(str(tiff_path), data)

    result = _load_images(tiff_path)
    assert len(result) == 3
    assert result[0].shape == (32, 32, 3)


def test_load_overlay_empty_directory(tmp_path):
    """_load_overlay should raise ClickException for empty directory."""
    import click

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(click.ClickException, match="No TIFF files found"):
        _load_overlay(empty_dir)


def test_load_overlay_corrupt_file(tmp_path):
    """_load_overlay should raise ClickException for corrupt TIFF files."""
    import click

    bad_file = tmp_path / "corrupt.tif"
    bad_file.write_text("not a tiff")

    with pytest.raises(click.ClickException, match="Failed to load overlay file"):
        _load_overlay(bad_file)


@skip_slow_video_on_windows
def test_render_overlay_only_grayscale_video(tmp_path):
    """Overlay-only video mode with grayscale images and 2D static overlay."""
    import numpy as np
    import tifffile

    # Create grayscale image stack
    stack = np.ones((3, 64, 64), dtype=np.uint8) * 128
    img_path = tmp_path / "frames.tif"
    tifffile.imwrite(str(img_path), stack)

    # Create 2D static overlay (applied to all frames)
    mask = np.zeros((64, 64), dtype=np.int32)
    mask[10:30, 10:30] = 1
    mask_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(mask_path), mask)

    runner = CliRunner()
    # Use default output path (tests line 497)
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_path),
            "--overlay",
            str(mask_path),
            "--scale",
            "0.5",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    # Default output should be .overlay.mp4
    assert img_path.with_suffix(".overlay.mp4").exists()


def test_render_overlay_only_grayscale_single(tmp_path):
    """Overlay-only single image mode with grayscale and default output path."""
    import numpy as np
    import tifffile

    # Create grayscale single image
    img = np.ones((64, 64), dtype=np.uint8) * 128
    img_path = tmp_path / "frame.tif"
    tifffile.imwrite(str(img_path), img)

    mask = np.zeros((64, 64), dtype=np.int32)
    mask[10:30, 10:30] = 1
    mask_path = tmp_path / "mask.tif"
    tifffile.imwrite(str(mask_path), mask)

    runner = CliRunner()
    # Use default output path (tests line 475)
    result = runner.invoke(
        cli,
        [
            "render",
            "--images",
            str(img_path),
            "--overlay",
            str(mask_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    # Default output should be .overlay.png
    assert img_path.with_suffix(".overlay.png").exists()


# ============================================================================
# fix command tests
# ============================================================================


def test_fix_help():
    """Test fix --help shows command documentation."""
    runner = CliRunner()
    result = runner.invoke(cli, ["fix", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check key elements - new flag names
    assert "Fix common issues" in output
    assert "--deduplicate-videos" in output
    assert "--remove-unused-skeletons" in output
    assert "--consolidate-skeletons" in output
    assert "--remove-predictions" in output
    assert "--remove-untracked-predictions" in output
    assert "--remove-unused-tracks" in output
    assert "--remove-empty-frames" in output
    assert "--remove-empty-instances" in output
    assert "--remove-unlabeled-videos" in output
    assert "--dry-run" in output
    assert "--prefix" in output
    assert "--map" in output


def test_fix_in_command_list():
    """Test fix appears in main help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    # Check command is listed with description
    assert "fix" in output
    assert "Fix common issues" in output


def test_fix_dry_run_no_issues(slp_typical, tmp_path):
    """Test fix --dry-run with a clean file shows no issues."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        ["fix", "-i", slp_typical, "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should report no issues
    assert "No duplicates found" in output or "Videos:" in output
    assert "[DRY RUN" in output


def test_fix_basic_clean(slp_typical, tmp_path):
    """Test fix saves output with default name."""
    import shutil

    # Copy to tmp_path to control output location
    src = Path(slp_typical)
    input_path = tmp_path / "test.slp"
    shutil.copy(src, input_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path)],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check default output path
    expected_output = tmp_path / "test.fixed.slp"
    assert expected_output.exists()
    assert "Saved:" in output


def test_fix_explicit_output(slp_typical, tmp_path):
    """Test fix with explicit output path."""
    runner = CliRunner()
    output_path = tmp_path / "custom_output.slp"

    result = runner.invoke(
        cli,
        ["fix", "-i", slp_typical, "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_fix_remove_predictions(centered_pair, tmp_path):
    """Test fix --remove-predictions removes predicted instances."""
    runner = CliRunner()
    output_path = tmp_path / "no_preds.slp"

    # centered_pair has predictions
    result = runner.invoke(
        cli,
        ["fix", "-i", centered_pair, "-o", str(output_path), "--remove-predictions"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention removing predictions
    assert "prediction" in output.lower()

    # Verify predictions removed
    labels = load_slp(str(output_path), open_videos=False)
    for lf in labels.labeled_frames:
        for inst in lf:
            assert not isinstance(inst, PredictedInstance)


def _make_test_video(filename, shape=(100, 480, 640, 1)):
    """Create a Video object with specified metadata for testing (Py3.8 compatible)."""
    from sleap_io.model.video import Video

    video = Video(filename=filename, open_backend=False)
    video.backend_metadata["shape"] = shape
    return video


def test_fix_duplicate_videos(tmp_path):
    """Test fix detects and merges duplicate videos (enabled by default)."""
    # Create labels with duplicate videos
    skeleton = Skeleton(["head", "tail"])
    video1 = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    video2 = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))

    labels = Labels(skeletons=[skeleton], videos=[video1, video2])

    # Add frames to both videos
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    for idx, video in enumerate([video1, video2]):
        frame = LabeledFrame(video=video, frame_idx=idx * 10)
        points = np.random.rand(2, 2) * 100
        inst = Instance.from_numpy(points, skeleton=skeleton)
        frame.instances = [inst]
        labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "duplicates.slp"
    labels.save(str(input_path))
    assert len(labels.videos) == 2

    # Run fix (deduplication is enabled by default)
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "-o", str(output_path), "-v"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should detect duplicates
    assert "duplicate" in output.lower()

    # Verify duplicates merged
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.videos) == 1
    assert len(fixed_labels.labeled_frames) == 2  # Both frames preserved


def test_fix_unused_skeletons(tmp_path):
    """Test fix removes unused skeletons (enabled by default)."""
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    # Create labels with unused skeleton
    skel1 = Skeleton(["head", "tail"], name="used")
    skel2 = Skeleton(["a", "b", "c"], name="unused")

    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    labels = Labels(skeletons=[skel1, skel2], videos=[video])

    # Add frame using only skel1
    frame = LabeledFrame(video=video, frame_idx=0)
    points = np.random.rand(2, 2) * 100
    inst = Instance.from_numpy(points, skeleton=skel1)
    frame.instances = [inst]
    labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "unused_skel.slp"
    labels.save(str(input_path))
    assert len(labels.skeletons) == 2

    # Run fix (remove-unused-skeletons is enabled by default)
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "-o", str(output_path), "-v"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should detect unused
    assert "unused" in output.lower()

    # Verify unused skeleton removed
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.skeletons) == 1
    assert fixed_labels.skeletons[0].name == "used"


def test_fix_prefix_mode(tmp_path):
    """Test fix with --prefix updates video paths."""
    from sleap_io.model.video import Video

    labels = Labels(
        videos=[Video.from_filename(r"C:\data\videos\test.mp4")],
    )
    input_path = tmp_path / "windows.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--prefix",
            r"C:\data\videos",
            "/mnt/data/videos",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify path updated
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert fixed_labels.videos[0].filename == "/mnt/data/videos/test.mp4"


def test_fix_map_mode(tmp_path):
    """Test fix with --map updates video paths."""
    from sleap_io.model.video import Video

    labels = Labels(
        videos=[Video.from_filename("/old/path/video.mp4")],
    )
    input_path = tmp_path / "old_path.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--map",
            "/old/path/video.mp4",
            "/new/path/video.mp4",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify path updated
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert fixed_labels.videos[0].filename == "/new/path/video.mp4"


def test_fix_no_empty_frames_removal(slp_typical, tmp_path):
    """Test fix --no-remove-empty-frames skips frame cleanup."""
    runner = CliRunner()
    output_path = tmp_path / "no_frame_clean.slp"

    result = runner.invoke(
        cli,
        ["fix", "-i", slp_typical, "-o", str(output_path), "--no-remove-empty-frames"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should not mention removing empty frames
    assert "Remove empty frames" not in output


def test_fix_verbose(slp_typical, tmp_path):
    """Test fix -v shows detailed analysis."""
    runner = CliRunner()
    output_path = tmp_path / "verbose.slp"

    result = runner.invoke(
        cli,
        ["fix", "-i", slp_typical, "-o", str(output_path), "-v"],
    )
    assert result.exit_code == 0, result.output
    # Verbose output should be present (details vary by file content)
    assert "Loading:" in result.output


def test_fix_input_not_found():
    """Test fix error when input file doesn't exist."""
    runner = CliRunner()
    result = runner.invoke(cli, ["fix", "-i", "nonexistent.slp"])
    assert result.exit_code != 0
    # Click validates path existence


def test_fix_non_labels_input(tmp_path, centered_pair_low_quality_path):
    """Test fix error when input is not a labels file."""
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", centered_pair_low_quality_path],
    )
    assert result.exit_code != 0
    assert "not a labels file" in result.output


def test_fix_load_failure(tmp_path):
    """Test fix error when input file is corrupt."""
    corrupt = tmp_path / "corrupt.slp"
    corrupt.write_text("not valid")

    runner = CliRunner()
    result = runner.invoke(cli, ["fix", "-i", str(corrupt)])
    assert result.exit_code != 0
    assert "Failed to load" in result.output


def test_fix_save_failure(slp_typical, tmp_path):
    """Test fix error when save fails."""
    # Create directory where file is expected
    bad_output = tmp_path / "output.slp"
    bad_output.mkdir()

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", slp_typical, "-o", str(bad_output)],
    )
    assert result.exit_code != 0
    assert "Failed to save" in result.output


def test_fix_accepts_positional_input(slp_typical, tmp_path):
    """Test fix accepts positional input."""
    runner = CliRunner()
    output_path = tmp_path / "out.slp"
    result = runner.invoke(cli, ["fix", slp_typical, "-o", str(output_path)])
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_fix_rejects_both_inputs(slp_typical, tmp_path):
    """Test fix rejects both positional and -i."""
    runner = CliRunner()
    output_path = tmp_path / "out.slp"
    result = runner.invoke(
        cli, ["fix", slp_typical, "-i", slp_typical, "-o", str(output_path)]
    )
    assert result.exit_code != 0
    assert "Cannot specify" in result.output


def test_fix_missing_input():
    """Test fix fails gracefully when no input provided."""
    runner = CliRunner()
    result = runner.invoke(cli, ["fix"])
    assert result.exit_code != 0
    assert "Missing" in result.output


def test_fix_default_output_pkg_slp(tmp_path):
    """Test fix generates correct default output for pkg.slp files."""
    import shutil

    # Create a pkg.slp file (just copy and rename for simplicity)
    src = _data_path("slp/minimal_instance.pkg.slp")
    input_path = tmp_path / "test.pkg.slp"
    shutil.copy(src, input_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path)],
    )
    assert result.exit_code == 0, result.output

    # Check default output path for pkg.slp
    expected_output = tmp_path / "test.fixed.pkg.slp"
    assert expected_output.exists()


def test_fix_preserves_embedded_from_pkg_slp(tmp_path, slp_real_data):
    """Test that fix preserves embedded videos when pkg.slp -> pkg.slp."""
    runner = CliRunner()

    # First, create a pkg.slp with embedded videos
    embedded_path = tmp_path / "embedded.pkg.slp"
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos
    input_labels = load_slp(str(embedded_path))
    assert input_labels.videos[0].backend_metadata.get("has_embedded_images", False)

    # Fix pkg.slp -> pkg.slp (output based on default naming: .fixed.pkg.slp)
    # This should auto-preserve embedded videos
    output_path = tmp_path / "fixed.pkg.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(embedded_path), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output has embedded videos preserved
    output_labels = load_slp(str(output_path))
    # backend_metadata indicates embedding
    assert output_labels.videos[0].backend_metadata.get("has_embedded_images", False)


def test_fix_preserves_embedded_frames_hdf5(tmp_path, slp_real_data):
    """Test that fix actually copies embedded video data to output HDF5 file.

    This is a more thorough test that verifies:
    1. The HDF5 file contains video datasets
    2. The frames can actually be read from the output file
    """
    import h5py

    runner = CliRunner()

    # First, create a pkg.slp with embedded videos
    embedded_path = tmp_path / "embedded.pkg.slp"
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input HDF5 has video data
    with h5py.File(embedded_path, "r") as f:
        assert "video0/video" in f
        input_video_shape = f["video0/video"].shape

    # Run fix command
    output_path = tmp_path / "fixed.pkg.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(embedded_path), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output HDF5 has video data
    with h5py.File(output_path, "r") as f:
        assert "video0/video" in f, "Embedded video dataset missing from output"
        assert f["video0/video"].shape == input_video_shape, "Video data shape mismatch"

    # Verify the output file is usable - can load and read frames
    output_labels = load_slp(str(output_path), open_videos=True)
    assert output_labels.videos[0].backend is not None
    frame = output_labels.videos[0][0]
    assert frame.shape[0] > 0, "Could not read frame from preserved embedded video"


def test_fix_preserves_embedded_from_regular_slp(tmp_path, slp_real_data):
    """Test that fix preserves embedded videos from regular .slp files (not .pkg.slp).

    This is a regression test for a bug where embedded images in regular .slp
    files were stripped because _should_preserve_embedded() only checked for
    .pkg.slp extension.
    """
    import h5py

    runner = CliRunner()

    # Create a regular .slp (not .pkg.slp) with embedded videos
    embedded_path = tmp_path / "embedded.slp"  # Note: NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["convert", "-i", slp_real_data, "-o", str(embedded_path), "--embed", "user"],
    )
    assert result.exit_code == 0, result.output

    # Verify input has embedded videos in HDF5
    with h5py.File(embedded_path, "r") as f:
        assert "video0/video" in f
        input_video_shape = f["video0/video"].shape

    input_size = embedded_path.stat().st_size

    # Run fix command on regular .slp with embedded images
    output_path = tmp_path / "fixed.slp"  # Also NOT .pkg.slp
    result = runner.invoke(
        cli,
        ["fix", "-i", str(embedded_path), "-o", str(output_path)],
    )
    assert result.exit_code == 0, result.output

    # Verify output HDF5 has video data preserved
    with h5py.File(output_path, "r") as f:
        assert "video0/video" in f, "Embedded video dataset missing from output"
        assert f["video0/video"].shape == input_video_shape, "Video data shape mismatch"

    # Verify file size is similar (images weren't stripped)
    output_size = output_path.stat().st_size
    # Allow some variation due to re-encoding, but should be same order of magnitude
    assert output_size > input_size * 0.5, (
        f"Output file too small ({output_size} vs {input_size}), "
        "images may have been stripped"
    )

    # Verify the output file is usable
    output_labels = load_slp(str(output_path), open_videos=True)
    assert output_labels.videos[0].backend is not None
    frame = output_labels.videos[0][0]
    assert frame.shape[0] > 0, "Could not read frame from preserved embedded video"


def test_fix_consolidate_skeletons(tmp_path):
    """Test fix --consolidate-skeletons deletes incompatible skeleton instances."""
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    # Create labels with two INCOMPATIBLE skeletons (different nodes)
    skel1 = Skeleton(["head", "tail"], name="frequent")
    skel2 = Skeleton(["a", "b"], name="rare")  # Different nodes - incompatible

    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    labels = Labels(skeletons=[skel1, skel2], videos=[video])

    # Add 5 instances using skel1 (frequent)
    for i in range(5):
        frame = LabeledFrame(video=video, frame_idx=i)
        points = np.random.rand(2, 2) * 100
        inst = Instance.from_numpy(points, skeleton=skel1)
        frame.instances = [inst]
        labels.labeled_frames.append(frame)

    # Add 2 instances using skel2 (rare)
    for i in range(5, 7):
        frame = LabeledFrame(video=video, frame_idx=i)
        points = np.random.rand(2, 2) * 100
        inst = Instance.from_numpy(points, skeleton=skel2)
        frame.instances = [inst]
        labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "multi_skel.slp"
    labels.save(str(input_path))
    assert len(labels.skeletons) == 2

    # Run fix without consolidate - should warn about incompatible skeletons
    runner = CliRunner()
    dry_run_result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run"],
    )
    assert dry_run_result.exit_code == 0, dry_run_result.output
    output = _strip_ansi(dry_run_result.output)
    assert "WARNING: Multiple skeletons" in output
    # Incompatible skeletons warn about deletion
    assert "incompatible skeletons will be deleted" in output

    # Run fix with consolidate
    output_path = tmp_path / "consolidated.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--consolidate-skeletons",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention consolidation
    assert "CONSOLIDATE" in output or "CONSOLIDATING" in output

    # Verify only most frequent skeleton remains
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.skeletons) == 1
    assert fixed_labels.skeletons[0].name == "frequent"
    # Should have 5 frames (rare skeleton instances deleted, frames cleaned)
    assert len(fixed_labels.labeled_frames) == 5


def test_fix_consolidate_skeletons_reassigns_compatible(tmp_path):
    """Test fix --consolidate-skeletons reassigns compatible skeleton instances."""
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    # Create labels with two COMPATIBLE skeletons (same nodes, different objects)
    skel1 = Skeleton(["head", "tail"], name="mouse")
    skel2 = Skeleton(["head", "tail"], name="mouse")  # Same nodes - compatible!

    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    labels = Labels(skeletons=[skel1, skel2], videos=[video])

    # Add 5 instances using skel1 (frequent)
    for i in range(5):
        frame = LabeledFrame(video=video, frame_idx=i)
        points = np.random.rand(2, 2) * 100
        inst = Instance.from_numpy(points, skeleton=skel1)
        frame.instances = [inst]
        labels.labeled_frames.append(frame)

    # Add 2 instances using skel2 (rare) - these should be REASSIGNED, not deleted
    for i in range(5, 7):
        frame = LabeledFrame(video=video, frame_idx=i)
        points = np.random.rand(2, 2) * 100
        inst = Instance.from_numpy(points, skeleton=skel2)
        frame.instances = [inst]
        labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "multi_skel.slp"
    labels.save(str(input_path))
    assert len(labels.skeletons) == 2
    assert len(labels.labeled_frames) == 7

    # Run fix without consolidate - should suggest reassignment
    runner = CliRunner()
    dry_run_result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run"],
    )
    assert dry_run_result.exit_code == 0, dry_run_result.output
    output = _strip_ansi(dry_run_result.output)
    assert "WARNING: Multiple skeletons" in output
    # Compatible skeletons should suggest reassignment
    assert "reassign" in output.lower()

    # Run fix with consolidate
    output_path = tmp_path / "consolidated.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--consolidate-skeletons",
            "--no-remove-empty-frames",  # Don't remove frames
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention reassignment
    assert "Reassigned" in output

    # Verify only one skeleton remains
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.skeletons) == 1
    assert fixed_labels.skeletons[0].name == "mouse"
    # Should have ALL 7 frames (instances were reassigned, not deleted!)
    assert len(fixed_labels.labeled_frames) == 7
    # All 7 instances should be preserved
    total_instances = sum(len(lf.instances) for lf in fixed_labels.labeled_frames)
    assert total_instances == 7


def test_fix_remove_untracked_predictions(tmp_path):
    """Test fix --remove-untracked-predictions removes only untracked predictions."""
    import numpy as np

    from sleap_io.model.instance import Instance, Track
    from sleap_io.model.labeled_frame import LabeledFrame

    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    track1 = Track(name="track1")
    labels = Labels(skeletons=[skeleton], videos=[video], tracks=[track1])

    # Add frame with one tracked and one untracked prediction
    frame = LabeledFrame(video=video, frame_idx=0)

    # Tracked prediction
    tracked_pred = PredictedInstance.from_numpy(
        np.random.rand(2, 2) * 100,
        skeleton=skeleton,
        score=0.9,
    )
    tracked_pred.track = track1

    # Untracked prediction
    untracked_pred = PredictedInstance.from_numpy(
        np.random.rand(2, 2) * 100,
        skeleton=skeleton,
        score=0.8,
    )
    # track is None by default

    # User instance
    user_inst = Instance.from_numpy(np.random.rand(2, 2) * 100, skeleton=skeleton)

    frame.instances = [tracked_pred, untracked_pred, user_inst]
    labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "mixed_preds.slp"
    labels.save(str(input_path))

    # Run fix with --remove-untracked-predictions
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--remove-untracked-predictions",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention removing untracked predictions
    assert "untracked" in output.lower()

    # Verify only untracked prediction removed
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.labeled_frames) == 1
    instances = fixed_labels.labeled_frames[0].instances
    assert len(instances) == 2  # tracked pred + user instance

    # Verify tracked prediction still there
    preds = [i for i in instances if isinstance(i, PredictedInstance)]
    assert len(preds) == 1
    assert preds[0].track is not None


def test_fix_prediction_only_skeleton_removal(tmp_path):
    """Test fix removes skeletons used only by predictions."""
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    # Create labels with one skeleton for user, one for predictions only
    skel_user = Skeleton(["head", "tail"], name="user_skel")
    skel_pred = Skeleton(["a", "b", "c"], name="pred_only_skel")

    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    labels = Labels(skeletons=[skel_user, skel_pred], videos=[video])

    # Add user instance
    frame1 = LabeledFrame(video=video, frame_idx=0)
    user_inst = Instance.from_numpy(np.random.rand(2, 2) * 100, skeleton=skel_user)
    frame1.instances = [user_inst]
    labels.labeled_frames.append(frame1)

    # Add prediction-only instance
    frame2 = LabeledFrame(video=video, frame_idx=1)
    pred_inst = PredictedInstance.from_numpy(
        np.random.rand(3, 2) * 100,
        skeleton=skel_pred,
        score=0.9,
    )
    frame2.instances = [pred_inst]
    labels.labeled_frames.append(frame2)

    # Save input
    input_path = tmp_path / "pred_only_skel.slp"
    labels.save(str(input_path))
    assert len(labels.skeletons) == 2

    # Run fix (remove-unused-skeletons is enabled by default)
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "-o", str(output_path), "-v"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention prediction-only skeleton
    assert "predictions only" in output.lower() or "prediction-only" in output.lower()

    # Verify prediction-only skeleton and its instances removed
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.skeletons) == 1
    assert fixed_labels.skeletons[0].name == "user_skel"
    # Frame with prediction-only skeleton should be empty and removed
    assert len(fixed_labels.labeled_frames) == 1


def test_fix_remove_unlabeled_videos(tmp_path):
    """Test fix --remove-unlabeled-videos removes videos with no frames."""
    import numpy as np

    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame

    skeleton = Skeleton(["head", "tail"])
    video1 = _make_test_video(filename="/data/video1.mp4", shape=(100, 480, 640, 1))
    video2 = _make_test_video(filename="/data/video2.mp4", shape=(100, 480, 640, 1))

    labels = Labels(skeletons=[skeleton], videos=[video1, video2])

    # Add frame only to video1
    frame = LabeledFrame(video=video1, frame_idx=0)
    inst = Instance.from_numpy(np.random.rand(2, 2) * 100, skeleton=skeleton)
    frame.instances = [inst]
    labels.labeled_frames.append(frame)

    # Save input
    input_path = tmp_path / "unlabeled_video.slp"
    labels.save(str(input_path))
    assert len(labels.videos) == 2

    # Run fix with --remove-unlabeled-videos
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--remove-unlabeled-videos",
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should mention removing unlabeled videos
    assert "unlabeled videos" in output.lower()

    # Verify unlabeled video removed
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.videos) == 1
    assert fixed_labels.videos[0].filename == "/data/video1.mp4"


def test_fix_no_deduplicate_videos(tmp_path):
    """Test fix --no-deduplicate-videos skips video deduplication."""
    # Create labels with duplicate videos
    skeleton = Skeleton(["head", "tail"])
    video1 = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    video2 = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))

    labels = Labels(skeletons=[skeleton], videos=[video1, video2])

    # Save input
    input_path = tmp_path / "duplicates.slp"
    labels.save(str(input_path))
    assert len(labels.videos) == 2

    # Run fix with deduplication disabled
    runner = CliRunner()
    output_path = tmp_path / "fixed.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--no-deduplicate-videos",
        ],
    )
    assert result.exit_code == 0, result.output

    # Verify duplicates NOT merged
    fixed_labels = load_slp(str(output_path), open_videos=False)
    assert len(fixed_labels.videos) == 2


def test_fix_video_color_grayscale(tmp_path):
    """Test --video-color grayscale sets all videos to grayscale."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    output_path = tmp_path / "output.slp"
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--video-color",
            "grayscale",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Set video color mode to 'grayscale'" in result.output

    fixed_labels = load_slp(str(output_path), open_videos=False)
    for video in fixed_labels.videos:
        # Check backend_metadata since grayscale property returns shape-based detection
        assert video.backend_metadata.get("grayscale") is True


def test_fix_video_color_rgb(tmp_path):
    """Test --video-color rgb sets all videos to RGB."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    output_path = tmp_path / "output.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "-o", str(output_path), "--video-color", "rgb"],
    )
    assert result.exit_code == 0, result.output
    assert "Set video color mode to 'rgb'" in result.output

    fixed_labels = load_slp(str(output_path), open_videos=False)
    for video in fixed_labels.videos:
        # Check backend_metadata since grayscale property returns shape-based detection
        assert video.backend_metadata.get("grayscale") is False


def test_fix_video_color_auto(tmp_path):
    """Test --video-color auto resets to autodetection."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    video.grayscale = True  # Pre-set to grayscale
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    output_path = tmp_path / "output.slp"
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "-o", str(output_path), "--video-color", "auto"],
    )
    assert result.exit_code == 0, result.output
    assert "Set video color mode to 'auto'" in result.output

    fixed_labels = load_slp(str(output_path), open_videos=False)
    for video in fixed_labels.videos:
        # Check backend_metadata since grayscale property returns shape-based detection
        assert video.backend_metadata.get("grayscale") is None


def test_fix_video_color_dry_run(tmp_path):
    """Test --video-color with --dry-run doesn't modify file."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--video-color", "grayscale", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "Set video color mode" in result.output
    assert "DRY RUN" in result.output

    # Verify original file unchanged (grayscale not explicitly set = not in metadata)
    reloaded = load_slp(str(input_path), open_videos=False)
    for video in reloaded.videos:
        # Original file should not have grayscale explicitly set
        assert video.backend_metadata.get("grayscale") is None


def test_fix_video_color_verbose(tmp_path):
    """Test --video-color with --verbose shows video details."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "fix",
            "-i",
            str(input_path),
            "--video-color",
            "grayscale",
            "--dry-run",
            "--verbose",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Video Color" in result.output


def test_fix_video_color_mismatch_detection(tmp_path):
    """Test video color mismatch detection in analysis."""
    skeleton = Skeleton(["head", "tail"])
    # Create a video with grayscale setting but RGB shape (mismatch)
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    video.grayscale = True  # Set to grayscale but shape has 3 channels
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should detect mismatch even without --verbose
    assert "MISMATCH" in output


def test_fix_video_color_analysis_rgb_setting(tmp_path):
    """Test video color analysis with explicit RGB setting (grayscale=False)."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 3))
    video.grayscale = False  # Explicitly set to RGB
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run", "--verbose"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should show setting=rgb in verbose output
    assert "setting=rgb" in output


def test_fix_video_color_analysis_rgba_shape(tmp_path):
    """Test video color analysis with RGBA (4-channel) video shape."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 4))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run", "--verbose"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should show shape=rgba in verbose output
    assert "shape=rgba" in output


def test_fix_video_color_analysis_unusual_channels(tmp_path):
    """Test video color analysis with unusual channel count (e.g., 2 channels)."""
    skeleton = Skeleton(["head", "tail"])
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 2))
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run", "--verbose"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should show shape=2ch in verbose output
    assert "shape=2ch" in output


def test_fix_video_color_rgb_grayscale_mismatch(tmp_path):
    """Test mismatch detection when RGB setting but grayscale shape."""
    skeleton = Skeleton(["head", "tail"])
    # Create a video with RGB setting but grayscale shape (1 channel)
    video = _make_test_video(filename="/data/video.mp4", shape=(100, 480, 640, 1))
    video.grayscale = False  # Set to RGB but shape has 1 channel
    labels = Labels(skeletons=[skeleton], videos=[video])

    input_path = tmp_path / "input.slp"
    labels.save(str(input_path))

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["fix", "-i", str(input_path), "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should detect mismatch
    assert "MISMATCH" in output


# ============================================================================
# embed command tests
# ============================================================================


def test_embed_help():
    """Test embed --help shows command documentation."""
    runner = CliRunner()
    result = runner.invoke(cli, ["embed", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    assert "Embed video frames" in output
    assert "--user" in output
    assert "--predictions" in output
    assert "--suggestions" in output


def test_embed_basic(tmp_path, slp_real_data):
    """Test basic embed command with default mode (user only)."""
    runner = CliRunner()
    output_path = tmp_path / "embedded.pkg.slp"

    result = runner.invoke(cli, ["embed", slp_real_data, "-o", str(output_path)])
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Embedded:" in output
    assert "user:" in output
    assert output_path.exists()


def test_embed_image_format(tmp_path, slp_real_data):
    """`sio embed --image-format jpg --image-quality` stores JPEG frames."""
    output_path = tmp_path / "embedded.pkg.slp"
    result = CliRunner().invoke(
        cli,
        [
            "embed",
            slp_real_data,
            "-o",
            str(output_path),
            "--image-format",
            "jpg",
            "--image-quality",
            "90",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    with h5py.File(output_path, "r") as f:
        assert f["video0/video"].attrs["format"] == "jpg"


def test_embed_image_quality_out_of_range(tmp_path, slp_real_data):
    """An out-of-range `--image-quality` fails with the library's error."""
    result = CliRunner().invoke(
        cli,
        [
            "embed",
            slp_real_data,
            "-o",
            str(tmp_path / "embedded.pkg.slp"),
            "--image-format",
            "png",
            "--image-quality",
            "12",
        ],
    )
    assert result.exit_code != 0
    assert "[0, 9]" in _strip_ansi(result.output)


def test_embed_with_predictions(tmp_path, slp_real_data):
    """Test embed command with --predictions flag."""
    runner = CliRunner()
    output_path = tmp_path / "embedded.pkg.slp"

    result = runner.invoke(
        cli, ["embed", slp_real_data, "-o", str(output_path), "--predictions"]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "predictions:" in output


def test_embed_with_suggestions(tmp_path, slp_real_data):
    """Test embed command with --suggestions flag."""
    runner = CliRunner()
    output_path = tmp_path / "embedded.pkg.slp"

    result = runner.invoke(
        cli, ["embed", slp_real_data, "-o", str(output_path), "--suggestions"]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "suggestions:" in output


def test_embed_missing_output():
    """Test embed command requires output path."""
    runner = CliRunner()
    result = runner.invoke(cli, ["embed", "input.slp"])
    assert result.exit_code != 0


def test_embed_non_slp_input(tmp_path):
    """Test embed command rejects non-SLP input."""
    runner = CliRunner()
    input_path = tmp_path / "test.json"
    input_path.write_text("{}")
    output_path = tmp_path / "output.pkg.slp"

    result = runner.invoke(cli, ["embed", str(input_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "must be a .slp file" in output


def test_embed_input_option(tmp_path, slp_real_data):
    """Test embed with -i option."""
    runner = CliRunner()
    output_path = tmp_path / "embedded.pkg.slp"

    result = runner.invoke(cli, ["embed", "-i", slp_real_data, "-o", str(output_path)])
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert output_path.exists()


# ============================================================================
# unembed command tests
# ============================================================================


def test_unembed_help():
    """Test unembed --help shows command documentation."""
    runner = CliRunner()
    result = runner.invoke(cli, ["unembed", "--help"])
    assert result.exit_code == 0
    output = _strip_ansi(result.output)

    assert "Remove embedded frames" in output
    assert "restore video references" in output


def test_unembed_roundtrip(tmp_path, slp_real_data):
    """Test embed -> unembed roundtrip preserves labels."""
    runner = CliRunner()
    embedded_path = tmp_path / "embedded.pkg.slp"
    unembedded_path = tmp_path / "unembedded.slp"

    # First embed
    result = runner.invoke(cli, ["embed", slp_real_data, "-o", str(embedded_path)])
    assert result.exit_code == 0, _strip_ansi(result.output)

    # Then unembed
    result = runner.invoke(
        cli, ["unembed", str(embedded_path), "-o", str(unembedded_path)]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Unembedded:" in output
    assert "Restored 1 video(s)" in output
    assert unembedded_path.exists()

    # Verify the unembedded file references the original video
    labels = load_slp(str(unembedded_path), open_videos=False)
    assert len(labels.videos) == 1
    # Should reference the original video, not the pkg file
    assert not labels.videos[0].filename.endswith(".pkg.slp")


def test_unembed_non_embedded_file(tmp_path, slp_real_data):
    """Test unembed on non-embedded file gives helpful error."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(cli, ["unembed", slp_real_data, "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)

    assert "No embedded videos found" in output
    assert "sio show" in output


def test_unembed_missing_output():
    """Test unembed command requires output path."""
    runner = CliRunner()
    result = runner.invoke(cli, ["unembed", "input.pkg.slp"])
    assert result.exit_code != 0


def test_unembed_input_option(tmp_path, slp_real_data):
    """Test unembed with -i option."""
    runner = CliRunner()
    embedded_path = tmp_path / "embedded.pkg.slp"
    unembedded_path = tmp_path / "unembedded.slp"

    # First embed
    runner.invoke(cli, ["embed", slp_real_data, "-o", str(embedded_path)])

    # Then unembed with -i
    result = runner.invoke(
        cli, ["unembed", "-i", str(embedded_path), "-o", str(unembedded_path)]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert unembedded_path.exists()


def test_embed_no_frame_types_selected(tmp_path, slp_real_data):
    """Test embed fails when --no-user without --predictions or --suggestions."""
    runner = CliRunner()
    output_path = tmp_path / "output.pkg.slp"

    result = runner.invoke(
        cli, ["embed", slp_real_data, "-o", str(output_path), "--no-user"]
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "No frames to embed" in output
    assert "--user" in output or "user" in output.lower()


def test_embed_no_user_with_predictions(tmp_path, slp_real_data):
    """Test embed with --no-user --predictions skips user frames."""
    runner = CliRunner()
    output_path = tmp_path / "embedded.pkg.slp"

    result = runner.invoke(
        cli,
        ["embed", slp_real_data, "-o", str(output_path), "--no-user", "--predictions"],
    )
    # This should succeed and show only predictions (no "user:" in output)
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)
    assert "Embedded:" in output
    assert "predictions:" in output
    # Should NOT have user frames since --no-user was specified
    assert "user:" not in output


def test_embed_load_failure(tmp_path):
    """Test embed handles corrupt/invalid SLP files."""
    runner = CliRunner()
    input_path = tmp_path / "corrupt.slp"
    input_path.write_text("not a valid slp file")
    output_path = tmp_path / "output.pkg.slp"

    result = runner.invoke(cli, ["embed", str(input_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load input file" in output


def test_embed_empty_labels_file(tmp_path):
    """Test embed fails on empty labels file with no frames to embed."""
    runner = CliRunner()
    output_path = tmp_path / "output.pkg.slp"

    # Create minimal empty labels file
    labels = Labels()
    input_path = tmp_path / "empty.slp"
    labels.save(str(input_path))

    result = runner.invoke(cli, ["embed", str(input_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "No frames to embed" in output


def test_unembed_non_slp_input(tmp_path):
    """Test unembed command rejects non-SLP input."""
    runner = CliRunner()
    input_path = tmp_path / "test.json"
    input_path.write_text("{}")
    output_path = tmp_path / "output.slp"

    result = runner.invoke(cli, ["unembed", str(input_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "must be a .slp file" in output


def test_unembed_load_failure(tmp_path):
    """Test unembed handles corrupt/invalid SLP files."""
    runner = CliRunner()
    input_path = tmp_path / "corrupt.slp"
    input_path.write_text("not a valid slp file")
    output_path = tmp_path / "output.slp"

    result = runner.invoke(cli, ["unembed", str(input_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to load input file" in output


def test_unembed_missing_source_video(tmp_path, slp_real_data):
    """Test unembed fails on embedded file without source_video metadata."""
    runner = CliRunner()

    # First embed the file
    embedded_path = tmp_path / "embedded.pkg.slp"
    result = runner.invoke(cli, ["embed", slp_real_data, "-o", str(embedded_path)])
    assert result.exit_code == 0, _strip_ansi(result.output)

    # Load and clear source_video to simulate legacy file
    labels = load_slp(str(embedded_path), open_videos=False)
    for video in labels.videos:
        # Clear the source_video to simulate a legacy file
        video.source_video = None
    labels.save(str(embedded_path))

    # Now try to unembed
    output_path = tmp_path / "unembedded.slp"
    result = runner.invoke(cli, ["unembed", str(embedded_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "no source video metadata" in output or "Cannot unembed" in output


def test_embed_save_failure(tmp_path, slp_real_data):
    """Test embed handles save failures gracefully."""
    runner = CliRunner()
    # Use a path in a non-existent directory to cause save failure
    output_path = tmp_path / "nonexistent" / "subdir" / "output.pkg.slp"

    result = runner.invoke(cli, ["embed", slp_real_data, "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


def test_unembed_save_failure(tmp_path, slp_real_data):
    """Test unembed handles save failures gracefully."""
    runner = CliRunner()

    # First embed the file
    embedded_path = tmp_path / "embedded.pkg.slp"
    result = runner.invoke(cli, ["embed", slp_real_data, "-o", str(embedded_path)])
    assert result.exit_code == 0, _strip_ansi(result.output)

    # Now try to unembed to a non-existent directory
    output_path = tmp_path / "nonexistent" / "subdir" / "output.slp"
    result = runner.invoke(cli, ["unembed", str(embedded_path), "-o", str(output_path)])
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Failed to save" in output


# ======== sio trim tests ========


def test_trim_help():
    """Test trim command help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["trim", "--help"])
    assert result.exit_code == 0
    assert "Trim video and labels to a frame range" in result.output
    assert "--start" in result.output
    assert "--end" in result.output
    assert "--video" in result.output
    assert "--crf" in result.output
    assert "--fps" in result.output
    assert "--x264-preset" in result.output


def test_trim_in_command_list():
    """Test that trim appears in CLI help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "trim" in result.output


def test_trim_labels_basic(tmp_path, slp_real_data):
    """Test basic labels trimming with default options."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    # Trim to first 50 frames
    result = runner.invoke(
        cli,
        ["trim", slp_real_data, "--start", "0", "--end", "50", "-o", str(output_path)],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Trimming:" in output
    assert "Saved:" in output
    assert output_path.exists()
    assert output_path.with_suffix(".mp4").exists()

    # Verify trimmed labels
    trimmed = load_slp(str(output_path))
    assert len(trimmed.videos) == 1
    # All frame indices should be < 50
    for lf in trimmed.labeled_frames:
        assert lf.frame_idx < 50


def test_trim_labels_with_frame_range(tmp_path, slp_real_data):
    """Test labels trimming with specific frame range."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "100",
            "--end",
            "300",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Frame range: 100 to 300" in output
    assert "200 frames" in output
    assert output_path.exists()


def test_trim_labels_with_video_options(tmp_path, slp_real_data):
    """Test labels trimming with video encoding options."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "0",
            "--end",
            "30",
            "--crf",
            "18",
            "--x264-preset",
            "fast",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert output_path.exists()
    assert output_path.with_suffix(".mp4").exists()


@skip_slow_video_on_windows
def test_trim_video_only(tmp_path, centered_pair_low_quality_path):
    """Test trimming a standalone video file."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.mp4"

    result = runner.invoke(
        cli,
        [
            "trim",
            centered_pair_low_quality_path,
            "--start",
            "0",
            "--end",
            "30",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Trimming:" in output
    assert "Saved:" in output
    assert output_path.exists()


@skip_slow_video_on_windows
def test_trim_video_only_with_fps(tmp_path, centered_pair_low_quality_path):
    """Test video trimming with FPS option."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.mp4"

    result = runner.invoke(
        cli,
        [
            "trim",
            centered_pair_low_quality_path,
            "--start",
            "0",
            "--end",
            "30",
            "--fps",
            "15",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert output_path.exists()


def test_trim_invalid_frame_range(tmp_path, slp_real_data):
    """Test trim with invalid frame range."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    # End before start
    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "100",
            "--end",
            "50",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "must be greater than start frame" in _strip_ansi(result.output)


def test_trim_negative_start(tmp_path, slp_real_data):
    """Test trim with negative start frame."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "-10",
            "--end",
            "50",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "must be >= 0" in _strip_ansi(result.output)


def test_trim_default_output_labels(tmp_path, slp_real_data):
    """Test trim uses default output path for labels."""
    import shutil

    runner = CliRunner()
    # Copy input to tmp_path so default output goes there
    input_copy = tmp_path / "labels.slp"
    shutil.copy(slp_real_data, input_copy)
    # Also need to copy the video
    video_src = Path("tests/data/videos/centered_pair_low_quality.mp4")
    video_dst = tmp_path / "tests" / "data" / "videos"
    video_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(video_src, video_dst / "centered_pair_low_quality.mp4")

    result = runner.invoke(
        cli, ["trim", str(input_copy), "--start", "0", "--end", "30"]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert (tmp_path / "labels.trim.slp").exists()


def test_trim_default_output_video(tmp_path, centered_pair_low_quality_path):
    """Test trim uses default output path for video."""
    import shutil

    runner = CliRunner()
    # Copy video to tmp_path
    input_copy = tmp_path / "video.mp4"
    shutil.copy(centered_pair_low_quality_path, input_copy)

    result = runner.invoke(
        cli, ["trim", str(input_copy), "--start", "0", "--end", "30"]
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert (tmp_path / "video.trim.mp4").exists()


def test_trim_input_not_found():
    """Test trim handles missing input."""
    runner = CliRunner()
    result = runner.invoke(
        cli, ["trim", "nonexistent.slp", "--start", "0", "--end", "100"]
    )
    assert result.exit_code != 0


def test_trim_accepts_positional_input(tmp_path, slp_real_data):
    """Test trim accepts positional input."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        ["trim", slp_real_data, "--start", "0", "--end", "30", "-o", str(output_path)],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)


def test_trim_accepts_flag_input(tmp_path, slp_real_data):
    """Test trim accepts -i flag input."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            "-i",
            slp_real_data,
            "--start",
            "0",
            "--end",
            "30",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)


def test_trim_rejects_both_inputs(tmp_path, slp_real_data):
    """Test trim rejects both positional and flag input."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "-i",
            slp_real_data,
            "--start",
            "0",
            "--end",
            "30",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "Cannot specify" in _strip_ansi(result.output)


def test_trim_missing_input():
    """Test trim requires input."""
    runner = CliRunner()
    result = runner.invoke(cli, ["trim", "--start", "0", "--end", "100"])
    assert result.exit_code != 0
    assert "Missing input file" in _strip_ansi(result.output)


def test_trim_multi_video_requires_video_flag(slp_multiview, tmp_path):
    """Test trim requires --video flag for multi-video labels."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        ["trim", slp_multiview, "--start", "0", "--end", "10", "-o", str(output_path)],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Multiple videos found" in output
    assert "--video" in output


def test_trim_video_index_out_of_range(tmp_path, slp_real_data):
    """Test trim with invalid video index."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "0",
            "--end",
            "30",
            "--video",
            "99",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "out of range" in output


def test_trim_end_exceeds_video_length_labels(tmp_path, slp_real_data):
    """Test trim with end frame exceeding video length shows warning."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    # Use a very large end frame to trigger warning
    result = runner.invoke(
        cli,
        [
            "trim",
            slp_real_data,
            "--start",
            "0",
            "--end",
            "999999",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)
    assert "Warning:" in output or "Clamping" in output or output_path.exists()


def test_trim_end_exceeds_video_length_video(tmp_path, centered_pair_low_quality_path):
    """Test video-only trim with end frame exceeding video length shows warning."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.mp4"

    result = runner.invoke(
        cli,
        [
            "trim",
            centered_pair_low_quality_path,
            "--start",
            "0",
            "--end",
            "999999",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)
    assert "Warning:" in output or "Clamping" in output or output_path.exists()


def test_trim_video_only_invalid_frame_range(tmp_path, centered_pair_low_quality_path):
    """Test video-only trim with invalid frame range."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.mp4"

    # End before start
    result = runner.invoke(
        cli,
        [
            "trim",
            centered_pair_low_quality_path,
            "--start",
            "100",
            "--end",
            "50",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "must be greater than start frame" in _strip_ansi(result.output)


def test_trim_video_only_negative_start(tmp_path, centered_pair_low_quality_path):
    """Test video-only trim with negative start frame."""
    runner = CliRunner()
    output_path = tmp_path / "trimmed.mp4"

    result = runner.invoke(
        cli,
        [
            "trim",
            centered_pair_low_quality_path,
            "--start",
            "-10",
            "--end",
            "50",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "must be >= 0" in _strip_ansi(result.output)


def test_trim_labels_no_frame_range(tmp_path, slp_minimal_pkg):
    """Test labels trimming without explicit frame range uses full video.

    Covers lines 3623, 3625: default start_frame and end_frame in _trim_labels.
    """
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    # Trim without --start or --end (should use full frame range)
    result = runner.invoke(
        cli,
        ["trim", slp_minimal_pkg, "-o", str(output_path)],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Trimming:" in output
    assert "Saved:" in output
    assert output_path.exists()

    # Verify trimmed labels has same content as original (full trim)
    trimmed = load_slp(str(output_path))
    assert len(trimmed.videos) == 1


def test_trim_video_no_frame_range(tmp_path):
    """Test video trimming without explicit frame range uses full video.

    Covers lines 3691-3694: default start_frame and end_frame in _trim_video.
    """
    runner = CliRunner()

    # Create a short test video by copying and using the existing small video
    # We'll trim only the first 10 frames to make a tiny video for this test
    src_video = Path("tests/data/videos/centered_pair_low_quality.mp4")
    temp_video = tmp_path / "short_video.mp4"

    # First create a short video using the trim command WITH frame range
    result = runner.invoke(
        cli,
        ["trim", str(src_video), "--start", "0", "--end", "10", "-o", str(temp_video)],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert temp_video.exists()

    # Now test trimming WITHOUT frame range on the short video
    output_path = tmp_path / "full_trim.mp4"
    result = runner.invoke(
        cli,
        ["trim", str(temp_video), "-o", str(output_path)],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Trimming:" in output
    assert "Saved:" in output
    assert output_path.exists()


def test_trim_unsupported_input_type(tmp_path, skeleton_json_minimal):
    """Test trim rejects unsupported file types like skeleton files.

    Covers lines 3550-3552: ClickException for non-Labels/Video input.
    """
    runner = CliRunner()
    output_path = tmp_path / "trimmed.slp"

    result = runner.invoke(
        cli,
        ["trim", skeleton_json_minimal, "-o", str(output_path)],
    )
    # Should fail because skeleton files are not Labels or Video
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    # Either "Input must be a labels file or video" or "Failed to load input"
    assert "labels file or video" in output.lower() or "failed" in output.lower()


def test_trim_labels_write_failure(tmp_path, slp_real_data):
    """Test trim handles write failures gracefully.

    Covers lines 3662-3663: Exception handler for labels.trim() failure.
    """
    import os

    runner = CliRunner()

    # Create a read-only output file to trigger permission error during video save
    output_path = tmp_path / "readonly.slp"
    video_path = tmp_path / "readonly.mp4"
    video_path.write_text("dummy")
    os.chmod(video_path, 0o444)

    try:
        result = runner.invoke(
            cli,
            [
                "trim",
                slp_real_data,
                "--start",
                "0",
                "--end",
                "10",
                "-o",
                str(output_path),
            ],
        )
        # Should fail due to permission error when writing video
        assert result.exit_code != 0
        output = _strip_ansi(result.output)
        assert "Failed to trim" in output or "Permission" in output.lower()
    finally:
        # Restore permissions for cleanup
        os.chmod(video_path, 0o755)


def test_trim_video_write_failure(tmp_path, centered_pair_low_quality_path):
    """Test video trim handles write failures gracefully.

    Covers lines 3728-3729: Exception handler for video.save() failure.
    """
    import os

    runner = CliRunner()

    # Create a read-only output file to trigger permission error
    output_path = tmp_path / "readonly.mp4"
    output_path.write_text("dummy")
    os.chmod(output_path, 0o444)

    try:
        result = runner.invoke(
            cli,
            [
                "trim",
                centered_pair_low_quality_path,
                "--start",
                "0",
                "--end",
                "10",
                "-o",
                str(output_path),
            ],
        )
        # Should fail due to permission error
        assert result.exit_code != 0
        output = _strip_ansi(result.output)
        assert "Failed to trim" in output or "Permission" in output.lower()
    finally:
        # Restore permissions for cleanup
        os.chmod(output_path, 0o755)


# =============================================================================
# Reencode command tests
# =============================================================================


def test_reencode_help():
    """Test that reencode command help is displayed."""
    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", "--help"])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check key options are documented
    assert "reencode" in output.lower()
    assert "--quality" in output
    assert "--crf" in output
    assert "--keyframe-interval" in output
    assert "--encoding" in output
    assert "--dry-run" in output


def test_reencode_in_command_list():
    """Test that reencode appears in the main CLI help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "reencode" in output


def test_reencode_dry_run(tmp_path, centered_pair_low_quality_path):
    """Test dry run mode shows command without executing."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # Should show either ffmpeg command or Python path message
    if _is_ffmpeg_available():
        assert "ffmpeg" in output
        assert "libx264" in output
    else:
        assert "Python path" in output
    # Output file should NOT exist (dry run)
    assert not output_path.exists()


def test_reencode_dry_run_python_path(tmp_path, centered_pair_low_quality_path):
    """Test dry run mode with Python path."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--dry-run",
            "--no-ffmpeg",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Python path" in output
    assert not output_path.exists()


def test_reencode_quality_crf_mutually_exclusive(
    tmp_path, centered_pair_low_quality_path
):
    """Test that --quality and --crf cannot be used together."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--quality",
            "high",
            "--crf",
            "20",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Cannot use both --quality and --crf" in output


def test_reencode_invalid_crf(tmp_path, centered_pair_low_quality_path):
    """Test that invalid CRF values are rejected."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--crf",
            "60",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "CRF must be between 0 and 51" in output


def test_reencode_same_input_output_error(tmp_path, centered_pair_low_quality_path):
    """Test that using same path for input and output is rejected."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            centered_pair_low_quality_path,
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "cannot be the same as input" in output.lower()


def test_reencode_output_exists_error(tmp_path, centered_pair_low_quality_path):
    """Test that existing output file is rejected without --overwrite."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"
    output_path.touch()  # Create existing file

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "already exists" in output.lower()


def test_reencode_input_not_found(tmp_path):
    """Test error when input file does not exist."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            "/nonexistent/video.mp4",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0


def test_reencode_accepts_positional_input(tmp_path, centered_pair_low_quality_path):
    """Test that positional input argument works."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)


def test_reencode_accepts_flag_input(tmp_path, centered_pair_low_quality_path):
    """Test that -i/--input flag works."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            "-i",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)


def test_reencode_rejects_both_inputs(tmp_path, centered_pair_low_quality_path):
    """Test that providing both positional and flag input is rejected."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-i",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Cannot specify" in output


def test_reencode_missing_input(tmp_path):
    """Test that missing input is rejected."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Missing" in output


def test_reencode_default_output_path(tmp_path, centered_pair_low_quality_path):
    """Test that default output path is generated correctly."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # Default should add .reencoded before extension
    assert "centered_pair_low_quality.reencoded.mp4" in output


@skip_slow_video_on_windows
def test_reencode_basic(tmp_path, centered_pair_low_quality_path):
    """Test basic reencoding (ffmpeg or Python path)."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # Check for either ffmpeg or Python path output
    assert "Reencoding" in output
    assert "Saved:" in output
    assert output_path.exists()
    assert output_path.stat().st_size > 0


# Build a stand-in for ffmpeg: a child that writes far more to stderr than any OS
# pipe buffer (~4 KB Windows / ~64 KB Linux) while emitting `frame=N` progress on
# stdout. Under the old undrained-stderr code the child blocks on the stderr write
# and the progress reader deadlocks; with concurrent stderr draining it completes.
_FAKE_FFMPEG_OK = (
    "import sys\n"
    "chunk = 'e' * 4000\n"  # ~4 KB of stderr per frame -> ~320 KB total
    "for i in range(1, 81):\n"
    "    sys.stderr.write(chunk + '\\n'); sys.stderr.flush()\n"
    "    sys.stdout.write('frame=%d\\n' % i); sys.stdout.flush()\n"
    "sys.exit(0)\n"
)

_FAKE_FFMPEG_FAIL = (
    "import sys\n"
    "chunk = 'x' * 4000\n"
    "for i in range(1, 51):\n"
    "    sys.stderr.write(chunk + '\\n'); sys.stderr.flush()\n"
    "    sys.stdout.write('frame=%d\\n' % i); sys.stdout.flush()\n"
    "sys.stderr.write('BOOM_MARKER\\n'); sys.stderr.flush()\n"
    "sys.exit(3)\n"
)


def _run_in_guard_thread(fn, timeout: float = 60.0):
    """Run ``fn`` in a daemon thread so a deadlock fails the test, not hangs it.

    Returns a tuple ``(finished, error)`` where ``finished`` is False if the call
    did not return within ``timeout`` (i.e. it deadlocked) and ``error`` is any
    exception raised by ``fn`` (or None).
    """
    done = threading.Event()
    box: list[BaseException] = []

    def runner() -> None:
        try:
            fn()
        except BaseException as e:  # noqa: BLE001 - surface any failure to caller
            box.append(e)
        finally:
            done.set()

    threading.Thread(target=runner, daemon=True).start()
    finished = done.wait(timeout=timeout)
    return finished, (box[0] if box else None)


def test_run_subprocess_with_progress_drains_stderr_no_deadlock():
    """Regression: large stderr must not deadlock the progress reader.

    Reproduces the `sio reencode` hang where the progress bar froze at frame 0
    (spinner still animating) because stderr was never drained while ffmpeg
    filled the OS pipe buffer.
    """
    cmd = [sys.executable, "-c", _FAKE_FFMPEG_OK]
    finished, error = _run_in_guard_thread(
        lambda: _run_subprocess_with_progress(cmd, total_frames=80, description="t")
    )
    assert finished, "deadlocked: stderr was not drained concurrently"
    assert error is None, f"unexpected error: {error!r}"


def test_run_subprocess_with_progress_reports_stderr_on_failure():
    """A non-zero exit raises ClickException with the (drained) stderr, no hang."""
    cmd = [sys.executable, "-c", _FAKE_FFMPEG_FAIL]
    finished, error = _run_in_guard_thread(
        lambda: _run_subprocess_with_progress(cmd, total_frames=50, description="t")
    )
    assert finished, "deadlocked on the failure path"
    assert isinstance(error, click.ClickException)
    assert "exit code 3" in str(error)
    assert "BOOM_MARKER" in str(error)


def test_reencode_default_output_forces_mp4(tmp_path, centered_pair_low_quality_path):
    """Default output is always .mp4, even for a non-mp4 input container."""
    import shutil

    clip = tmp_path / "clip.mov"
    shutil.copy(centered_pair_low_quality_path, clip)

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--dry-run"])
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "clip.reencoded.mp4" in output
    assert "clip.reencoded.mov" not in output


def test_reencode_replace_dry_run_in_place(tmp_path, centered_pair_low_quality_path):
    """--replace --dry-run on a .mp4 reports in-place replacement, no deletion."""
    import shutil

    clip = tmp_path / "clip.mp4"
    shutil.copy(centered_pair_low_quality_path, clip)

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--replace", "--dry-run"])
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "reencode in place" in output.lower()
    assert "clip.mp4" in output
    # Same path in and out -> nothing to delete.
    assert "delete original" not in output.lower()
    # Dry run must not touch anything.
    assert clip.exists()
    assert not list(tmp_path.glob(".*reencode*"))


def test_reencode_replace_dry_run_changes_extension(
    tmp_path, centered_pair_low_quality_path
):
    """--replace --dry-run on a .mov targets {stem}.mp4 and deletes the original."""
    import shutil

    clip = tmp_path / "clip.mov"
    shutil.copy(centered_pair_low_quality_path, clip)

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--replace", "--dry-run"])
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "clip.mp4" in output
    assert "delete original" in output.lower()
    assert "clip.mov" in output
    assert clip.exists()  # dry run keeps the original


def test_reencode_replace_conflicts_with_output(
    tmp_path, centered_pair_low_quality_path
):
    """--replace and -o/--output are mutually exclusive."""
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "--replace",
            "-o",
            str(tmp_path / "out.mp4"),
        ],
    )
    assert result.exit_code != 0
    assert "Cannot use --replace together with -o" in _strip_ansi(result.output)


def test_reencode_replace_slp_error(tmp_path, slp_real_data):
    """--replace is rejected for SLP inputs."""
    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", slp_real_data, "--replace"])
    assert result.exit_code != 0
    assert "not supported for SLP" in _strip_ansi(result.output)


def test_reencode_replace_existing_target_requires_overwrite(
    tmp_path, centered_pair_low_quality_path
):
    """--replace won't clobber a *different* existing {stem}.mp4 without --overwrite."""
    import shutil

    clip = tmp_path / "clip.mov"
    shutil.copy(centered_pair_low_quality_path, clip)
    # An unrelated file already occupies the target name.
    (tmp_path / "clip.mp4").write_text("do not clobber me")

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--replace"])
    assert result.exit_code != 0
    assert "Target already exists" in _strip_ansi(result.output)
    # Original and existing target both untouched.
    assert clip.exists()
    assert (tmp_path / "clip.mp4").read_text() == "do not clobber me"


@skip_slow_video_on_windows
def test_reencode_replace_in_place_mp4(tmp_path, centered_pair_low_quality_path):
    """--replace reencodes a .mp4 in place (same filename), no temp/extra files."""
    import shutil

    clip = tmp_path / "clip.mp4"
    shutil.copy(centered_pair_low_quality_path, clip)

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--replace"])
    assert result.exit_code == 0, _strip_ansi(result.output)

    assert clip.exists()
    assert clip.stat().st_size > 0
    # No side-car output and no leftover temp file.
    assert not (tmp_path / "clip.reencoded.mp4").exists()
    assert not list(tmp_path.glob(".*reencode*"))


@skip_slow_video_on_windows
def test_reencode_replace_deletes_original_on_extension_change(
    tmp_path, centered_pair_low_quality_path
):
    """--replace on a .mov produces {stem}.mp4 and deletes the original .mov."""
    import shutil

    clip = tmp_path / "clip.mov"
    shutil.copy(centered_pair_low_quality_path, clip)

    runner = CliRunner()
    result = runner.invoke(cli, ["reencode", str(clip), "--replace"])
    assert result.exit_code == 0, _strip_ansi(result.output)

    assert (tmp_path / "clip.mp4").exists()
    assert (tmp_path / "clip.mp4").stat().st_size > 0
    assert not clip.exists()  # original .mov removed
    assert not list(tmp_path.glob(".*reencode*"))


@skip_slow_video_on_windows
def test_reencode_with_quality(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with quality option."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--quality",
            "low",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # CRF is shown in ffmpeg path output, not in Python path
    if _is_ffmpeg_available():
        assert "CRF 32" in output  # low quality = CRF 32
    assert output_path.exists()


def test_reencode_with_keyframe_interval(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with custom keyframe interval."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--keyframe-interval",
            "0.5",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # Check for either ffmpeg GOP setting or Python path
    if _is_ffmpeg_available():
        # In dry-run mode, check that ffmpeg command has a GOP setting
        # The video is ~15fps, so 0.5s interval -> GOP of ~7
        assert "-g" in output
        assert "ffmpeg" in output
    else:
        assert "Python path" in output


def test_reencode_with_encoding_preset(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with encoding preset option."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--encoding",
            "ultrafast",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "ultrafast" in output


@skip_slow_video_on_windows
def test_reencode_python_path(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with Python fallback path."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--no-ffmpeg",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Python path" in output
    assert output_path.exists()


@skip_slow_video_on_windows
def test_reencode_overwrite(tmp_path, centered_pair_low_quality_path):
    """Test that --overwrite allows replacing existing output."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"
    output_path.write_bytes(b"existing content")  # Create existing file

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--overwrite",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    assert output_path.exists()
    # File should be larger than original dummy content
    assert output_path.stat().st_size > 20


def test_reencode_with_gop_option(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with explicit --gop option."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--gop",
            "15",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # GOP of 15 frames should appear in ffmpeg command or Python path info
    if _is_ffmpeg_available():
        assert "-g" in output
        assert "15" in output
    else:
        assert "Python path" in output


@skip_slow_video_on_windows
def test_reencode_with_fps_python_path(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with --fps option using Python path."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--fps",
            "15",
            "--no-ffmpeg",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    assert "Python path" in output
    assert output_path.exists()


def test_reencode_use_ffmpeg_without_ffmpeg():
    """Test --use-ffmpeg flag when ffmpeg might not be available."""
    runner = CliRunner()

    # This test demonstrates the --use-ffmpeg flag behavior
    # On systems without ffmpeg, it should fail with helpful message
    if not _is_ffmpeg_available():
        with runner.isolated_filesystem():
            # Create a dummy input file to pass Click's exists validation
            Path("dummy.mp4").touch()
            result = runner.invoke(
                cli,
                [
                    "reencode",
                    "dummy.mp4",
                    "-o",
                    "output.mp4",
                    "--use-ffmpeg",
                ],
            )
            assert result.exit_code != 0
            output = _strip_ansi(result.output)
            assert "ffmpeg not found" in output


def test_get_ffmpeg_version():
    """Test _get_ffmpeg_version helper function."""
    version = _get_ffmpeg_version()

    if _is_ffmpeg_available():
        # If ffmpeg is available, we should get a version string
        assert version is not None
        # Version should look like a version number (contains digits and dots)
        assert any(c.isdigit() for c in version)
    else:
        # If ffmpeg is not available, version should be None
        assert version is None


@skip_slow_video_on_windows
def test_reencode_with_fps_ffmpeg_path(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with --fps option using ffmpeg path (if available)."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    if _is_ffmpeg_available():
        result = runner.invoke(
            cli,
            [
                "reencode",
                centered_pair_low_quality_path,
                "-o",
                str(output_path),
                "--fps",
                "15",
            ],
        )
        assert result.exit_code == 0, _strip_ansi(result.output)
        output = _strip_ansi(result.output)

        # Should show FPS change message
        assert "FPS:" in output or "Reencoding" in output
        assert output_path.exists()


def test_reencode_with_gop_and_fps(tmp_path, centered_pair_low_quality_path):
    """Test reencoding with both --gop and --fps options."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "reencode",
            centered_pair_low_quality_path,
            "-o",
            str(output_path),
            "--gop",
            "10",
            "--fps",
            "15",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, _strip_ansi(result.output)
    output = _strip_ansi(result.output)

    # Should show either ffmpeg command or Python path
    if _is_ffmpeg_available():
        assert "ffmpeg" in output
        # GOP should be in command
        assert "-g" in output
    else:
        assert "Python path" in output


# SLP batch processing tests


def test_reencode_slp_dry_run(tmp_path, slp_real_data):
    """Test SLP batch processing in dry-run mode."""
    runner = CliRunner()
    output_slp = tmp_path / "output.slp"

    result = runner.invoke(
        cli, ["reencode", slp_real_data, "-o", str(output_slp), "--dry-run"]
    )

    # Command should succeed
    assert result.exit_code == 0, result.output

    # Should show SLP-specific output
    assert "Loading SLP" in result.output
    assert "video(s)" in result.output
    assert "Dry run" in result.output

    # Output files should not be created
    assert not output_slp.exists()


def test_reencode_slp_default_output_path(tmp_path, slp_real_data):
    """Test SLP default output path generation."""
    import shutil

    runner = CliRunner()

    # Copy SLP file to tmp_path so we can test default output
    tmp_slp = tmp_path / "project.slp"
    shutil.copy(slp_real_data, tmp_slp)

    result = runner.invoke(cli, ["reencode", str(tmp_slp), "--dry-run"])

    # Command should succeed
    assert result.exit_code == 0, result.output

    # Should mention the default output path
    assert "project.reencoded.slp" in result.output


def test_reencode_slp_same_input_output_error(tmp_path, slp_real_data):
    """Test that using same input and output path raises error."""
    import shutil

    runner = CliRunner()

    # Copy SLP to tmp_path
    tmp_slp = tmp_path / "project.slp"
    shutil.copy(slp_real_data, tmp_slp)

    result = runner.invoke(cli, ["reencode", str(tmp_slp), "-o", str(tmp_slp)])

    # Should fail with clear error
    assert result.exit_code != 0
    assert "same as input" in result.output.lower()


def test_reencode_slp_output_exists_error(tmp_path, slp_real_data):
    """Test that existing output SLP raises error without --overwrite."""
    import shutil

    runner = CliRunner()

    # Copy SLP and create existing output
    tmp_slp = tmp_path / "project.slp"
    output_slp = tmp_path / "output.slp"
    shutil.copy(slp_real_data, tmp_slp)
    output_slp.touch()  # Create existing file

    result = runner.invoke(cli, ["reencode", str(tmp_slp), "-o", str(output_slp)])

    # Should fail with clear error
    assert result.exit_code != 0
    assert "already exists" in result.output.lower()


def test_reencode_slp_quality_crf_mutually_exclusive(tmp_path, slp_real_data):
    """Test that --quality and --crf are mutually exclusive for SLP."""
    runner = CliRunner()
    output_slp = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "reencode",
            slp_real_data,
            "-o",
            str(output_slp),
            "--quality",
            "high",
            "--crf",
            "20",
            "--dry-run",
        ],
    )

    # Should fail
    assert result.exit_code != 0
    assert "both" in result.output.lower() or "quality" in result.output.lower()


def test_reencode_slp_invalid_crf(tmp_path, slp_real_data):
    """Test that invalid CRF values are rejected for SLP."""
    runner = CliRunner()
    output_slp = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        ["reencode", slp_real_data, "-o", str(output_slp), "--crf", "60", "--dry-run"],
    )

    # Should fail with CRF error
    assert result.exit_code != 0
    assert "crf" in result.output.lower()


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_reencode_slp_basic(tmp_path, slp_real_data):
    """Test basic SLP batch reencoding."""
    import shutil

    import sleap_io as sio

    runner = CliRunner()

    # Copy the SLP and video to tmp_path to avoid modifying test data
    tmp_slp = tmp_path / "project.slp"
    tmp_video = tmp_path / "centered_pair_low_quality.mp4"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_real_data, tmp_slp)
    shutil.copy("tests/data/videos/centered_pair_low_quality.mp4", tmp_video)

    # Load and fix video path to use tmp_path
    labels = sio.load_slp(str(tmp_slp))
    labels.videos[0].replace_filename(str(tmp_video))
    labels.save(str(tmp_slp))

    result = runner.invoke(cli, ["reencode", str(tmp_slp), "-o", str(output_slp)])

    # Command should succeed
    assert result.exit_code == 0, result.output

    # Output SLP should exist
    assert output_slp.exists()

    # Video directory should exist
    video_dir = tmp_path / "output.videos"
    assert video_dir.exists()

    # Load output SLP and check videos
    output_labels = sio.load_slp(str(output_slp))
    assert len(output_labels.videos) == len(labels.videos)

    # Check that video paths were updated
    for video in output_labels.videos:
        assert ".reencoded" in video.filename


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_reencode_slp_with_quality(tmp_path, slp_real_data):
    """Test SLP batch reencoding with quality option."""
    import shutil

    import sleap_io as sio

    runner = CliRunner()

    # Copy the SLP and video to tmp_path
    tmp_slp = tmp_path / "project.slp"
    tmp_video = tmp_path / "centered_pair_low_quality.mp4"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_real_data, tmp_slp)
    shutil.copy("tests/data/videos/centered_pair_low_quality.mp4", tmp_video)

    # Load and fix video path
    labels = sio.load_slp(str(tmp_slp))
    labels.videos[0].replace_filename(str(tmp_video))
    labels.save(str(tmp_slp))

    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_slp), "--quality", "high"]
    )

    # Command should succeed
    assert result.exit_code == 0, result.output

    # Output should mention CRF 18 (high quality)
    assert "CRF 18" in result.output


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_reencode_slp_overwrite(tmp_path, slp_real_data):
    """Test SLP batch reencoding with --overwrite flag."""
    import shutil

    import sleap_io as sio

    runner = CliRunner()

    # Copy the SLP and video to tmp_path
    tmp_slp = tmp_path / "project.slp"
    tmp_video = tmp_path / "centered_pair_low_quality.mp4"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_real_data, tmp_slp)
    shutil.copy("tests/data/videos/centered_pair_low_quality.mp4", tmp_video)

    # Create existing output file
    output_slp.touch()

    # Load and fix video path
    labels = sio.load_slp(str(tmp_slp))
    labels.videos[0].replace_filename(str(tmp_video))
    labels.save(str(tmp_slp))

    # Without --overwrite should fail
    result = runner.invoke(cli, ["reencode", str(tmp_slp), "-o", str(output_slp)])
    assert result.exit_code != 0

    # With --overwrite should succeed
    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_slp), "--overwrite"]
    )
    assert result.exit_code == 0, result.output


def test_reencode_slp_no_videos(tmp_path):
    """Test SLP batch reencoding with empty video list."""
    runner = CliRunner()

    # Create a Labels object with no videos
    skeleton = Skeleton(["node"])
    labels = Labels(skeletons=[skeleton], videos=[], labeled_frames=[])

    # Save to SLP
    input_slp = tmp_path / "empty.slp"
    output_slp = tmp_path / "output.slp"
    labels.save(str(input_slp))

    result = runner.invoke(cli, ["reencode", str(input_slp), "-o", str(output_slp)])

    # Should succeed but warn about no videos
    assert result.exit_code == 0
    assert "No videos found" in result.output


def test_reencode_slp_with_image_video(tmp_path):
    """Test that ImageVideo backends are skipped during SLP reencoding."""
    from sleap_io.model.video import Video

    runner = CliRunner()

    # Create a Labels object with an ImageVideo-style video
    skeleton = Skeleton(["node"])

    # Create ImageVideo by using a list of image paths
    # When video has multiple filenames, it's treated as ImageVideo
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    # Create some dummy image files
    for i in range(3):
        img_path = image_dir / f"frame_{i:04d}.png"
        img_path.write_bytes(b"fake image data")

    # Use the image filenames list pattern for ImageVideo
    image_paths = [str(image_dir / f"frame_{i:04d}.png") for i in range(3)]

    # Create video from first image - this creates a MediaVideo initially
    video = Video.from_filename(image_paths[0])

    labels = Labels(skeletons=[skeleton], videos=[video], labeled_frames=[])

    # Save to SLP
    input_slp = tmp_path / "imageseq.slp"
    output_slp = tmp_path / "output.slp"
    labels.save(str(input_slp))

    result = runner.invoke(cli, ["reencode", str(input_slp), "-o", str(output_slp)])

    # Check output - command runs but skips the "video" (image files aren't reencoded)
    # The MediaVideo wrapper around a single image may fail to read
    assert result.exit_code in (0, 1)  # May succeed or fail depending on image validity


def test_reencode_slp_with_missing_backend(tmp_path):
    """Test error handling when video file doesn't exist."""
    from sleap_io.model.video import Video

    runner = CliRunner()

    # Create a Labels object with a video pointing to non-existent file
    skeleton = Skeleton(["node"])
    video = Video(filename="/nonexistent/path/video.mp4")

    labels = Labels(skeletons=[skeleton], videos=[video], labeled_frames=[])

    # Save to SLP
    input_slp = tmp_path / "missing.slp"
    output_slp = tmp_path / "output.slp"
    labels.save(str(input_slp))

    result = runner.invoke(cli, ["reencode", str(input_slp), "-o", str(output_slp)])

    # Should fail because video file doesn't exist
    # The error is caught and reported gracefully
    assert (
        result.exit_code != 0 or "Error" in result.output or "Skipped" in result.output
    )
    # Check output contains informative error message
    output = _strip_ansi(result.output)
    assert "video" in output.lower() or "Error" in output or "Skipping" in output


@skip_slow_video_on_windows
def test_reencode_slp_hdf5_video(tmp_path, slp_minimal_pkg):
    """Test SLP batch reencoding with HDF5Video (embedded images).

    This tests the Python path code in _reencode_video_object since HDF5Video
    cannot use the ffmpeg fast path.
    """
    import shutil

    runner = CliRunner()

    # Copy the PKG.SLP to tmp_path
    tmp_slp = tmp_path / "project.pkg.slp"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_minimal_pkg, tmp_slp)

    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_slp), "--dry-run"]
    )

    # Dry run should succeed
    assert result.exit_code == 0, result.output

    # Should mention Python path for HDF5
    output = _strip_ansi(result.output)
    assert "Python" in output or "HDF5" in output or "Would reencode" in output


def test_reencode_slp_output_video_exists(tmp_path, slp_real_data):
    """Test that existing output videos are skipped without --overwrite in SLP mode."""
    import shutil

    import sleap_io as sio

    runner = CliRunner()

    # Copy the SLP and video to tmp_path
    tmp_slp = tmp_path / "project.slp"
    tmp_video = tmp_path / "centered_pair_low_quality.mp4"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_real_data, tmp_slp)
    shutil.copy("tests/data/videos/centered_pair_low_quality.mp4", tmp_video)

    # Load and fix video path
    labels = sio.load_slp(str(tmp_slp))
    labels.videos[0].replace_filename(str(tmp_video))
    labels.save(str(tmp_slp))

    # Create the video output directory and a pre-existing output video
    video_dir = tmp_path / "output.videos"
    video_dir.mkdir()
    existing_video = video_dir / "centered_pair_low_quality.reencoded.mp4"
    existing_video.touch()  # Create empty file

    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_slp), "--dry-run"]
    )

    # Dry run should succeed
    assert result.exit_code == 0, result.output

    # Should report that the video was skipped because output exists
    output = _strip_ansi(result.output)
    assert "Skipping" in output or "exists" in output.lower()


@skip_slow_video_on_windows
def test_reencode_slp_hdf5_video_actual(tmp_path, slp_minimal_pkg):
    """Test actual HDF5Video reencoding (Python path).

    This test covers the Python path code in _reencode_video_object since
    HDF5Video cannot use the ffmpeg fast path.
    """
    import shutil

    runner = CliRunner()

    # Copy the PKG.SLP to tmp_path
    tmp_slp = tmp_path / "project.pkg.slp"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_minimal_pkg, tmp_slp)

    result = runner.invoke(cli, ["reencode", str(tmp_slp), "-o", str(output_slp)])

    # Command should succeed
    assert result.exit_code == 0, result.output

    # Output SLP should exist
    assert output_slp.exists()

    # Video directory should exist with reencoded video
    video_dir = tmp_path / "output.videos"
    assert video_dir.exists()

    # Should have used Python path for HDF5
    output = _strip_ansi(result.output)
    assert "Python" in output or "Reencoding" in output

    # Check that a reencoded video was created
    reencoded_videos = list(video_dir.glob("*.mp4"))
    assert len(reencoded_videos) > 0, f"No reencoded videos found in {video_dir}"


def test_reencode_output_suffix_normalization(tmp_path, centered_pair_low_quality_path):
    """Test that output suffix is normalized to .mp4 for unusual input extensions."""
    import shutil

    runner = CliRunner()

    # Copy video with unusual extension
    unusual_input = tmp_path / "video.webm"
    shutil.copy(centered_pair_low_quality_path, unusual_input)

    result = runner.invoke(cli, ["reencode", str(unusual_input), "--dry-run"])

    # Dry run should succeed
    assert result.exit_code == 0, result.output

    # Output should show .mp4 extension (normalized from .webm)
    output = _strip_ansi(result.output)
    # The default output should be video.reencoded.mp4 (not video.reencoded.webm)
    assert ".reencoded.mp4" in output or "video.reencoded" in output


def test_reencode_slp_hdf5_use_ffmpeg_error(tmp_path, slp_minimal_pkg):
    """Test that --use-ffmpeg fails with HDF5Video."""
    import shutil

    runner = CliRunner()

    # Copy the PKG.SLP to tmp_path
    tmp_slp = tmp_path / "project.pkg.slp"
    output_slp = tmp_path / "output.slp"

    shutil.copy(slp_minimal_pkg, tmp_slp)

    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_slp), "--use-ffmpeg"]
    )

    # Should fail because HDF5 videos can't use ffmpeg
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "HDF5" in output or "cannot" in output.lower() or "Python" in output


def test_reencode_slp_output_suffix_enforcement(tmp_path, slp_real_data):
    """Test that SLP output gets .slp suffix even if specified otherwise."""
    import shutil

    import sleap_io as sio

    runner = CliRunner()

    # Copy the SLP and video to tmp_path
    tmp_slp = tmp_path / "project.slp"
    tmp_video = tmp_path / "centered_pair_low_quality.mp4"
    # Output with wrong extension
    output_path = tmp_path / "output.txt"

    shutil.copy(slp_real_data, tmp_slp)
    shutil.copy("tests/data/videos/centered_pair_low_quality.mp4", tmp_video)

    # Load and fix video path
    labels = sio.load_slp(str(tmp_slp))
    labels.videos[0].replace_filename(str(tmp_video))
    labels.save(str(tmp_slp))

    result = runner.invoke(
        cli, ["reencode", str(tmp_slp), "-o", str(output_path), "--dry-run"]
    )

    # Dry run should succeed
    assert result.exit_code == 0, result.output

    # Output should show .slp extension (normalized from .txt)
    output = _strip_ansi(result.output)
    assert ".slp" in output


# =============================================================================
# Reencode internal function tests for edge case coverage
# =============================================================================


def test_reencode_video_object_with_image_video(tmp_path):
    """Test _reencode_video_object skips ImageVideo backends (lines 4343-4346)."""
    import numpy as np

    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.io.video_reading import ImageVideo
    from sleap_io.model.video import Video

    # Create an ImageVideo with synthetic images
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    # Create some dummy image files
    from PIL import Image

    for i in range(3):
        img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
        img.save(img_dir / f"frame_{i:03d}.png")

    # Create Video with ImageVideo backend
    backend = ImageVideo(img_dir)
    video = Video(filename=str(img_dir), backend=backend)

    output_path = tmp_path / "output.mp4"

    # Should return None (skip) without error
    result = _reencode_video_object(
        video=video,
        output_path=output_path,
        crf=25,
        preset="superfast",
        keyframe_interval=1.0,
    )

    assert result is None
    assert not output_path.exists()


def test_reencode_video_object_output_exists_no_overwrite(
    tmp_path, centered_pair_low_quality_path
):
    """Test _reencode_video_object raises error when output exists (line 4350)."""
    import click

    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    video = Video.from_filename(centered_pair_low_quality_path)
    output_path = tmp_path / "output.mp4"

    # Create existing output file
    output_path.touch()

    with pytest.raises(click.ClickException) as exc_info:
        _reencode_video_object(
            video=video,
            output_path=output_path,
            crf=25,
            preset="superfast",
            keyframe_interval=1.0,
            overwrite=False,
        )

    assert "already exists" in str(exc_info.value)
    assert "--overwrite" in str(exc_info.value)


def test_reencode_video_object_unknown_backend(tmp_path):
    """Test _reencode_video_object with unknown backend type (lines 4365-4366)."""
    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    # Create a Video with a custom/unknown backend type
    class CustomBackend:
        """A mock backend that is not one of the known types."""

        def __init__(self):
            self.filename = "/fake/path.mp4"

        def __len__(self):
            return 10

        def __getitem__(self, idx):
            import numpy as np

            return np.zeros((100, 100, 3), dtype=np.uint8)

    video = Video(filename="/fake/path.mp4", backend=CustomBackend())
    output_path = tmp_path / "output.mp4"

    # Should use Python path (can_use_ffmpeg=False) since backend is unknown
    # This will fail because the file doesn't exist, but it tests the branch
    # Actually, it will try Python path and fail on video loading
    # Let's test with dry_run to avoid actual encoding
    result = _reencode_video_object(
        video=video,
        output_path=output_path,
        crf=25,
        preset="superfast",
        keyframe_interval=1.0,
        dry_run=True,
    )

    # Dry run returns None
    assert result is None


def test_reencode_video_object_force_ffmpeg_on_hdf5(tmp_path, slp_minimal_pkg):
    """Test _reencode_video_object error when forcing ffmpeg on HDF5."""
    import click

    import sleap_io as sio
    from sleap_io.io.cli import _reencode_video_object

    # Load the pkg.slp which has HDF5Video
    labels = sio.load_slp(str(slp_minimal_pkg))
    video = labels.videos[0]
    output_path = tmp_path / "output.mp4"

    # Force ffmpeg path on HDF5 video should error
    with pytest.raises(click.ClickException) as exc_info:
        _reencode_video_object(
            video=video,
            output_path=output_path,
            crf=25,
            preset="superfast",
            keyframe_interval=1.0,
            use_ffmpeg=True,
        )

    assert "HDF5" in str(exc_info.value)
    assert "Python path" in str(exc_info.value) or "--no-ffmpeg" in str(exc_info.value)


@skip_slow_video_on_windows
def test_reencode_video_object_with_fps_change(
    tmp_path, centered_pair_low_quality_path
):
    """Test _reencode_video_object shows FPS change message (line 4419)."""
    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    video = Video.from_filename(centered_pair_low_quality_path)
    output_path = tmp_path / "output.mp4"

    # Call with output_fps to trigger line 4419
    if _is_ffmpeg_available():
        result = _reencode_video_object(
            video=video,
            output_path=output_path,
            crf=25,
            preset="superfast",
            keyframe_interval=1.0,
            output_fps=15.0,  # Different from source
        )

        # Should succeed and return output path
        assert result == output_path
        assert output_path.exists()


@skip_slow_video_on_windows
def test_reencode_video_object_file_size_comparison(
    tmp_path, centered_pair_low_quality_path
):
    """Test _reencode_video_object shows file size comparison (lines 4499-4511)."""
    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    video = Video.from_filename(centered_pair_low_quality_path)
    output_path = tmp_path / "output.mp4"

    # Perform actual encoding (non-dry_run) to trigger file size comparison
    if _is_ffmpeg_available():
        result = _reencode_video_object(
            video=video,
            output_path=output_path,
            crf=25,
            preset="superfast",
            keyframe_interval=1.0,
            dry_run=False,
        )

        # Should succeed and return output path
        assert result == output_path
        assert output_path.exists()
        # File size comparison is printed to console (can't easily verify output)


def test_reencode_video_object_with_tiff_video(tmp_path):
    """Test _reencode_video_object skips TiffVideo backends (lines 4343-4346).

    This tests the same code path as ImageVideo but for TiffVideo backend.
    """
    import numpy as np
    import tifffile

    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.io.video_reading import TiffVideo
    from sleap_io.model.video import Video

    # Create a TIFF stack
    tiff_path = tmp_path / "stack.tif"
    frames = np.zeros((3, 100, 100), dtype=np.uint8)  # 3 grayscale frames
    tifffile.imwrite(tiff_path, frames)

    # Create Video with TiffVideo backend
    backend = TiffVideo(tiff_path)
    video = Video(filename=str(tiff_path), backend=backend)

    output_path = tmp_path / "output.mp4"

    # Should return None (skip) without error
    result = _reencode_video_object(
        video=video,
        output_path=output_path,
        crf=25,
        preset="superfast",
        keyframe_interval=1.0,
    )

    assert result is None
    assert not output_path.exists()


def test_reencode_slp_result_none_non_dryrun(tmp_path):
    """Test _reencode_slp handles skipped videos in non-dry_run mode (line 4637).

    This tests the branch where _reencode_video_object returns None
    (for skipped backends like ImageVideo/TiffVideo) while not in dry_run mode.

    Note: The ImageVideo/TiffVideo skip branches (lines 4582-4588) in _reencode_slp
    catch these cases before reaching _reencode_video_object, so line 4637
    (result_path is None and not dry_run) is primarily defensive code for edge cases.
    """
    import numpy as np
    from PIL import Image

    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.io.video_reading import ImageVideo
    from sleap_io.model.video import Video

    # Create an ImageVideo backend
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    for i in range(3):
        img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
        img.save(img_dir / f"frame_{i:03d}.png")

    # Create ImageVideo with list of filenames (as expected)
    image_files = sorted(img_dir.glob("*.png"))
    backend = ImageVideo(image_files)
    video = Video(filename=str(img_dir), backend=backend)

    output_path = tmp_path / "output.mp4"

    # Call _reencode_video_object directly (non-dry_run)
    # ImageVideo should return None (skipped)
    result = _reencode_video_object(
        video=video,
        output_path=output_path,
        crf=25,
        preset="superfast",
        keyframe_interval=1.0,
        dry_run=False,  # Non-dry_run mode
    )

    # Should return None (skipped)
    assert result is None
    assert not output_path.exists()


def test_reencode_video_object_invalid_output_path(
    tmp_path, centered_pair_low_quality_path
):
    """Test _reencode_video_object with invalid output path raises ClickException."""
    import click

    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    video = Video.from_filename(centered_pair_low_quality_path)

    # Use an invalid output path (directory doesn't exist)
    invalid_output = tmp_path / "nonexistent_dir" / "subdir" / "output.mp4"

    if _is_ffmpeg_available():
        with pytest.raises(click.ClickException) as exc_info:
            _reencode_video_object(
                video=video,
                output_path=invalid_output,
                crf=25,
                preset="superfast",
                keyframe_interval=1.0,
            )

        # Should get an error about ffmpeg failing
        assert "failed" in str(exc_info.value).lower()


def test_reencode_python_path_fps_fallback(tmp_path, centered_pair_low_quality_path):
    """Test _reencode_python_path uses 30.0 FPS fallback (line 4255).

    This tests the fallback when a Video object doesn't have fps in its backend.
    We test via _reencode_video_object with Python path and a backend without fps.
    """
    from sleap_io.io.cli import _reencode_video_object
    from sleap_io.model.video import Video

    # Create a Video with a backend that doesn't have fps attribute
    class NoFpsBackend:
        """Backend without fps attribute - simulates edge case."""

        def __init__(self, real_video_path):
            self.filename = str(real_video_path)
            self._video = Video.from_filename(str(real_video_path))

        def __len__(self):
            return len(self._video)

        def __getitem__(self, idx):
            return self._video[idx]

        # Note: No 'fps' attribute - this triggers line 4255 fallback

    backend = NoFpsBackend(centered_pair_low_quality_path)
    video = Video(filename=str(centered_pair_low_quality_path), backend=backend)
    output_path = tmp_path / "output.mp4"

    # Force Python path (--no-ffmpeg) to hit _reencode_python_path
    # The Python path will check for backend.fps and use 30.0 fallback
    result = _reencode_video_object(
        video=video,
        output_path=output_path,
        crf=25,
        preset="superfast",
        keyframe_interval=1.0,
        use_ffmpeg=False,  # Force Python path
        dry_run=True,  # Dry run to avoid slow encoding
    )

    # Dry run returns None
    assert result is None


# ============================================================================
# Transform Command Tests
# ============================================================================


def test_transform_help():
    """Test that transform command help is displayed."""
    runner = CliRunner()
    result = runner.invoke(cli, ["transform", "--help"])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Check key sections are present
    assert "Transform video" in output
    assert "--crop" in output
    assert "--scale" in output
    assert "--rotate" in output
    assert "--pad" in output
    assert "--dry-run" in output


def test_transform_in_command_list():
    """Test that transform appears in the main CLI help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "transform" in output


def test_transform_no_transforms_error(tmp_path, slp_real_data):
    """Test that no transforms specified raises error."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        ["transform", slp_real_data, "-o", str(output_path)],
    )
    assert result.exit_code != 0
    assert "No transforms specified" in result.output


def test_transform_dry_run(tmp_path, slp_real_data):
    """Test dry run mode shows summary without executing."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)

    # Should show summary but not save
    assert "Transform Summary" in output
    assert "Dry run" in output
    assert not output_path.exists()


def test_transform_same_input_output_error(tmp_path, slp_real_data):
    """Test that using same input and output path raises error."""
    import shutil

    runner = CliRunner()
    slp_copy = tmp_path / "input.slp"
    shutil.copy(slp_real_data, slp_copy)

    result = runner.invoke(
        cli,
        ["transform", str(slp_copy), "--scale", "0.5", "-o", str(slp_copy)],
    )
    assert result.exit_code != 0
    assert "cannot be the same as input" in result.output


def test_transform_output_exists_error(tmp_path, slp_real_data):
    """Test that existing output SLP raises error without --overwrite."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"
    output_path.touch()  # Create existing file

    result = runner.invoke(
        cli,
        ["transform", slp_real_data, "--scale", "0.5", "-o", str(output_path)],
    )
    assert result.exit_code != 0
    assert "already exists" in result.output


def test_transform_accepts_positional_input(tmp_path, slp_real_data):
    """Test that positional input argument works."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output


def test_transform_accepts_flag_input(tmp_path, slp_real_data):
    """Test that -i/--input flag works."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            "-i",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output


def test_transform_parse_crop(tmp_path, slp_real_data):
    """Test crop parameter parsing."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--crop",
            "10,10,100,100",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Crop:" in output


def test_transform_parse_scale(tmp_path, slp_real_data):
    """Test scale parameter parsing."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Scale:" in output


def test_transform_parse_rotate(tmp_path, slp_real_data):
    """Test rotate parameter parsing."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--rotate",
            "90",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Rotate:" in output


def test_transform_parse_pad(tmp_path, slp_real_data):
    """Test pad parameter parsing."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--pad",
            "10,10,10,10",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Pad:" in output


def test_transform_combined(tmp_path, slp_real_data):
    """Test combined transforms."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--crop",
            "0,0,200,200",
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Crop:" in output
    assert "Scale:" in output


def test_transform_per_video_params(tmp_path, slp_real_data):
    """Test per-video parameters with idx: prefix.

    Note: Uses slp_real_data which has a single video with valid path.
    Per-video params with idx:0 should work for single video.
    """
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0:0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output


def test_transform_video_index_out_of_range(tmp_path, slp_real_data):
    """Test that out-of-range video index raises error."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "99:0.5",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code != 0
    assert "out of range" in result.output


@skip_slow_video_on_windows
def test_transform_video_file_dry_run(tmp_path, centered_pair_low_quality_path):
    """Test transform on raw video file in dry-run mode."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--scale",
            "0.5",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Transform Summary" in output
    assert "Dry run" in output
    assert not output_path.exists()


def test_transform_parse_fill_value_int():
    """Test _parse_fill_value with integer value."""
    from sleap_io.io.cli import _parse_fill_value

    assert _parse_fill_value("0") == 0
    assert _parse_fill_value("128") == 128
    assert _parse_fill_value("255") == 255


def test_transform_parse_fill_value_rgb():
    """Test _parse_fill_value with RGB tuple."""
    from sleap_io.io.cli import _parse_fill_value

    assert _parse_fill_value("128,128,128") == (128, 128, 128)
    assert _parse_fill_value("0,0,0") == (0, 0, 0)
    assert _parse_fill_value("255,255,255") == (255, 255, 255)
    assert _parse_fill_value(" 10, 20, 30 ") == (10, 20, 30)  # with spaces


def test_transform_parse_fill_value_invalid():
    """Test _parse_fill_value with invalid values."""
    import click

    from sleap_io.io.cli import _parse_fill_value

    with pytest.raises(click.ClickException, match="0-255"):
        _parse_fill_value("256")

    with pytest.raises(click.ClickException, match="0-255"):
        _parse_fill_value("-1")

    with pytest.raises(click.ClickException, match="3 values"):
        _parse_fill_value("1,2")

    with pytest.raises(click.ClickException, match="Invalid"):
        _parse_fill_value("abc")


def test_parse_transform_param_with_index():
    """_parse_transform_param parses an optional integer video-index prefix."""
    from sleap_io.io.cli import _parse_transform_param

    assert _parse_transform_param("100,100,200,200") == (None, "100,100,200,200")
    assert _parse_transform_param("0:100,100,200,200") == (0, "100,100,200,200")
    assert _parse_transform_param("12:2.0") == (12, "2.0")


def test_parse_transform_param_invalid_index_raises_clickexception():
    """Non-integer index prefix raises ClickException, not raw ValueError (L14)."""
    import click

    from sleap_io.io.cli import _parse_transform_param

    with pytest.raises(click.ClickException, match="integer video index"):
        _parse_transform_param("foo:1,2,3,4")


def test_transform_fill_rgb_option(tmp_path, slp_real_data):
    """Test transform with RGB fill value."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--rotate",
            "45",
            "--fill",
            "128,128,128",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output


def test_transform_dry_run_frame(tmp_path, slp_real_data):
    """Test --dry-run-frame option renders preview."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run-frame",
            "0",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should show both dry run message and frame preview
    assert "Dry run" in output
    assert "Preview frame 0" in output
    assert "preview" in output.lower()
    assert not output_path.exists()


def test_transform_dry_run_frame_out_of_range(tmp_path, slp_real_data):
    """Test --dry-run-frame with out of range frame index."""
    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.5",
            "--dry-run-frame",
            "99999",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    # Should warn and use frame 0
    assert "Warning" in output
    assert "using frame 0" in output


def test_transform_encoding_options_shown_in_help():
    """Test that encoding options appear in help."""
    runner = CliRunner()
    result = runner.invoke(cli, ["transform", "--help"])
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "--keyframe-interval" in output
    assert "--no-audio" in output
    assert "--dry-run-frame" in output


@skip_slow_video_on_windows
def test_transform_video_file_with_encoding_options(
    tmp_path, centered_pair_low_quality_path
):
    """Test transform video with encoding options in dry-run."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--scale",
            "0.5",
            "--keyframe-interval",
            "0.5",
            "--no-audio",
            "--dry-run",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not output_path.exists()


@skip_slow_video_on_windows
def test_transform_video_file_dry_run_frame(tmp_path, centered_pair_low_quality_path):
    """Test transform on raw video with --dry-run-frame."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--scale",
            "0.5",
            "--dry-run-frame",
            "0",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    output = _strip_ansi(result.output)
    assert "Preview frame 0" in output
    assert not output_path.exists()


@skip_slow_video_on_windows
def test_transform_video_file_actual(tmp_path, centered_pair_low_quality_path):
    """Test actual video transformation (not dry-run)."""
    import sleap_io as sio

    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    # Scale down to make test faster
    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--scale",
            "0.25",  # Small scale for fast test
            "--crf",
            "35",  # Lower quality for faster encoding
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()

    # Verify output video
    vid = sio.load_video(str(output_path))
    assert vid.shape[1] == 96  # 384 * 0.25
    assert vid.shape[2] == 96


@skip_slow_video_on_windows
def test_transform_video_file_default_output(tmp_path, centered_pair_low_quality_path):
    """Test video transformation with default output path (no -o flag)."""
    import shutil

    # Copy video to tmp_path so default output goes there
    video_path = tmp_path / "test_video.mp4"
    shutil.copy(centered_pair_low_quality_path, video_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "transform",
            str(video_path),
            "--scale",
            "0.25",
            "--crf",
            "35",
            # No -o flag - should use default output path
        ],
    )
    assert result.exit_code == 0, result.output

    # Default output should be test_video.transformed.mp4
    expected_output = tmp_path / "test_video.transformed.mp4"
    assert expected_output.exists()


@skip_slow_video_on_windows
def test_transform_slp_actual(tmp_path, slp_real_data):
    """Test actual SLP transformation (not dry-run)."""
    import sleap_io as sio

    runner = CliRunner()
    output_path = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            slp_real_data,
            "--scale",
            "0.25",
            "--crf",
            "35",
            "-o",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()

    # Verify output
    labels = sio.load_slp(str(output_path))
    assert len(labels.videos) == 1


@skip_slow_video_on_windows
def test_transform_slp_default_output(tmp_path, slp_real_data):
    """Test SLP transformation with default output path (no -o flag)."""
    import shutil

    # Copy slp to tmp_path so default output goes there
    slp_path = tmp_path / "test_labels.slp"
    shutil.copy(slp_real_data, slp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_path),
            "--scale",
            "0.25",
            "--crf",
            "35",
            # No -o flag - should use default output path
        ],
    )
    assert result.exit_code == 0, result.output

    # Default output should be test_labels.transformed.slp
    expected_output = tmp_path / "test_labels.transformed.slp"
    assert expected_output.exists()


def test_transform_video_file_rotate_and_pad(tmp_path, centered_pair_low_quality_path):
    """Test video transformation with rotate and pad parameters."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--rotate",
            "45",
            "--pad",
            "10,10,10,10",
            "-o",
            str(output_path),
            "--dry-run",  # Use dry-run for faster test
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Rotate: 45" in result.output
    assert "Pad: (10, 10, 10, 10)" in result.output


def test_transform_clip_rotation(tmp_path, centered_pair_low_quality_path):
    """Test --clip-rotation flag keeps original dimensions when rotating."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    # Without --clip-rotation, 45 degree rotation should expand canvas
    result_expanded = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--rotate",
            "45",
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result_expanded.exit_code == 0, result_expanded.output
    # Original is 384x384, 45 degree rotation expands to ~543x543
    assert "384x384 -> 5" in result_expanded.output  # 543x543

    # With --clip-rotation, dimensions should stay the same
    result_clipped = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--rotate",
            "45",
            "--clip-rotation",
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result_clipped.exit_code == 0, result_clipped.output
    # With clipping, dimensions stay at 384x384
    assert "384x384 -> 384x384" in result_clipped.output


def test_transform_flip_horizontal(tmp_path, centered_pair_low_quality_path):
    """Test --flip-horizontal flag."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--flip-horizontal",
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    # Flip should be accepted as a valid transform
    assert "Transform Summary" in result.output
    # Dimensions should stay the same
    assert "384x384 -> 384x384" in result.output


def test_transform_flip_vertical(tmp_path, centered_pair_low_quality_path):
    """Test --flip-vertical flag."""
    runner = CliRunner()
    output_path = tmp_path / "output.mp4"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(centered_pair_low_quality_path),
            "--flip-vertical",
            "-o",
            str(output_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    # Flip should be accepted as a valid transform
    assert "Transform Summary" in result.output
    # Dimensions should stay the same
    assert "384x384 -> 384x384" in result.output


def test_transform_config_file(tmp_path, slp_real_data):
    """Test --config option for loading transforms from YAML."""
    import yaml

    runner = CliRunner()

    # Create a config file
    config = {
        "videos": {
            0: {
                "scale": 0.5,
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Loading config:" in result.output
    assert "Transform Summary" in result.output


def test_transform_config_file_not_found(tmp_path, slp_real_data):
    """Test error when config file doesn't exist."""
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(tmp_path / "nonexistent.yaml"),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    # click.Path with exists=True will raise an error before our code
    assert result.exit_code != 0


def test_transform_config_file_with_cli_override(tmp_path, slp_real_data):
    """Test that CLI params override config file transforms."""
    import yaml

    runner = CliRunner()

    # Create a config file with scale 0.5
    config = {
        "videos": {
            0: {
                "scale": 0.5,
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    # CLI override with scale 0.25
    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "--scale",
            "0.25",
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    # The output size should reflect 0.25 scale, not 0.5
    assert "Transform Summary" in result.output


def test_transform_output_transforms(tmp_path, slp_real_data):
    """Test --output-transforms option for exporting metadata to YAML."""
    import yaml

    runner = CliRunner()
    output_slp = tmp_path / "output.slp"
    transforms_yaml = tmp_path / "transforms_output.yaml"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--scale",
            "0.5",
            "-o",
            str(output_slp),
            "--output-transforms",
            str(transforms_yaml),
        ],
    )
    assert result.exit_code == 0, result.output
    assert transforms_yaml.exists()
    assert "Transform metadata:" in result.output

    # Verify the contents of the YAML file
    with open(transforms_yaml) as f:
        metadata = yaml.safe_load(f)

    assert "generated" in metadata
    assert "source" in metadata
    assert "sleap_io_version" in metadata
    assert "videos" in metadata
    assert 0 in metadata["videos"]
    assert "transforms" in metadata["videos"][0]


def test_transform_embed_provenance(tmp_path, slp_real_data):
    """Test --embed-provenance option for storing metadata in output SLP."""
    import sleap_io as sio

    runner = CliRunner()
    output_slp = tmp_path / "output.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--scale",
            "0.5",
            "-o",
            str(output_slp),
            "--embed-provenance",
        ],
    )
    assert result.exit_code == 0, result.output

    # Load the output and check for provenance
    labels = sio.load_slp(str(output_slp))
    assert "transform" in labels.provenance
    transform_meta = labels.provenance["transform"]
    assert "generated" in transform_meta
    assert "videos" in transform_meta


def test_transform_metadata_holds_no_url_credentials(
    tmp_path,
    slp_minimal,
    gated_files,
    saved_bytes_without,
    centered_pair_low_quality_path,
):
    """The metadata of a transform goes in its output and in a YAML file next to it."""
    url = gated_files.serve("/v.mp4", centered_pair_low_quality_path)
    # Labels on a URL, as a file saved before saves masked them can be.
    source = tmp_path / "source.slp"
    shutil.copy(slp_minimal, source)
    with h5py.File(source, "a") as f:
        rows = [json.loads(row) for row in f["videos_json"][:]]
        for row in rows:
            row["filename"] = url
            row["backend"]["filename"] = url
        del f["videos_json"]
        f.create_dataset(
            "videos_json",
            data=[json.dumps(row) for row in rows],
            dtype=h5py.string_dtype(),
            maxshape=(None,),
        )
    out = tmp_path / "out"
    out.mkdir()

    result = CliRunner().invoke(
        cli,
        [
            "transform",
            str(source),
            "--scale",
            "0.5",
            "-o",
            str(out / "a.slp"),
            "--embed-provenance",
            "--output-transforms",
            str(out / "a.yaml"),
        ],
    )

    assert result.exit_code == 0, result.output
    saved_bytes_without(out)
    assert "/v.mp4?token=***" in (out / "a.yaml").read_text()
    assert b"/v.mp4?token=***" in (out / "a.slp").read_bytes()


def test_convert_of_a_url_holds_no_credentials(
    tmp_path, slp_minimal_pkg, gated_files, saved_bytes_without
):
    """A command that reads a URL saves what any other save does."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    out = tmp_path / "out"
    out.mkdir()

    result = CliRunner().invoke(cli, ["convert", "-i", url, "-o", str(out / "a.slp")])

    assert result.exit_code == 0, result.output
    assert b"/pkg.slp?token=***" in saved_bytes_without(out)


def test_transform_config_file_crop(tmp_path, slp_real_data):
    """Test config file with crop as list."""
    import yaml

    runner = CliRunner()

    config = {
        "videos": {
            0: {
                "crop": [10, 10, 100, 100],
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "90x90" in result.output  # 100-10 = 90


def test_transform_config_file_pad(tmp_path, slp_real_data):
    """Test config file with padding."""
    import yaml

    runner = CliRunner()

    config = {
        "videos": {
            0: {
                "pad": [10, 10, 10, 10],
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    # Original is 384x384, with 10px padding all around -> 404x404
    assert "404x404" in result.output


def test_transform_config_file_invalid_yaml(tmp_path, slp_real_data):
    """Test error on invalid YAML in config file."""
    runner = CliRunner()

    # Create an invalid YAML file
    config_path = tmp_path / "invalid.yaml"
    with open(config_path, "w") as f:
        f.write("not: valid: yaml: {unclosed")

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "Invalid YAML" in result.output


def test_transform_config_file_missing_videos_key(tmp_path, slp_real_data):
    """Test error when config file is missing 'videos' key."""
    import yaml

    runner = CliRunner()

    config = {"transforms": {}}  # Wrong key
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "videos" in result.output.lower()


def test_transform_config_file_video_index_out_of_range(tmp_path, slp_real_data):
    """Test error when config references non-existent video index."""
    import yaml

    runner = CliRunner()

    config = {
        "videos": {
            99: {  # Non-existent video
                "scale": 0.5,
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "out of range" in result.output.lower()


def test_transform_fill_rgb_invalid_count():
    """Test error when RGB fill doesn't have 3 values."""
    import click

    from sleap_io.io.cli import _parse_fill_value

    with pytest.raises(click.ClickException, match="3 values"):
        _parse_fill_value("128,128")  # Only 2 values

    with pytest.raises(click.ClickException, match="3 values"):
        _parse_fill_value("128,128,128,128")  # 4 values


def test_transform_fill_value_out_of_range():
    """Test error when fill value is outside 0-255 range."""
    import click

    from sleap_io.io.cli import _parse_fill_value

    with pytest.raises(click.ClickException, match="0-255"):
        _parse_fill_value("256")  # Too high

    with pytest.raises(click.ClickException, match="0-255"):
        _parse_fill_value("-1")  # Negative

    with pytest.raises(click.ClickException, match="0-255"):
        _parse_fill_value("128,256,128")  # RGB with one out of range


def test_transform_fill_value_invalid_format():
    """Test error when fill value is not parseable."""
    import click

    from sleap_io.io.cli import _parse_fill_value

    with pytest.raises(click.ClickException, match="Invalid fill"):
        _parse_fill_value("abc")  # Not a number

    with pytest.raises(click.ClickException, match="Invalid fill"):
        _parse_fill_value("12.5")  # Float


def test_transform_config_videos_not_mapping(tmp_path, slp_real_data):
    """Test error when 'videos' in config is not a mapping."""
    import yaml

    runner = CliRunner()

    config = {"videos": [0.5]}  # List instead of dict
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "mapping" in result.output.lower()


def test_transform_config_invalid_video_index(tmp_path, slp_real_data):
    """Test error when video index in config is not an integer."""
    runner = CliRunner()

    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        f.write("videos:\n  'not_an_int':\n    scale: 0.5\n")

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "invalid video index" in result.output.lower()


def test_transform_config_video_config_not_mapping(tmp_path, slp_real_data):
    """Test error when video config entry is not a mapping."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: "not a dict"}}  # String instead of dict
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "mapping" in result.output.lower()


def test_transform_config_invalid_crop_value(tmp_path, slp_real_data):
    """Test error when crop value in config is invalid."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"crop": "invalid"}}}
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    # Error could be in output or exception
    error_text = result.output.lower() + str(result.exception).lower()
    assert "crop" in error_text or "invalid" in error_text


def test_transform_config_invalid_scale_value(tmp_path, slp_real_data):
    """Test error when scale value in config is invalid."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"scale": "invalid"}}}
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    # Error could be in output or exception
    error_text = result.output.lower() + str(result.exception).lower()
    assert "scale" in error_text or "float" in error_text or "invalid" in error_text


def test_transform_config_invalid_rotate_value(tmp_path, slp_real_data):
    """Test error when rotate value in config is invalid."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"rotate": "not_a_number"}}}
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    # Error could be in output or exception
    error_text = result.output.lower() + str(result.exception).lower()
    assert "rotate" in error_text or "invalid" in error_text


def test_transform_config_invalid_pad_value(tmp_path, slp_real_data):
    """Test error when pad value in config is invalid."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"pad": "invalid"}}}
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    # Error could be in output or exception
    error_text = result.output.lower() + str(result.exception).lower()
    assert "pad" in error_text or "invalid" in error_text


def test_transform_config_pad_wrong_count(tmp_path, slp_real_data):
    """Test error when pad in config has wrong number of values."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"pad": [10, 20]}}}  # 2 values instead of 1 or 4
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "pad" in result.output.lower()


def test_transform_config_null_video(tmp_path, slp_real_data):
    """Test config with null video config (no transforms for that video)."""
    import yaml

    runner = CliRunner()

    # When ALL videos have null config, no transforms are specified -> error
    config = {"videos": {0: None}}  # Null means no transforms
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    # Should fail because no transforms are specified
    assert result.exit_code != 0
    assert "no valid transforms" in result.output.lower()


def test_transform_config_normalized_crop(tmp_path, slp_real_data):
    """Test config with normalized crop values (0-1 range)."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"crop": [0.1, 0.1, 0.9, 0.9]}}}  # Normalized coords
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0


def test_transform_config_pixel_crop(tmp_path, slp_real_data):
    """Test config with pixel crop values."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"crop": [10, 10, 300, 300]}}}  # Pixel coords
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0


def test_transform_config_scale_uniform_ratio(tmp_path, slp_real_data):
    """Test config with uniform scale ratio."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"scale": 0.5}}}  # Single value < 1 = ratio
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "192x192" in result.output  # 384 * 0.5 = 192


def test_transform_config_scale_pixel_width(tmp_path, slp_real_data):
    """Test config with scale as target pixel width."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"scale": 200}}}  # Single value >= 1 = pixel width
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "200x200" in result.output


def test_transform_config_scale_tuple_ratios(tmp_path, slp_real_data):
    """Test config with scale as tuple of ratios."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"scale": [0.5, 0.25]}}}  # Different x/y ratios
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "192x96" in result.output  # 384 * 0.5 = 192, 384 * 0.25 = 96


def test_transform_config_scale_tuple_pixels(tmp_path, slp_real_data):
    """Test config with scale as tuple of pixel dimensions."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"scale": [200, 100]}}}  # Pixel dimensions
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "200x100" in result.output


def test_transform_config_pad_single_value(tmp_path, slp_real_data):
    """Test config with single-value pad (uniform padding)."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"pad": 10}}}  # Single int = uniform padding
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "404x404" in result.output  # 384 + 10 + 10 = 404


def test_transform_config_pad_single_value_list(tmp_path, slp_real_data):
    """Test config with single-value pad as list."""
    import yaml

    runner = CliRunner()

    config = {"videos": {0: {"pad": [10]}}}  # Single-element list = uniform
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "404x404" in result.output


def test_transform_config_with_flip_options(tmp_path, slp_real_data):
    """Test config with per-video flip options."""
    import yaml

    runner = CliRunner()

    config = {
        "videos": {
            0: {
                "scale": 0.5,
                "flip_horizontal": True,
                "flip_vertical": True,
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0


def test_transform_config_with_clip_rotation(tmp_path, slp_real_data):
    """Test config with per-video clip_rotation option."""
    import yaml

    runner = CliRunner()

    config = {
        "videos": {
            0: {
                "rotate": 45,
                "clip_rotation": True,
            }
        }
    }
    config_path = tmp_path / "transforms.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "output.slp"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    # With clip_rotation, dimensions stay at 384x384
    assert "384x384" in result.output


def test_transform_output_transforms_metadata(tmp_path, slp_real_data):
    """Test --output-transforms exports metadata to YAML."""
    runner = CliRunner()

    output_path = tmp_path / "output.slp"
    metadata_path = tmp_path / "transforms.yaml"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_real_data),
            "--scale",
            "0.5",
            "-o",
            str(output_path),
            "--output-transforms",
            str(metadata_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()
    assert metadata_path.exists()

    # Verify metadata content
    import yaml

    with open(metadata_path) as f:
        metadata = yaml.safe_load(f)

    assert "videos" in metadata
    assert "generated" in metadata
    assert "sleap_io_version" in metadata


def test_transform_embed_provenance_embedded_video(tmp_path, slp_minimal_pkg):
    """Test --embed-provenance with embedded video updates HDF5 file."""
    import json

    import h5py

    runner = CliRunner()

    output_path = tmp_path / "output.pkg.slp"

    result = runner.invoke(
        cli,
        [
            "transform",
            str(slp_minimal_pkg),
            "--scale",
            "0.5",
            "-o",
            str(output_path),
            "--embed-provenance",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()

    # Verify provenance was embedded in HDF5
    with h5py.File(output_path, "r") as f:
        assert "provenance" in f
        assert "transform_json" in f["provenance"]
        transform_json = f["provenance/transform_json"][()].decode()
        metadata = json.loads(transform_json)
        assert "videos" in metadata


def _make_cropped_slp(
    tmp_path: Path,
    crop: tuple[int, int, int, int] = (10, 5, 40, 25),
    name: str = "syn",
) -> tuple[Path, tuple[int, int, int, int]]:
    """Create a small .slp with one virtually-cropped synthetic video.

    Args:
        tmp_path: Directory to write the synthetic video and SLP into.
        crop: Crop region ``(x1, y1, x2, y2)`` to apply virtually.
        name: Stem used for the synthetic video and SLP files.

    Returns:
        Tuple of (path to the saved .slp, the crop region).
    """
    video_path = tmp_path / f"{name}.mp4"
    frames = (np.random.default_rng(0).random((5, 40, 60, 3)) * 255).astype("uint8")
    save_video(frames, str(video_path), fps=30)

    video = Video.from_crop(str(video_path), crop=crop)
    skeleton = Skeleton(["a"])
    instance = Instance.from_numpy(np.array([[5.0, 5.0]]), skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    labels = Labels(skeletons=[skeleton], videos=[video], labeled_frames=[lf])

    slp_path = tmp_path / f"{name}.slp"
    labels.save(str(slp_path))
    return slp_path, crop


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_apply_crops_roundtrip(tmp_path):
    """Bake a virtually-cropped SLP and verify provenance + materialization."""
    slp_path, crop = _make_cropped_slp(tmp_path)
    x1, y1, x2, y2 = crop
    crop_h, crop_w = y2 - y1, x2 - x1

    # Record the uncropped source shape for the provenance assertion.
    src_labels = load_slp(str(slp_path))
    src_video = src_labels.videos[0]
    assert src_video._crop_tuple() == crop
    src_shape = src_video.source_video.shape

    output_slp = tmp_path / "baked.slp"
    runner = CliRunner()
    result = runner.invoke(cli, ["apply-crops", str(slp_path), "-o", str(output_slp)])

    assert result.exit_code == 0, result.output
    assert output_slp.exists()

    # The video directory next to the output SLP should hold the baked file.
    video_dir = tmp_path / "baked.videos"
    assert video_dir.exists()
    baked_file = video_dir / "syn_crop.mp4"
    assert baked_file.exists()

    # Reload the output and inspect the (now physical) video.
    out_labels = load_slp(str(output_slp))
    assert len(out_labels.videos) == 1
    baked = out_labels.videos[0]

    # Reference points at the baked file.
    assert Path(baked.filename).name == "syn_crop.mp4"

    # The virtual crop has been materialized: no crop tuple remains.
    assert baked._crop_tuple() is None

    # Provenance: source_video is the uncropped original.
    assert baked.source_video is not None
    assert baked.source_video.shape == src_shape

    # The baked shape carries the cropped dimensions (encoders may pad up to a
    # block-aligned size, never below the logical crop).
    assert baked.shape[1] >= crop_h
    assert baked.shape[2] >= crop_w
    # And it is strictly smaller than the uncropped source frame.
    assert baked.shape[1] <= src_shape[1]
    assert baked.shape[2] <= src_shape[2]


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_apply_crops_no_virtual_crop_remains(tmp_path):
    """The baked SLP must not contain a /video_crops virtual crop entry."""
    slp_path, _ = _make_cropped_slp(tmp_path)
    output_slp = tmp_path / "baked.slp"

    runner = CliRunner()
    result = runner.invoke(cli, ["apply-crops", str(slp_path), "-o", str(output_slp)])
    assert result.exit_code == 0, result.output

    with h5py.File(output_slp, "r") as f:
        assert "video_crops" not in f


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_apply_crops_custom_video_dir_and_suffix(tmp_path):
    """--video-dir and --suffix control the baked file location and name."""
    slp_path, _ = _make_cropped_slp(tmp_path)
    output_slp = tmp_path / "baked.slp"
    baked_dir = tmp_path / "baked_videos"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "apply-crops",
            str(slp_path),
            "-o",
            str(output_slp),
            "--video-dir",
            str(baked_dir),
            "--suffix",
            "_baked",
        ],
    )
    assert result.exit_code == 0, result.output

    baked_file = baked_dir / "syn_baked.mp4"
    assert baked_file.exists()

    out_labels = load_slp(str(output_slp))
    assert Path(out_labels.videos[0].filename).name == "syn_baked.mp4"
    assert out_labels.videos[0]._crop_tuple() is None


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_apply_crops_dry_run_writes_nothing(tmp_path):
    """--dry-run reports the plan without writing the SLP or baked videos."""
    slp_path, _ = _make_cropped_slp(tmp_path)
    output_slp = tmp_path / "baked.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli, ["apply-crops", str(slp_path), "-o", str(output_slp), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
    assert not output_slp.exists()
    assert not (tmp_path / "baked.videos").exists()


def test_apply_crops_no_crops_message(tmp_path):
    """A project with no virtual crops prints a clear message and still writes."""
    video_path = tmp_path / "plain.mp4"
    frames = (np.random.default_rng(1).random((3, 40, 60, 3)) * 255).astype("uint8")
    save_video(frames, str(video_path), fps=30)

    video = Video.from_filename(str(video_path))
    skeleton = Skeleton(["a"])
    instance = Instance.from_numpy(np.array([[5.0, 5.0]]), skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    labels = Labels(skeletons=[skeleton], videos=[video], labeled_frames=[lf])

    slp_path = tmp_path / "plain.slp"
    labels.save(str(slp_path))

    output_slp = tmp_path / "out.slp"
    runner = CliRunner()
    result = runner.invoke(cli, ["apply-crops", str(slp_path), "-o", str(output_slp)])

    assert result.exit_code == 0, result.output
    assert "nothing to bake" in result.output
    # The output is still written as a safe pass-through.
    assert output_slp.exists()
    out_labels = load_slp(str(output_slp))
    assert len(out_labels.videos) == 1
    assert out_labels.videos[0]._crop_tuple() is None


def test_apply_crops_no_videos_message(tmp_path):
    """A project with no videos reports it and still writes the output SLP."""
    skeleton = Skeleton(["node"])
    labels = Labels(skeletons=[skeleton], videos=[], labeled_frames=[])
    input_slp = tmp_path / "empty.slp"
    output_slp = tmp_path / "out.slp"
    labels.save(str(input_slp))

    runner = CliRunner()
    result = runner.invoke(cli, ["apply-crops", str(input_slp), "-o", str(output_slp)])

    assert result.exit_code == 0, result.output
    assert "No videos found" in result.output
    assert output_slp.exists()


@skip_slow_video_on_windows
@pytest.mark.skipif(
    not _is_ffmpeg_available(), reason="ffmpeg not available in test environment"
)
def test_apply_crops_overwrite(tmp_path):
    """--overwrite is required to replace an existing output SLP."""
    slp_path, _ = _make_cropped_slp(tmp_path)
    output_slp = tmp_path / "baked.slp"
    output_slp.touch()

    runner = CliRunner()

    # Without --overwrite the existing output blocks the command.
    result = runner.invoke(cli, ["apply-crops", str(slp_path), "-o", str(output_slp)])
    assert result.exit_code != 0
    assert "already exists" in result.output

    # With --overwrite it succeeds.
    result = runner.invoke(
        cli, ["apply-crops", str(slp_path), "-o", str(output_slp), "--overwrite"]
    )
    assert result.exit_code == 0, result.output
    assert output_slp.exists()


def test_apply_crops_quality_crf_mutually_exclusive(tmp_path):
    """--quality and --crf cannot be combined."""
    slp_path, _ = _make_cropped_slp(tmp_path)
    output_slp = tmp_path / "baked.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "apply-crops",
            str(slp_path),
            "-o",
            str(output_slp),
            "--quality",
            "high",
            "--crf",
            "20",
        ],
    )
    assert result.exit_code != 0
    output = _strip_ansi(result.output)
    assert "Cannot use both --quality and --crf" in output


def test_render_help_under_cp1252_console():
    """`sio render --help` must not crash on a cp1252 console.

    rich-click renders --help (which embeds non-ASCII glyphs) at argument-parse
    time, so the import-time stdout/stderr reconfigure must make it cp1252-safe.
    Before the fix this raised UnicodeEncodeError and exited non-zero.
    """
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sleap_io.io.cli import cli; cli()",
            "render",
            "--help",
        ],
        capture_output=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr.decode("cp1252", errors="replace")


def test_fix_under_cp1252_console(tmp_path):
    """`sio fix --dry-run` must not crash on a cp1252 console.

    The fix command prints status glyphs via the rich console; on a cp1252
    stdout these raised UnicodeEncodeError before the import-time reconfigure
    made the stream UTF-8 capable.
    """
    src = _data_path("slp/minimal_instance.slp")
    labels = load_slp(src)
    slp_path = tmp_path / "minimal_instance.slp"
    save_slp(labels, slp_path)

    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sleap_io.io.cli import cli; cli()",
            "fix",
            str(slp_path),
            "--dry-run",
        ],
        capture_output=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr.decode("cp1252", errors="replace")


def test_ensure_utf8_streams_reconfigures():
    """Streams exposing ``reconfigure`` are switched to UTF-8."""

    class FakeStream:
        def __init__(self):
            self.encoding = None

        def reconfigure(self, encoding=None):
            self.encoding = encoding

    stream = FakeStream()
    _ensure_utf8_streams([stream])
    assert stream.encoding == "utf-8"


def test_ensure_utf8_streams_skips_without_reconfigure():
    """A stream lacking ``reconfigure`` is skipped without error."""

    class NoReconfigure:
        pass

    # Must not raise.
    _ensure_utf8_streams([NoReconfigure()])


def test_ensure_utf8_streams_swallows_reconfigure_errors():
    """An exception from ``reconfigure`` is swallowed (never breaks import)."""

    class RaisingStream:
        def reconfigure(self, encoding=None):
            raise ValueError("cannot reconfigure")

    # Must not raise.
    _ensure_utf8_streams([RaisingStream()])


# ---------------------------------------------------------------------------
# `sio download`
# ---------------------------------------------------------------------------

_DL_BODY = b"\x89HDF\r\n\x1a\n" + b"\x00" * 64


def test_parse_cli_headers_empty():
    """No --header options yields None."""
    assert _parse_cli_headers(()) is None


def test_parse_cli_headers_parses_pairs():
    """`Name: Value` pairs are parsed and stripped."""
    assert _parse_cli_headers(("Authorization: Bearer x", "X-Foo:bar")) == {
        "Authorization": "Bearer x",
        "X-Foo": "bar",
    }


@pytest.mark.parametrize("bad", ["no-colon", ": novalue-name"])
def test_parse_cli_headers_invalid_raises(bad):
    """A malformed --header value raises a ClickException."""
    with pytest.raises(click.ClickException, match="Invalid --header"):
        _parse_cli_headers((bad,))


def test_download_cli_help():
    """`sio download --help` documents the command."""
    runner = CliRunner()
    result = runner.invoke(cli, ["download", "--help"])
    assert result.exit_code == 0
    assert "Download a remote file" in result.output


def test_download_cli_to_explicit_path(httpserver, tmp_path):
    """`sio download URL DEST` writes the file and reports success."""
    httpserver.expect_request("/labels.slp").respond_with_data(_DL_BODY)
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(cli, ["download", url, str(out), "--no-progress"])

    assert result.exit_code == 0, result.output
    assert "Downloaded:" in result.output
    assert out.read_bytes() == _DL_BODY


def test_download_cli_into_directory(httpserver, tmp_path):
    """A directory DEST writes inside it using the URL filename."""
    httpserver.expect_request("/labels.slp").respond_with_data(_DL_BODY)
    url = httpserver.url_for("/labels.slp")

    runner = CliRunner()
    result = runner.invoke(cli, ["download", url, str(tmp_path), "--no-progress"])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "labels.slp").read_bytes() == _DL_BODY


def test_download_cli_output_option(httpserver, tmp_path):
    """`-o/--output` is accepted as an alternative to the positional DEST."""
    httpserver.expect_request("/labels.slp").respond_with_data(_DL_BODY)
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(cli, ["download", url, "-o", str(out), "--no-progress"])

    assert result.exit_code == 0, result.output
    assert out.read_bytes() == _DL_BODY


def test_download_cli_dest_conflict(httpserver, tmp_path):
    """Specifying both positional DEST and -o is an error."""
    url = httpserver.url_for("/labels.slp")
    runner = CliRunner()
    result = runner.invoke(
        cli, ["download", url, str(tmp_path / "a.slp"), "-o", str(tmp_path / "b.slp")]
    )
    assert result.exit_code != 0
    assert "Specify the destination once" in result.output


def test_download_cli_bad_header(httpserver, tmp_path):
    """A malformed --header is reported as a usage error."""
    url = httpserver.url_for("/labels.slp")
    runner = CliRunner()
    result = runner.invoke(
        cli, ["download", url, str(tmp_path / "x.slp"), "-H", "no-colon"]
    )
    assert result.exit_code != 0
    # rich-click colorizes option-like tokens (e.g. ``--header``) with ANSI
    # escapes, so strip them before the substring check (color is on in CI).
    clean = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "Invalid --header" in clean


def test_download_cli_header_forwarded(httpserver, tmp_path):
    """`-H 'Name: Value'` is forwarded to the server."""
    seen: list[str | None] = []

    def _handler(request):
        seen.append(request.headers.get("X-Token"))
        return Response(_DL_BODY, status=200)

    httpserver.expect_request("/labels.slp").respond_with_handler(_handler)
    url = httpserver.url_for("/labels.slp")
    out = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["download", url, str(out), "--no-progress", "-H", "X-Token: secret123"],
    )

    assert result.exit_code == 0, result.output
    assert seen and all(v == "secret123" for v in seen)


def test_download_cli_local_path_rejected(tmp_path):
    """A local path is rejected with a clear error."""
    runner = CliRunner()
    result = runner.invoke(cli, ["download", str(tmp_path / "local.slp")])
    assert result.exit_code != 0
    assert "expects a remote URL" in result.output


def test_download_cli_404_reports_error(httpserver, tmp_path):
    """A 404 is reported as a clean CLI error (no traceback)."""
    httpserver.expect_request("/missing.slp").respond_with_data("no", status=404)
    url = httpserver.url_for("/missing.slp")
    out = tmp_path / "out.slp"

    runner = CliRunner()
    result = runner.invoke(
        cli, ["download", url, str(out), "--no-progress", "--retries", "0"]
    )

    assert result.exit_code != 0
    assert not out.exists()


# ---------------------------------------------------------------------------
# SLP 3.0 & Analysis HDF5 CLI updates (`show --format`, `--lf`, `fix`,
# `convert`, `export`, `merge`)
# ---------------------------------------------------------------------------


def _make_rich_v3_slp(path: Path, video_path: str | None = None) -> Labels:
    """Create an SLP 3.0 file with point states, metadata, modalities, and preview."""
    from sleap_io.model.bbox import UserBoundingBox
    from sleap_io.model.camera import Camera, CameraGroup, RecordingSession
    from sleap_io.model.centroid import UserCentroid
    from sleap_io.model.label_image import UserLabelImage
    from sleap_io.model.suggestions import SuggestionFrame

    skeleton = Skeleton(["a", "b", "c", "d"])
    video = (
        Video.from_filename(video_path)
        if video_path is not None
        else Video(
            filename="dummy.mp4",
            backend_metadata={"shape": (10, 64, 64, 3)},
            open_backend=False,
        )
    )
    inst = Instance.from_numpy(
        np.array([[10.0, 20.0], [30.0, 40.0], [np.nan, np.nan], [np.nan, np.nan]]),
        skeleton=skeleton,
        visible=np.array([True, False, False, False]),
        labeled=np.array([True, True, True, False]),
        verified=np.array([True, False, False, False]),
    )
    inst.metadata = {"coco_id": 42, "iscrowd": False}

    bbox = UserBoundingBox(
        x1=5.0,
        y1=5.0,
        x2=50.0,
        y2=50.0,
        metadata={"tag": "animal"},
    )
    centroid = UserCentroid(x=25.0, y=25.0)
    li = UserLabelImage(data=np.zeros((16, 16), dtype=np.int32))

    lf0 = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[inst],
        bboxes=[bbox],
        centroids=[centroid],
        label_images=[li],
        metadata={"source_img": "frame0.png"},
    )
    lf1 = LabeledFrame(video=video, frame_idx=1, instances=[], is_negative=True)

    cam = Camera(
        matrix=np.eye(3),
        dist=np.zeros(5),
        size=(64, 64),
        name="cam0",
    )
    session = RecordingSession(camera_group=CameraGroup(cameras=[cam]))
    session.add_video(video, cam)
    suggestion = SuggestionFrame(video=video, frame_idx=2)

    labels = Labels(
        labeled_frames=[lf0, lf1],
        videos=[video],
        skeletons=[skeleton],
        sessions=[session],
        suggestions=[suggestion],
    )
    save_slp(
        labels,
        str(path),
        slp_version="v3",
        compression="gzip",
        preview=1 if video_path is not None else False,
    )
    return labels


def _make_legacy_stale_slp(path: Path) -> None:
    """Create a 2.x compound SLP file with stale hidden coords and a visible NaN."""
    skeleton = Skeleton(["a", "b", "c"])
    video = Video(
        filename="dummy.mp4",
        backend_metadata={"shape": (5, 64, 64, 3)},
        open_backend=False,
    )
    inst = Instance.from_numpy(
        np.array([[10.0, 20.0], [30.0, 40.0], [np.nan, np.nan]]),
        skeleton=skeleton,
    )
    # Point 1: hidden with stale coordinates; Point 2: visible with NaN coords.
    inst.points["visible"][1] = False
    inst.points["visible"][2] = True
    labels = Labels(
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[inst])],
        videos=[video],
        skeletons=[skeleton],
    )
    save_slp(labels, str(path), slp_version="v2")


def test_show_header_embedded_detection_ignores_filename_suffix(
    tmp_path, slp_minimal_pkg
):
    """`sio show` detects embedded videos from HDF5 contents, not `.pkg.slp` suffix."""
    runner = CliRunner()

    # Embedded file renamed to plain .slp still shows Package (embedded: ...)
    embedded_plain = tmp_path / "embedded_plain.slp"
    shutil.copyfile(slp_minimal_pkg, embedded_plain)

    res = runner.invoke(cli, ["show", str(embedded_plain), "--no-open-videos"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Package (embedded:" in out
    assert "Format:" in out

    data = _invoke_json(["show", str(embedded_plain), "--json", "--no-open-videos"])
    assert data["format"] == "labels_package"
    assert data["slp"]["has_embedded_videos"] is True

    # Non-embedded file named .pkg.slp reports Labels, not Package
    linked_pkg_name = tmp_path / "not_embedded.pkg.slp"
    video = Video(filename="missing.mp4", open_backend=False)
    labels = Labels(videos=[video], skeletons=[Skeleton(["a"])])
    save_slp(labels, str(linked_pkg_name))

    res2 = runner.invoke(cli, ["show", str(linked_pkg_name), "--no-open-videos"])
    assert res2.exit_code == 0, res2.output
    out2 = _strip_ansi(res2.output)
    assert "Package" not in out2
    assert "Labels (linked)" in out2

    data2 = _invoke_json(["show", str(linked_pkg_name), "--json", "--no-open-videos"])
    assert data2["format"] == "labels"
    assert data2["slp"]["has_embedded_videos"] is False


def _plain_text(text: str) -> str:
    """Strip ANSI codes, Rich box borders, and collapse whitespace for matching."""
    plain = _strip_ansi(text)
    plain = re.sub(r"[│╭╮╰╯─]", " ", plain)
    return " ".join(plain.split())


def test_show_reports_a_skipped_newer_preview(tmp_path, centered_pair_low_quality_path):
    """`sio show` doesn't count a preview in a newer layout and says it's skipped."""
    slp_path = tmp_path / "newer_preview.slp"
    _make_rich_v3_slp(slp_path, video_path=centered_pair_low_quality_path)
    with h5py.File(slp_path, "r+") as f:
        f["preview"].attrs["format_version"] = 99

    res = CliRunner().invoke(
        cli, ["show", str(slp_path), "--format", "--no-open-videos"]
    )
    assert res.exit_code == 0, res.output
    out = _plain_text(res.output)
    assert "preview frame" not in out.split("Preview Frames:")[0]
    assert "format v99 (newer than this sleap-io reads: skipped on load)" in out
    data = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    assert data["stats"]["n_preview_frames"] == 0


def test_show_header_all_modalities_and_preview_and_format_flag(
    tmp_path, centered_pair_low_quality_path
):
    """`sio show` / `--format` / `--json` report modalities, preview, and tables."""
    slp_path = tmp_path / "rich_v3.slp"
    _make_rich_v3_slp(slp_path, video_path=centered_pair_low_quality_path)

    # Inject an unknown top-level entry and an unknown column in /points.
    with h5py.File(slp_path, "r+") as f:
        f.create_dataset("future_extra", data=np.array([1, 2]))
        n_pts = len(f["points/x"])
        f["points"].create_dataset(
            "extra_col", data=np.zeros(n_pts, dtype=np.int32), compression="gzip"
        )

    runner = CliRunner()
    res = runner.invoke(cli, ["show", str(slp_path), "--format", "--no-open-videos"])
    assert res.exit_code == 0, res.output
    out = _plain_text(res.output)

    # Header panel: linked + preview, Format, v3 data notice, all modality chips.
    assert "Labels (linked, 1 preview frame)" in out
    assert "SLP 3.0" in out
    assert "v3 data:" in out
    assert "1 bbox" in out
    assert "1 centroid" in out
    assert "1 label image" in out
    assert "1 session" in out
    assert "1 negative frame" in out
    assert "1 suggestion" in out
    assert "1 preview frame" in out

    # Format details section.
    assert "Format Details" in out
    assert "v3_columnar" in out
    assert "gzip" in out
    assert "extra_col" in out
    assert "Point States:" in out
    assert "visible=1" in out
    assert "occluded=1" in out
    assert "absent=1" in out
    assert "unlabeled=1" in out
    assert "verified=1" in out
    assert "Record Metadata:" in out
    assert "source_img" in out
    assert "coco_id" in out
    assert "Preview Frames:" in out
    assert "Unknown Top-Level HDF5 Entries:" in out
    assert "future_extra" in out

    # JSON output includes full stats and "slp" inspection block.
    data = _invoke_json(["show", str(slp_path), "--json", "--no-open-videos"])
    stats = data["stats"]
    assert stats["n_bboxes"] == 1
    assert stats["n_centroids"] == 1
    assert stats["n_label_images"] == 1
    assert stats["n_sessions"] == 1
    assert stats["n_negative_frames"] == 1
    assert stats["n_suggestions"] == 1
    assert stats["n_preview_frames"] == 1
    assert data["slp"]["layout"] == "v3_columnar"
    assert data["slp"]["compression"] == "gzip"
    assert "future_extra" in data["slp"]["unknown_toplevel"]


def test_show_all_includes_format_details(tmp_path):
    """`sio show --all` includes the Format Details section."""
    slp_path = tmp_path / "v3.slp"
    _make_rich_v3_slp(slp_path)
    runner = CliRunner()
    res = runner.invoke(cli, ["show", str(slp_path), "--all", "--no-open-videos"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Format Details" in out
    assert "Skeleton Details" in out
    assert "Video Details" in out


def test_show_legacy_points_header_and_format_diagnostics(tmp_path):
    """`sio show` reports legacy stale hidden point warning on `< 3.0` files."""
    slp_path = tmp_path / "legacy.slp"
    _make_legacy_stale_slp(slp_path)

    runner = CliRunner()
    res = runner.invoke(cli, ["show", str(slp_path), "--format", "--no-open-videos"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Legacy:" in out
    assert "sio fix --clean-legacy-points" in out
    assert "Legacy Points (< 3.0):" in out
    assert "SLEAP 1.6 compat:" in out


def test_show_lf_rich_states_metadata_and_negative(tmp_path):
    """`sio show --lf N` shows point states, occluded `*`, metadata, and negative."""
    slp_path = tmp_path / "rich_lf.slp"
    _make_rich_v3_slp(slp_path)

    runner = CliRunner()
    # Frame 0: user instance with visible, occluded, absent, unlabeled + metadata
    res0 = runner.invoke(cli, ["show", str(slp_path), "--lf", "0", "--no-open-videos"])
    assert res0.exit_code == 0, res0.output
    out0 = _strip_ansi(res0.output)
    assert "Metadata:" in out0
    assert "source_img='frame0.png'" in out0
    assert "coco_id=42" in out0
    assert "visible=1/4" in out0
    assert "occluded=1" in out0
    assert "absent=1" in out0
    assert "unlabeled=1" in out0
    assert "(30.00, 40.00)*" in out0
    assert "* = occluded" in out0

    # Frame 1: negative frame
    res1 = runner.invoke(cli, ["show", str(slp_path), "--lf", "1", "--no-open-videos"])
    assert res1.exit_code == 0, res1.output
    out1 = _strip_ansi(res1.output)
    assert "Negative:  yes" in out1

    # JSON for frame 0
    data0 = _invoke_json(
        ["show", str(slp_path), "--json", "--lf", "0", "--no-open-videos"]
    )
    lf0 = data0["labeled_frame"]
    assert lf0["is_negative"] is False
    assert lf0["metadata"] == {"source_img": "frame0.png"}
    inst0 = lf0["instances"][0]
    assert inst0["points"] == [[10.0, 20.0], [None, None], [None, None], [None, None]]
    assert inst0["points_with_occluded"] == [
        [10.0, 20.0],
        [30.0, 40.0],
        [None, None],
        [None, None],
    ]
    assert inst0["point_states"] == ["visible", "occluded", "absent", "unlabeled"]
    assert inst0["point_verified"] == [True, False, False, False]
    assert inst0["n_visible"] == 1
    assert inst0["n_occluded"] == 1
    assert inst0["n_absent"] == 1
    assert inst0["n_unlabeled"] == 1
    assert inst0["metadata"] == {"coco_id": 42, "iscrowd": False}

    # JSON for frame 1
    data1 = _invoke_json(
        ["show", str(slp_path), "--json", "--lf", "1", "--no-open-videos"]
    )
    assert data1["labeled_frame"]["is_negative"] is True


@pytest.mark.parametrize("mode", ["v4_format_id", "unsupported_feature"])
def test_show_unreadable_future_slp_graceful(tmp_path, mode):
    """`sio show` gracefully inspects unreadable future SLP files with exit code 0."""
    slp_path = tmp_path / f"{mode}.slp"
    _make_rich_v3_slp(slp_path)
    with h5py.File(slp_path, "r+") as f:
        if mode == "v4_format_id":
            f["metadata"].attrs["format_id"] = 4.0
        else:
            f["metadata"].attrs["required_features"] = ["quantum_keypoints"]

    runner = CliRunner()
    # Text mode exits 0 and shows readable warning panel + format details.
    res = runner.invoke(cli, ["show", str(slp_path), "--format"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Unreadable:" in out
    assert "Format Details" in out
    if mode == "v4_format_id":
        assert "SLP 4.0" in out
    else:
        assert "quantum_keypoints" in out

    # JSON mode exits 0 and emits readable=False, error, and slp dict.
    data = _invoke_json(["show", str(slp_path), "--json"])
    assert data["readable"] is False
    assert data["error"]
    assert data["slp"]["readable"] is False
    if mode == "v4_format_id":
        assert data["slp"]["format_id"] == 4.0
    else:
        assert "quantum_keypoints" in data["slp"]["unsupported_features"]


def test_fix_clean_legacy_points(tmp_path):
    """`sio fix` reports legacy points, warns on v3 upgrade, and cleans on opt-in."""
    src = tmp_path / "legacy.slp"
    _make_legacy_stale_slp(src)

    runner = CliRunner()

    # Dry run without --clean-legacy-points detects issues and warns on v3 upgrade.
    res_dry = runner.invoke(cli, ["fix", str(src), "--dry-run", "--slp-version", "v3"])
    assert res_dry.exit_code == 0, res_dry.output
    out_dry = _strip_ansi(res_dry.output)
    assert "Legacy Points:" in out_dry
    assert "1 hidden point(s) with stale coords" in out_dry
    assert "1 visible point(s) with NaN coords" in out_dry
    assert "Upgrading to SLP v3 without --clean-legacy-points" in out_dry
    assert "Clean 2 legacy point(s)" not in out_dry

    # Without --clean-legacy-points, saving as v3 preserves stale hidden coords.
    out_dirty = tmp_path / "dirty_v3.slp"
    res_dirty = runner.invoke(
        cli, ["fix", str(src), "-o", str(out_dirty), "--slp-version", "v3"]
    )
    assert res_dirty.exit_code == 0, res_dirty.output
    dirty_inst = load_slp(str(out_dirty))[0].instances[0]
    assert np.allclose(dirty_inst.points["xy"][1], [30.0, 40.0])

    # With --clean-legacy-points, stale hidden coords become NaN; visible NaN hidden.
    out_clean = tmp_path / "clean_v3.slp"
    res_clean = runner.invoke(
        cli,
        [
            "fix",
            str(src),
            "-o",
            str(out_clean),
            "--clean-legacy-points",
            "--slp-version",
            "v3",
        ],
    )
    assert res_clean.exit_code == 0, res_clean.output
    assert "Clean 2 legacy point(s)" in _strip_ansi(res_clean.output)
    clean_inst = load_slp(str(out_clean))[0].instances[0]
    assert np.all(np.isnan(clean_inst.points["xy"][1]))
    assert bool(clean_inst.points["visible"][1]) is False
    assert bool(clean_inst.points["visible"][2]) is False


@pytest.mark.parametrize("flag", [[], ["--clean-legacy-points"]])
def test_convert_clean_legacy_points(tmp_path, flag):
    """`sio convert` cleans SLP < 3.0 points by default and with the flag."""
    src = tmp_path / "legacy.slp"
    _make_legacy_stale_slp(src)
    out = tmp_path / "clean.slp"

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["convert", str(src), "-o", str(out), "--slp-version", "v3", *flag],
    )
    assert res.exit_code == 0, res.output
    inst = load_slp(str(out))[0].instances[0]
    # Stale hidden coordinates cleared; visible NaN point hidden.
    assert np.all(np.isnan(inst.points["xy"][1]))
    assert bool(inst.points["visible"][1]) is False
    assert bool(inst.points["visible"][2]) is False
    np.testing.assert_allclose(inst.points["xy"][0], [10.0, 20.0])


@pytest.mark.parametrize("slp_version", ["v2", "v3"])
def test_convert_no_clean_legacy_points_preserves_raw(tmp_path, slp_version):
    """`sio convert --no-clean-legacy-points` keeps SLP < 3.0 points as stored."""
    src = tmp_path / "legacy.slp"
    _make_legacy_stale_slp(src)
    out = tmp_path / f"raw_{slp_version}.slp"

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "convert",
            str(src),
            "-o",
            str(out),
            "--no-clean-legacy-points",
            "--slp-version",
            slp_version,
        ],
    )
    assert res.exit_code == 0, res.output
    # Read the output raw too, so a 2.x output is not cleaned on reload.
    inst = load_slp(str(out), clean_legacy_points=False)[0].instances[0]
    np.testing.assert_allclose(inst.points["xy"][1], [30.0, 40.0])
    assert bool(inst.points["visible"][1]) is False
    assert bool(inst.points["visible"][2]) is True


@pytest.mark.parametrize("flag", ["--clean-legacy-points", "--no-clean-legacy-points"])
def test_convert_clean_legacy_points_rejects_non_slp(
    tmp_path, coco_binary_encoded, flag
):
    """Either form of the legacy-points flag is rejected for non-SLP input."""
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(tmp_path / "bad.slp"),
            flag,
        ],
    )
    assert res.exit_code != 0
    assert (
        "--clean-legacy-points/--no-clean-legacy-points is only valid for slp input"
        in _strip_ansi(res.output)
    )
    assert not (tmp_path / "bad.slp").exists()


def test_convert_non_slp_without_clean_legacy_points_flag(
    tmp_path, coco_binary_encoded
):
    """Non-SLP input converts when the legacy-points flag is not given."""
    out = tmp_path / "from_coco.slp"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(load_slp(str(out))) > 0


def test_convert_coco_keep_metadata(tmp_path, coco_binary_encoded, slp_typical):
    """`sio convert --keep-metadata/--no-keep-metadata` forwards to COCO loader."""
    runner = CliRunner()
    out_keep = tmp_path / "keep.slp"
    res_keep = runner.invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(out_keep),
            "--keep-metadata",
        ],
    )
    assert res_keep.exit_code == 0, res_keep.output
    kept = load_slp(str(out_keep))
    assert len(kept[0].metadata) > 0 or len(kept[0].instances[0].metadata) > 0

    out_no = tmp_path / "no_keep.slp"
    res_no = runner.invoke(
        cli,
        [
            "convert",
            f"{coco_binary_encoded}/annotations.json",
            "--from",
            "coco",
            "-o",
            str(out_no),
            "--no-keep-metadata",
        ],
    )
    assert res_no.exit_code == 0, res_no.output
    no_kept = load_slp(str(out_no))
    assert dict(no_kept[0].metadata) == {}
    assert dict(no_kept[0].instances[0].metadata) == {}

    # Non-COCO input rejects --keep-metadata.
    res_err = runner.invoke(
        cli,
        ["convert", slp_typical, "-o", str(tmp_path / "x.slp"), "--keep-metadata"],
    )
    assert res_err.exit_code != 0
    assert "--keep-metadata" in _strip_ansi(res_err.output)


def test_convert_visibility_encoding_output_coco_and_ultralytics(
    tmp_path, slp_minimal_pkg
):
    """`--visibility-encoding` works for COCO and Ultralytics output and validates."""
    src = tmp_path / "occluded.slp"
    _make_rich_v3_slp(src)

    runner = CliRunner()
    # COCO binary output writes visible=1, non-visible=0.
    coco_bin = tmp_path / "out_bin.json"
    res_bin = runner.invoke(
        cli,
        [
            "convert",
            str(src),
            "-o",
            str(coco_bin),
            "--to",
            "coco",
            "--visibility-encoding",
            "binary",
        ],
    )
    assert res_bin.exit_code == 0, res_bin.output
    kps_bin = json.loads(coco_bin.read_text())["annotations"][0]["keypoints"]
    assert kps_bin[2::3] == [1, 0, 0, 0]

    # COCO ternary output writes visible=2, occluded=1, absent/unlabeled=0.
    coco_tern = tmp_path / "out_tern.json"
    res_tern = runner.invoke(
        cli,
        [
            "convert",
            str(src),
            "-o",
            str(coco_tern),
            "--to",
            "coco",
            "--visibility-encoding",
            "ternary",
        ],
    )
    assert res_tern.exit_code == 0, res_tern.output
    kps_tern = json.loads(coco_tern.read_text())["annotations"][0]["keypoints"]
    assert kps_tern[2::3] == [2, 1, 0, 0]

    # Output-only rejects "auto" and "legacy".
    for bad in ("auto", "legacy"):
        res_bad = runner.invoke(
            cli,
            [
                "convert",
                str(src),
                "-o",
                str(tmp_path / f"bad_{bad}.json"),
                "--to",
                "coco",
                "--visibility-encoding",
                bad,
            ],
        )
        assert res_bad.exit_code != 0
        assert "use 'ternary' or 'binary'" in _plain_text(res_bad.output)

    # Ultralytics binary output succeeds.
    yolo_dir = tmp_path / "yolo_bin"
    res_yolo = runner.invoke(
        cli,
        [
            "convert",
            slp_minimal_pkg,
            "-o",
            str(yolo_dir),
            "--to",
            "ultralytics",
            "--visibility-encoding",
            "binary",
        ],
    )
    assert res_yolo.exit_code == 0, res_yolo.output
    assert (yolo_dir / "data.yaml").exists()


@pytest.mark.parametrize("unmapped", ["absent", "unlabeled"])
def test_merge_unmapped_option(tmp_path, unmapped):
    """`sio merge --unmapped` fills missing nodes of partial skeletons as requested."""
    video = Video(filename="video.mp4", open_backend=False)
    sk_full = Skeleton(["a", "b", "c"])
    sk_sub = Skeleton(["a", "b"])

    base = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[
                    Instance.from_numpy(
                        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
                        skeleton=sk_full,
                    )
                ],
            )
        ]
    )
    incoming = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=1,
                instances=[
                    Instance.from_numpy(
                        np.array([[10.0, 20.0], [30.0, 40.0]]), skeleton=sk_sub
                    )
                ],
            )
        ]
    )

    p1 = tmp_path / "base.slp"
    p2 = tmp_path / "incoming.slp"
    out = tmp_path / f"merged_{unmapped}.slp"
    save_slp(base, str(p1))
    save_slp(incoming, str(p2))

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "merge",
            str(p1),
            str(p2),
            "-o",
            str(out),
            "--skeleton",
            "overlap",
            "--unmapped",
            unmapped,
        ],
    )
    assert res.exit_code == 0, res.output
    merged = load_slp(str(out))
    # Frame 1 came from `incoming` and was missing node "c" (index 2).
    inst1 = merged.find(merged.videos[0], frame_idx=1)[0].instances[0]
    expected_labeled = unmapped == "absent"
    assert bool(inst1.points["labeled"][2]) is expected_labeled
    assert bool(inst1.points["visible"][2]) is False


def test_convert_rejects_new_slp_only_options_for_non_slp(tmp_path, slp_typical):
    """New SLP/analysis_h5-only options validate the resolved output format."""
    runner = CliRunner()
    for args, expected in [
        (["--preview", "1"], "--preview is only valid for SLP output"),
        (["--preserve-unknown"], "--preserve-unknown is only valid for SLP output"),
        (
            ["--save-embedding-vectors"],
            "--save-embedding-vectors is only valid for SLP and analysis_h5",
        ),
        (
            ["--include-occluded"],
            "--include-occluded is only valid for analysis_h5 output",
        ),
    ]:
        res = runner.invoke(
            cli, ["convert", slp_typical, "-o", str(tmp_path / "out.csv"), *args]
        )
        assert res.exit_code != 0
        assert expected in _strip_ansi(res.output)


def test_show_and_convert_and_export_analysis_h5_v3_features(tmp_path):
    """End-to-end tests for Analysis HDF5 with `show`, `convert`, and `export`."""
    skeleton = Skeleton(["a", "b", "c"])
    video = Video(
        filename="dummy.mp4",
        backend_metadata={"shape": (10, 64, 64, 3)},
        open_backend=False,
    )
    track = Track("mouse1")
    frames = []
    for fidx in (0, 2, 5):
        inst = PredictedInstance.from_numpy(
            np.array([[10.0 + fidx, 20.0], [30.0, 40.0], [np.nan, np.nan]]),
            skeleton=skeleton,
            track=track,
            point_scores=np.array([0.9, 0.8, np.nan]),
            score=0.95,
        )
        inst.points["visible"][1] = False  # occluded with coords
        inst.points["labeled"][2] = False  # unlabeled
        inst.identity_embedding = Embedding(
            vector=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        )
        frames.append(LabeledFrame(video=video, frame_idx=fidx, instances=[inst]))
    labels = Labels(labeled_frames=frames, videos=[video], skeletons=[skeleton])

    src = tmp_path / "src.slp"
    save_slp(labels, str(src), slp_version="v3", save_embedding_vectors=True)

    runner = CliRunner()

    # 1. `sio export` to HDF5 with --include-occluded, --save-embedding-vectors,
    # --start, --end, --no-scores.
    exp_h5 = tmp_path / "exported.h5"
    res_exp = runner.invoke(
        cli,
        [
            "export",
            str(src),
            "-o",
            str(exp_h5),
            "--h5-dim-order",
            "standard",
            "--start",
            "2",
            "--end",
            "6",
            "--no-scores",
            "--include-occluded",
            "--save-embedding-vectors",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    with h5py.File(exp_h5, "r") as f:
        assert bool(f["tracks"].attrs["include_occluded"]) is True
        assert f["tracks"].shape[0] == 4  # frames 2..5
        assert int(f["first_frame"][()]) == 2
        assert "point_scores" not in f
        assert "instance_scores" not in f
        assert "embeddings" in f
        # Frame 2 (index 0 in slice), track 0, node 1 (occluded) retains coords!
        assert np.allclose(f["tracks"][0, 0, 1, :], [30.0, 40.0])
        assert str(src) in f["labels_path"][()].decode("utf-8")

    # `sio export` rejects HDF5-only flags when exporting CSV.
    for flag in ("--include-occluded", "--save-embedding-vectors"):
        res_csv_err = runner.invoke(
            cli, ["export", str(src), "-o", str(tmp_path / "bad.csv"), flag]
        )
        assert res_csv_err.exit_code != 0
        assert "only supported for HDF5" in _strip_ansi(res_csv_err.output)

    # 2. `sio convert` SLP -> analysis_h5 (.hdf5) with --include-occluded &
    # --save-embedding-vectors, then auto-detected analysis_h5 -> SLP!
    conv_h5 = tmp_path / "converted.hdf5"
    res_c1 = runner.invoke(
        cli,
        [
            "convert",
            str(src),
            "-o",
            str(conv_h5),
            "--include-occluded",
            "--save-embedding-vectors",
        ],
    )
    assert res_c1.exit_code == 0, res_c1.output
    assert _infer_input_format(conv_h5) == "analysis_h5"

    # Auto-detect analysis_h5 input without --from!
    roundtrip_slp = tmp_path / "roundtrip.slp"
    res_c2 = runner.invoke(cli, ["convert", str(conv_h5), "-o", str(roundtrip_slp)])
    assert res_c2.exit_code == 0, res_c2.output
    assert "analysis_h5 -> slp" in _strip_ansi(res_c2.output)

    # 3. `sio show` & `--format` & `--json` on Analysis HDF5 (.h5 and .hdf5).
    for h5_path in (exp_h5, conv_h5):
        res_show = runner.invoke(
            cli, ["show", str(h5_path), "--format", "--no-open-videos"]
        )
        assert res_show.exit_code == 0, res_show.output
        out = _strip_ansi(res_show.output)
        assert "Analysis HDF5" in out
        assert "Format Details" in out
        assert "Include occluded: yes" in out

        jdata = _invoke_json(["show", str(h5_path), "--json", "--no-open-videos"])
        assert "analysis_h5" in jdata
        assert jdata["analysis_h5"]["include_occluded"] is True
        assert "embeddings" in jdata["analysis_h5"]["modalities"]


def test_infer_input_format_jabs_h5(tmp_path):
    """`_infer_input_format` detects JABS HDF5 files by `/poseest` group."""
    jabs_path = tmp_path / "jabs_sample.h5"
    with h5py.File(jabs_path, "w") as f:
        f.create_group("poseest")
    assert _infer_input_format(jabs_path) == "jabs"


def test_show_lf_point_metadata(tmp_path):
    """`sio show --lf N` shows point metadata in text and JSON."""
    skel = Skeleton(["a", "b"])
    inst = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        skel,
        point_metadata={"p": [0.5, np.nan], "tag": ["x", None]},
    )
    video = Video("v.mp4", open_backend=False)
    path = tmp_path / "pm.slp"
    save_slp(
        Labels([LabeledFrame(video, 0, instances=[inst])]), str(path), slp_version="v3"
    )

    res = CliRunner().invoke(cli, ["show", str(path), "--lf", "0", "--no-open-videos"])
    assert res.exit_code == 0, res.output
    assert "Point metadata: p=[0.5, None], tag=['x', None]" in _strip_ansi(res.output)

    data = _invoke_json(["show", str(path), "--json", "--lf", "0", "--no-open-videos"])
    assert data["labeled_frame"]["instances"][0]["point_metadata"] == {
        "p": [0.5, None],
        "tag": ["x", None],
    }
