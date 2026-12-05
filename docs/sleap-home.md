# The shared SLEAP folder (`~/.sleap`)

The SLEAP tools keep their per-user state in one folder, `~/.sleap`, with one
subfolder per tool. This page is the specification of that layout. sleap-io
defines it in [`sleap_io.home`][sleap_io.home] even though sleap-io itself
stores nothing there by default; sleap-connect and the SLEAP desktop app keep
their own copies of the constants below and test them against this page.

```text
~/.sleap/            root ($SLEAP_HOME moves it)
  1.6.3/  *.yaml     legacy SLEAP (<= 1.6): never touched by the new tools
  models/            sleap-nn model cache                ($SLEAP_NN_MODEL_CACHE)
  connect/           sleap-connect worker state           ($SLEAP_CONNECT_HOME)   sensitive
  app/               SLEAP desktop app state                                       sensitive
  io/                reserved for sleap-io
```

## Finding the folders

```python
import sleap_io as sio

sio.sleap_home()                # ~/.sleap, or $SLEAP_HOME
sio.sleap_home_path("models")   # ~/.sleap/models, or $SLEAP_NN_MODEL_CACHE
sio.sleap_home_path("connect")  # ~/.sleap/connect, or $SLEAP_CONNECT_HOME
```

Both take `home=` and `env=` so that tools and tests can resolve the layout for
another home folder or environment without touching the real one. Nothing is
created on disk.

## Layout version 1

| Constant | Value |
|---|---|
| `LAYOUT_VERSION` | `1` |
| `ROOT_DIR_NAME` | `.sleap` |
| `ROOT_ENV` | `SLEAP_HOME` |
| `FOLDERS` | `models` (sleap-nn), `connect` (sleap-connect), `app` (sleap-app), `io` (sleap-io) |
| `SENSITIVE_FOLDERS` | `connect`, `app` |
| `LEGACY_DIR_NAMES` | `connect`: `.sleap-connect`, `.sleap-rtc`; `app`: `.sleap-app` |
| `FOLDER_ENVS` | `models`: `SLEAP_NN_MODEL_CACHE`; `connect`: `SLEAP_CONNECT_HOME`, `SLEAP_RTC_HOME` |

Copies of this table live in sleap-connect (`sleap_connect/home.py`) and in the
desktop app (`src-tauri/src/sleap_home.rs`). Changing the layout means bumping
`LAYOUT_VERSION` and updating every copy in the same release.

## Rules

**Names.** Every tool folder is a lowercase word that starts with a letter.
Legacy SLEAP names its folders after its version (`1.6.3`) and its oldest
releases left loose `*.yaml` files at the top level, so the two can never
collide. Names starting with a digit or a dot are never used for new folders.

**Legacy SLEAP.** Files and folders of legacy SLEAP are never read, moved,
rewritten or deleted, and the new tools never write files at the top level of
`~/.sleap` or change its permissions. Legacy SLEAP creating a new version folder
next to them changes nothing for the new tools.

**Overrides.** The most specific override wins: a folder's own variable (see
`FOLDER_ENVS`), then `$SLEAP_HOME`, then `~/.sleap`. A tool never imports old
folders while an override is set; an override is a deliberate choice, often a
temporary folder in tests or on a cluster.

**Permissions.** The root is created with default permissions (it holds nothing
secret). The sensitive folders are owner-only (`0700`) and their key and token
files `0600`; tools re-apply this every start, including right after an import.

**Sensitive paths.** `connect/` and `app/` (wherever overrides put them, and
under their legacy names) are excluded from everything a paired device, a job or
the app's WebView can reach. The whole of `~/.sleap` is *not* excluded: the model
cache holds nothing secret and jobs on a worker legitimately read and fill it.
[`sensitive_paths()`][sleap_io.home.sensitive_paths] lists the paths.

## Importing the old folders

Before this layout, sleap-connect used `~/.sleap-connect` (earlier
`~/.sleap-rtc`) and the desktop app `~/.sleap-app`. Each tool imports its own old
folder the first time it runs, with these rules:

1. If the destination (`~/.sleap/<name>`) exists as a folder, or as a link to
   one, it wins. Old folders are left as they are; nothing is merged or
   overwritten. An empty destination folder counts as absent.
2. If something else is at a name the layout needs (a file or a broken link at
   `~/.sleap/<name>`, or a file at `~/.sleap`), it is left alone, the tool keeps
   using its old folder (or the old name, for a fresh install) and says so.
3. The source is the newest legacy folder that is a real folder (not a link).
4. sleap-connect does not move its folder while a worker started from it is
   still running; it keeps using the old folder until that worker stops.
5. The move is a single rename within one file system, so an interruption leaves
   either the old or the new state and two tools starting at once cannot both
   move it. If the rename fails (another disk, a file held open on Windows), the
   tool keeps using the old folder for that run and tries again next time.
6. After the move, a link is left at each old name (a symlink on macOS and
   Linux, a directory junction on Windows) so that absolute paths recorded
   before the move keep working, and permissions are re-applied. These steps are
   repeated on every start, so an interrupted import finishes the next time.

Nothing is ever deleted.

## sleap-io's own cache

sleap-io writes nothing to `~/.sleap` on its own: remote files are cached only
when you pass `cache_storage=` (see [Remote loading](remote.md#streaming-modes-caching)).
If you want a stable place for that cache, `sio.sleap_home_path("io") / "cache"`
is reserved for it.
