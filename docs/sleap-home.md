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

These values are copied by hand, so nothing updates the copies automatically.
Changing the layout means bumping `LAYOUT_VERSION` and updating every copy in the
same release:

- sleap-connect: `sleap_connect/home.py` and the exclusion list in
  `sleap_connect/protocol_v1/security.py`.
- The desktop app: `src-tauri/src/sleap_home.rs`, and the exclusion lists in
  `src-tauri/src/managed_worker.rs`, `src-tauri/capabilities/default.json` and
  `src/stores/managedWorkerStore.ts`.
- sleap-nn (root and `models` only): `sleap_nn/model_sources.py`.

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
`FOLDER_ENVS`), then `$SLEAP_HOME`, then `~/.sleap`. A blank variable counts as
unset.

- `$SLEAP_HOME` counts as an override, whatever non-blank value it has (even
  `~/.sleap`): while it is set, no tool imports a legacy folder, leaves a link at a
  legacy name, or uses a legacy folder in place of its own.
- A folder's own variable has the same effect for that folder.
- If `$SLEAP_HOME` is set and something that is not a folder blocks
  `$SLEAP_HOME/<name>`, the tool still resolves to `$SLEAP_HOME/<name>` and fails
  with a clear error naming the blocker, never falling back to a legacy folder.
- If a folder's own variable points at something that is not a folder, the tool
  likewise fails with a clear error naming it and never falls back.

**Permissions.** On macOS and Linux:

- `connect/` and `app/` are owner-only (`0700`), wherever an override puts them.
- Key and token files inside them are `0600`.
- The root, `models/` and `io/` get default permissions; they hold nothing secret.
- Tools re-apply the owner-only modes on every start, including right after an
  import, and never change the permissions of a root that already exists.

On Windows, tools set no permissions and rely on those of the user's profile.

**Sensitive paths.** `connect/` and `app/` (wherever overrides put them, and
under their legacy names) are excluded from everything a paired device, a job or
the app's WebView can reach. The whole of `~/.sleap` is *not* excluded: the model
cache holds nothing secret and jobs on a worker legitimately read and fill it.
[`sensitive_paths()`][sleap_io.home.sensitive_paths] lists the paths, including
`connect/` and `app/` in `$SLEAP_HOME` and `~/.sleap` when an override points
elsewhere, since an earlier run may have left secrets there.

**SLEAP Share credentials.** The two clients keep their tokens apart:

- The desktop app keeps its token in `app/sleap-share.json`, so all the rules for
  `app/` cover it.
- The `sleap-share` Python client keeps its token outside the SLEAP folder: in the
  system keyring, or else in a `credentials` file in the operating system's config
  folder for `sleap-share` (on Linux, `~/.config/sleap-share/`). `$SLEAP_HOME` does
  not move it and `sensitive_paths()` does not list it.

## Importing the old folders

Before this layout, sleap-connect used `~/.sleap-connect` (earlier
`~/.sleap-rtc`) and the desktop app `~/.sleap-app`. Each tool imports its own old
folder the first time it runs with no override set, following the rules below.
While an override is set, none of them apply (see [Rules](#rules)).

1. If the destination (`~/.sleap/<name>`) exists as a folder, or as a link to
   one, it wins. Old folders are left as they are; nothing is merged or
   overwritten. An empty destination folder counts as absent.
2. If something else is at a name the layout needs (a file or a broken link at
   `~/.sleap/<name>`, or a file at `~/.sleap`), it is left alone, the tool keeps
   using its old folder (or the old name, for a fresh install) and says so.
3. The source is the newest legacy folder that is a real folder. A folder that is
   itself a link (a symlink, or a directory junction on Windows) is never a
   source: it is left alone and skipped as if it did not exist.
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
