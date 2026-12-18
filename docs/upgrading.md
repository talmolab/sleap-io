# Upgrading to 0.10

**sleap-io 0.10 is backwards compatible by default for SLP files.** It reads every SLP file older releases wrote and the new format 3.0, and it writes the 2.x layout that sleap-io 0.9 and SLEAP 1.6 open. Anything that would change what an SLP file holds, or what a default produces in one, is opt-in, with one exception: loading a file older than 3.0 now clears stale coordinates on hidden points (see [Changes that remain](#changes-that-remain)). Saves can also add a small, optional `/preview` group of thumbnails, which older readers ignore. A few changes to the in-memory model and to exports to other formats happen by default; they are listed below.

This page lists what you can opt in to, the changes in behaviour that remain, the Python and PyAV versions 0.10 needs, and which versions work together.

## Nothing changes unless you opt in

| What | Default (as in 0.9, except where noted) | Opt in with | What you get |
| --- | --- | --- | --- |
| The SLP layout a save writes | The 2.x layout, unless the labels were loaded from (or last saved as) format 3.0, or hold content only format 3.0 stores, such as occluded estimates or skeletons too large for the 2.x layout (then format 3.0, with a warning; 0.9 always wrote 2.x) | `slp_version="v3"` (`--slp-version v3`) | Always format 3.0. `slp_version="v2"` always writes the 2.x layout. See [Which layout a save writes](formats/slp.md#which-layout-a-save-writes). |
| COCO and Ultralytics keypoint visibility | `v=0` hidden with no location, any other code visible, nothing marked verified | `visibility_encoding="ternary"` or `"auto"`, `v0_as` | With the ternary reading, `v=0` unlabeled, `v=1` occluded with its coordinates, labeled points verified. `"binary"` (which `"auto"` picks for files with `v=1` but no `v=2`) reads `v>0` as visible; `v0_as="absent"` keeps `v=0` hidden. See [Keypoint visibility](formats/coco.md#keypoint-visibility). |
| COCO annotation fields | Not kept | `keep_metadata=True` | Ids, `iscrowd`, `area` and file names kept as record metadata, which `save_coco` reuses |
| Nodes added by a skeleton change or a merge | Hidden with no location | `unmapped="unlabeled"` | Unlabeled, so training ignores them |

**One switch for all of them.** `sio.set_v3_defaults(True)`, `with sio.v3_defaults(): ...`, or the environment variable `SLEAP_IO_V3_DEFAULTS=1` turn every newer default above on for a whole process; `sio.set_v3_defaults(False)` turns them off again, and `None` defers to the environment variable. Explicit options always win over it.

A `Labels` object remembers the layout it was last saved in: once it has been saved as format 3.0 (by choice, or inside `with sio.v3_defaults():`), its later saves with no option stay in format 3.0, so a file never changes layout without being asked to.

```python
import sleap_io as sio

labels = sio.load_slp("old_project.slp")          # hidden points cleaned to ABSENT
labels.save("copy.slp")                            # 2.x layout: SLEAP 1.6 opens it

labels.save("copy.v3.slp", slp_version="v3")       # format 3.0, by choice

with sio.v3_defaults():                            # all newer defaults at once
    coco = sio.load_coco("person_keypoints.json")  # v=0 unlabeled, v=1 occluded
    coco.save("coco.slp")                          # format 3.0
```

Points marked as not labeled, occluded estimates and record metadata can only be saved in format 3.0, which is why the readings that create them are opt-in. Labels built in memory or loaded from format 3.0 can hold occluded estimates without opting in, and a save of such labels writes format 3.0 with a warning.

Metadata on single points (`Instance.point_metadata`, new in 0.10.0a4) is also stored only in format 3.0, so labels that hold any are saved in it, with a `SlpLayoutWarning`; `slp_version="v2"` drops it with a warning. Two things to check:

- **Older 0.10 pre-releases lose it.** 0.10.0a3 opens a file with point metadata, but drops it when it saves the file again. So does sleap-io.js up to 0.6.0-alpha.6.
- **`Labels.check_metadata()` returns two more tables**, `"points"` and `"pred_points"`. It can now also raise `ValueError` (a column that no longer has one value per point) and `OverflowError` (an integer beyond 64 bits), not only `TypeError`.

## Changes that remain

These hold whatever you opt in to. Only the last one can raise an error.

- **Loading a file older than 3.0 cleans its points.** sleap-io 0.9 read the points of these files as stored. 0.10 clears the stale coordinates the SLEAP GUI leaves on hidden points, keeping them labeled as absent (`PointState.ABSENT`, hidden as in 0.9), and hides visible points without coordinates (`clean_legacy_points=True`, the default). Saving such a file again therefore drops those stale coordinates. Pass `load_slp(..., clean_legacy_points=False)` (`sio convert --no-clean-legacy-points`) to keep the raw stored points verbatim for lossless round-trips, or `load_slp(..., legacy_hidden="unlabeled")` to read legacy hidden points as unlabeled (`PointState.UNLABELED`). See [Files before 3.0](formats/slp.md#files-before-30).
- **Hidden points with coordinates are occluded estimates.** In format 3.0 files and labels built in memory, sleap-io 0.10 treats a hidden point with finite coordinates as an occluded estimate (`PointState.OCCLUDED`), so an instance whose points are all occluded that way is not `is_empty`, `Labels.clean(empty_instances=True)` keeps it, and the COCO and Ultralytics exports write those coordinates as occluded keypoints. `Instance.numpy()` still returns NaN for hidden points, as before. For files older than 3.0, the SLEAP GUI leaves the last position on a node it hides, so `load_slp` clears those stale coordinates by default (`clean_legacy_points=True`, keeping them as `PointState.ABSENT`); pass `clean_legacy_points=False` to preserve raw stored legacy coordinates verbatim. In the 2.x layout an occluded estimate can't be told from a stale position on reload, so a save with the default `slp_version="auto"` writes labels holding one in format 3.0, with a `SlpLayoutWarning` (labels loaded from a file older than 3.0 with `clean_legacy_points=False` keep the 2.x layout: their hidden coordinates are the file's stale positions). An explicit `slp_version="v2"` writes the estimates with a warning, and loading that file clears them by default. Ways a default save meets occluded estimates, and so writes format 3.0 with a warning, include: `Instance.from_numpy` with a visible column of 0 and finite coordinates; `Instance.set_hidden(..., keep_location=True)` or setting `points["visible"] = False` without clearing the coordinates; a crop or other transform (`sio transform`, `transform_labels`) that moves a labeled point outside the frame (see [Points outside the frame](transforms.md#points-outside-the-frame)); NWB annotations with `node_visibility=False` and a finite location; Analysis HDF5 files written with `include_occluded=True`; and COCO or Ultralytics `v=1` read as occluded. Use `set_hidden()` without `keep_location`, or NaN coordinates, for points with no location.
- **`is_empty` and `Labels.update_from_numpy`.** An instance is empty when no labeled point has a location. `Labels.update_from_numpy` marks finite coordinates visible and labeled (in 0.9 a finite value left a hidden point hidden), and NaN hides a point that was visible (in 0.9 NaN left the point unchanged).
- **A lazily loaded `numpy()` and `Labels.update_from_numpy()` start at frame 0,** matching an eagerly loaded `numpy()` and `from_numpy()`. In 0.9 a lazy `numpy()` started at the first labeled frame and `Labels.update_from_numpy()` shifted every row by the first labeled frame's index (double-shifting eager `numpy()` arrays whenever frame 0 was unlabeled). `Labels.update_from_numpy(..., first_frame=0)` now takes an explicit `first_frame` offset for callers updating from a sliced array.
- **The `complete` point field is now called `verified`.** `points["complete"]` (on arrays, single points and rows of an instance) still works, with a `DeprecationWarning`. The dictionary codec (`to_dict`, layout version 1.1.0) names the key `verified`, with no alias, and keeps hidden points' coordinates; the "points" dataframe has a new `labeled` column, and Analysis HDF5 files gain a `point_labeled` dataset.
- **The points dtype has a `labeled` field.** Code that builds structured point arrays by hand needs it. `Instance.from_numpy` with five columns takes `x, y, visible, verified, labeled`.
- **Exports and hidden points.** Label Studio skips hidden points. NWB predictions leaves a hidden point's frame out of that node's series (it reads back as NaN; 0.9 wrote the coordinates). NWB annotations writes occluded estimates with their coordinates and `node_visibility=False` (0.9 wrote NaN).
- **Saves can embed preview frames.** `save_slp` (`preview="auto"`, the default) keeps preview frames the labels already hold and adds one downscaled JPEG frame when a local, non-embedded video has been read (its reader is open, or its shape was read from the file). They go in an optional `/preview` group that doesn't change `format_id` or the layout, and that sleap-io 0.9 and SLEAP ignore. Pass `preview=False` to write none. See [Preview Frames](formats/slp.md#preview-frames).
- **Analysis HDF5 names are variable-length UTF-8 strings.** `track_names`, `node_names` and `edge_names` were fixed-width byte strings (NumPy `S` dtype) in 0.9 and 0.10.0a0; they are now variable-length UTF-8 strings, like the new string datasets in the format. In h5py, `f["node_names"][:]` now returns an object array of `bytes` instead of an `S` array, so code that relied on the `S` dtype (its `.itemsize`, or `np.char` functions) needs changing; decoding each element with `.decode("utf-8")`, or reading with `f["node_names"].asstr("utf-8")[:]`, works for both (plain `.asstr()` fails on older files with non-ASCII names, whose UTF-8 bytes are tagged ASCII). Other HDF5 readers may return them as a different type too: MATLAB's `h5read`, for example, returns fixed-width strings as a padded character array but variable-length ones as a cell or string array. sleap-io reads both kinds. See [Analysis HDF5](formats/analysis_h5.md).
- **Variable frame rate videos read the right frames.** In 0.9, jumping to a frame of a video whose frames are not evenly spaced in time (phone recordings, dropped frames) returned another frame with every plugin, while reading in order returned the right ones. With PyAV installed, the `opencv` and `pyav` plugins now read the timestamp of every frame from the index of such MP4 and MOV files (milliseconds, whatever the file size), so a read of any frame returns the one that reading in order returns, and the frame count can change. **Labels made on such a video by jumping to frames may belong to other images than the ones now shown**: see [Frame reads that differ from 0.10.0a1](#frame-reads-that-differ-from-0100a1) for which videos are affected and how to go back. MKV files have no such index; pass `frame_timestamps="scan"` to read their frame timestamps too (about 2 s per hour of video on an SSD), which also makes their frame counts exact. See [Variable frame rate videos](model/video.md#variable-frame-rate-videos).
- **TIFF stacks of non-square frames open the right way round.** In 0.9 and 0.10.0a1, a `(frames, height, width)` stack whose sizes all differ, such as `tifffile.imwrite` saves, opened as `(height, width, frames)`. Its pages are now the frames. Color stacks of one or three frames, such as `(3, height, width, 3)`, were read as `"CHWT"`, which mixed up their frames and color channels; they are now read as `"THWC"`. Axes saved by ImageJ or in OME metadata, and pages with no metadata, now tell the layout whatever the shape, so stacks with several channels or depth slices open with one per frame. An RGBA or planar RGB image with no metadata opens as one color frame, not one frame per channel. `video.shape` now reports 4 channels for RGBA and 4-sample stacks, where 0.9 reported 3 but returned frames with 4, so code that sizes anything from `video.shape[-1]` sees 4. Three things to check:
    - **Stacks saved from a `(height, width, frames)` array.** By default, `tifffile.imwrite` and imageio write such an array one row per page, so it can't be told from a stack of frames. If its frames aren't square, it opened correctly before and now opens as `"THW"`. Open it with `sio.load_video(path, format="HWT")`.
    - **Stacks with as many frames as rows,** such as 480 frames of 480x640, still open as `"HWT"` if `tifffile.imwrite` or imageio saved them without axes, since they can't be told from square frames saved as `(height, width, frames)`. Open them with `format="THW"`, or save them with `tifffile.imwrite(path, stack, metadata={"axes": "TYX"})`.
    - **Labels can move to other frames** in an SLP file that doesn't store the layout of its TIFF stack. SLP files store it unless the video was closed, or its file was missing from the start, when the labels were saved. To go back to the layout of earlier versions for the video at index `i`, run this and save the labels: `labels.videos[i].backend_metadata["format"] = "HWT"`, then `labels.videos[i].open()` (use `"CHWT"` for color stacks, and `"THWC"` for ones with separate channels or depth slices).

    See [TIFF stacks](model/video.md#tiff-stacks).
- **`save_coco` writes the box area** instead of 0, which changes COCO keypoint similarity (OKS) scores computed from exported files.
- **Saved files mask URL passwords and tokens.** A video or labels file opened from a link with a password or a token-like parameter (`token`, `access_token`, `x-amz-security-token`, `sas`, `sig`) is saved with the secret masked, so a video whose link needs it won't reopen from the saved file until it is given the link again. S3 and GCS signed links are saved whole (see [Credentials in saved files](remote.md#credentials-in-saved-files)).
- **`LabelsSet.save` passes SLP options on** to `save_slp`, so an argument it doesn't accept now raises a `TypeError` instead of being ignored.

## Frame reads that differ from 0.10.0a1

Since 0.10.0a1 (and 0.9), the image that `video[i]` returns, and `len(video)`, can change for some videos. All of these must hold:

- **PyAV is installed.** It is used to read the timestamps even when OpenCV reads the frames, so the same script can return different frames on two machines if only one of them has PyAV. Without PyAV, nothing changes.
- **The video is read with the `opencv` plugin (the default when installed) or the `pyav` plugin.** The `FFMPEG` plugin reads as before.
- **It is a local MP4 or MOV file whose header does not show evenly spaced frames**: phone and screen recordings, recordings that dropped frames, and videos cut without re-encoding. MKV and WebM change only with `frame_timestamps="scan"`. AVI files, image sequences, HDF5 files, frames embedded in a `.pkg.slp` and videos opened from a URL don't change this way.

In those videos, a read that jumps to a frame used to land on another frame, often a few frames away, and now lands on the one that reading in order returns. Files whose frames are in fact evenly spaced return the same frames either way. Labels keep their frame indices, so if frames were labeled after jumping to them in an affected video, the labels may now be shown on a different image. Check a few labeled frames before retraining or exporting from such a project.

**To read frames as before,** run this first, before loading any labels or videos:

```python
import sleap_io as sio

sio.set_default_frame_timestamps("off")
```

It holds for the current process. Videos sent from it to worker processes (data loaders, `multiprocessing`) keep reading as they do here, but a worker that loads labels or videos itself needs the same line. For one video, pass `frame_timestamps="off"` to `sio.load_video`, or call `video.open(frame_timestamps="off")`; the choice is kept when that video is reopened, copied or pickled. It is not saved in labels files, so make it again after loading one.

`"off"` does not undo fixes to the `pyav` plugin itself, which 0.10.0a2 also has: jumping to frames in open-GOP video (the x265 default) and in AVI files with B-frames now lands on the right ones, and the first frame of a video whose grayscale is detected can differ by a level or two.

## Format 3.0 files written by 0.10.0a3

From 0.10.0a3, a format 3.0 file stores its skeletons in a `/skeletons_json` dataset instead of the `metadata/json` attribute, which HDF5 limits to 64 KB. Files in the 2.x layout, which a save writes by default, are not affected.

- **0.10.0a0 to 0.10.0a2 can't open these files.** They refuse them with `requires SLP features this version of sleap-io doesn't support (skeletons_json); upgrade sleap-io to read it`. 0.10.0a3 reads the format 3.0 files those pre-releases wrote.
- **Skeletons too large for the 2.x layout can now be saved.** A skeleton of a few hundred nodes with many edges takes more than 64 KB in the 2.x layout, and saving it failed in every layout. A default save now writes such labels in format 3.0, with a `SlpLayoutWarning`. `slp_version="v2"` raises a `ValueError` that says to save as format 3.0.
- **Code that reads skeletons with h5py** finds no `skeletons` or `nodes` keys in the `metadata/json` attribute of these files. Use `sio.load_slp`, or read the dataset (see [Skeletons](formats/slp.md#skeletons)).

## Changes since 0.10.0a3

- **`gs://` is read over HTTP only.** sleap-io reads `gs://` and `gcs://` URLs with gcsfs's HTTP client, so a process that loaded labels or videos from Google Cloud Storage can start forked workers (PyTorch data loaders, `multiprocessing` with the `"fork"` start method) without them hanging. Rapid Storage (zonal) buckets, which gcsfs reads over gRPC, can't be read through sleap-io. See [Supported schemes](remote.md#supported-schemes-install-matrix).
- **Reading a file from a URL no longer freezes now and then.** If Python's garbage collector happened to free an HDF5 object on the thread that downloads the data, the program waited forever. Automatic garbage collection is now paused while HDF5 waits for a download.
- **Asking about a video no longer leaves its decoder open.** `len(video)`, `video.shape`, `video.fps` and `repr(video)` close the reader they had to open, so going through the videos of a large project no longer holds a decoder, with its threads and buffers, per video. Reading frames keeps the reader open as before, and videos at a URL keep theirs. `labels.close_videos()` closes the readers of every video of a project while keeping the videos usable. See [Open readers and decoder threads](model/video.md#open-readers-and-decoder-threads).
- **Decoder threads can be set.** `sio.set_default_decoder_threads(n)` sets how many threads each reader opened afterwards by the `opencv` and `pyav` plugins decodes with, and `decoder_threads=n` (`load_video`, `Video.from_filename`) sets it for one video. Fewer threads per video save memory when many videos are open at once.

## Changes since 0.10.0a4

- **Equal categories are one catalog entry in SLP files.** A detection given its category as a string (`category="mouse"`) gets a `Category` object of its own, and earlier versions stored one catalog entry per object, so a file of N boxes of one class held N entries with the same name. A save now writes categories that are equal by both `name` and `metadata` as one entry that all of their detections link to. Loading does the same for files already written the old way: `labels.categories` holds each such category once, and the detections share that one object. Three things to check:
    - **`len(labels.categories)` can be smaller after loading** a file whose catalog repeated entries, and smaller after a save and reload than it was in memory. Saving does not change the objects in memory.
    - **Detections that had separate but equal `Category` objects share one after loading,** so changing its `name` or `metadata` changes it for all of them.
    - **Two categories with the same name are kept apart only if their metadata differs.** If you rely on two categories that are equal in both, give one of them a metadata entry.

    Older versions read the files this one writes. See [Categories](formats/slp.md#categories).

## Python and PyAV

- **Python 3.11 or newer.** sleap-io 0.10 no longer supports Python 3.10; the 0.9.x releases remain available for it.
- **Pillow 9.1 or newer** is now a declared requirement. sleap-io already imported it (for video frame reads, frame transforms and preview frames) and got it through imageio, which allows older Pillow releases that lack the `Image.Resampling` API sleap-io uses. Pillow 9.1 and 9.2 have no wheels for Python 3.11 or newer, so in practice that means Pillow 9.3 or newer.
- **PyAV 18.1.1 or newer** in the `pyav` and `all` extras (19.0.0 to 19.0.2 excluded). Older PyAV can hang forever when a video read through PyAV is closed or freed right after a read, if another library (torchvision, for example) has turned on PyAV's logging; 18.1.1 fixes that case, and 19.0.0 to 19.0.2 were released before the fix. sleap-io converts frames to RGB as it did with older PyAV, so 8-bit planar YUV (4:2:0, 4:2:2, 4:4:4), grayscale, RGB and palette videos read back the same pixels as in 0.9. Videos with 4:2:0 color at more than 8 bits per sample (most 10-bit H.264, HEVC and AV1), and the 8-bit NV12, NV21 and YUV410 layouts, read back with different colors along color edges: about 2 levels on average, but about 5% of pixels by more than 32 levels, while brightness changes much less. This comes from the newer FFmpeg in PyAV 18 upsampling the color planes differently, which sleap-io cannot undo. PyAV 18.1.1 has no wheel for Apple Silicon Macs on macOS 13 (it needs macOS 14 or newer there), so on such a Mac `pip` would try to build PyAV from source, which needs FFmpeg's development libraries and usually fails without them.

## Which versions work together

| | Python | Reads | Writes by default | Accepted by |
| --- | --- | --- | --- | --- |
| sleap-io 0.9.5 / 0.9.6 | 3.10 and newer | SLP up to 2.8; refuses 3.0 with a clear message | 2.x | SLEAP 1.6.4 and later, sleap-nn 0.3.1 and later (0.3.x) |
| sleap-io 0.9.4 and older | Check the release's requirements | SLP up to 2.x; fails on 3.0 with an h5py `TypeError` | 2.x | Check the release's requirements: SLEAP 1.6.4 and later and sleap-nn 0.3.1 and later accept 0.9.3 and 0.9.4 too |
| sleap-io 0.10 | 3.11 and newer | SLP 1.x, 2.x and 3.0 | 2.x, unless 3.0 is needed or asked for | sleap-nn 0.4.x. The SLEAP 1.6 app can't install it, but opens the 2.x files it writes. |

If you see `TypeError: Accessing a group is done with bytes or str, not <class 'tuple'>` when opening a file, it is a format 3.0 file read by sleap-io 0.9.4 or older: upgrade sleap-io, or save the file again with `slp_version="v2"`.
