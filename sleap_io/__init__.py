"""This module exposes all high level APIs for sleap-io."""

import os
import sys

import lazy_loader as lazy

# Version is lightweight, keep it eager
from sleap_io.version import __version__

# Lazy load everything else using lazy_loader
__getattr__, __dir__, __all__ = lazy.attach(
    __name__,
    submodules=["io", "model", "codecs"],
    submod_attrs={
        # I/O functions from sleap_io.io.main
        "io.main": [
            "load_alphatracker",
            "load_analysis_h5",
            "load_coco",
            "load_csv",
            "load_dlc",
            "load_dlc_project",
            "load_dlc_splits",
            "load_file",
            "load_geojson",
            "load_jabs",
            "load_labels_set",
            "load_labelstudio",
            "load_leap",
            "load_nwb",
            "load_trackmate",
            "load_skeleton",
            "load_slp",
            "load_ultralytics",
            "load_video",
            "save_analysis_h5",
            "save_coco",
            "save_csv",
            "save_file",
            "save_geojson",
            "save_jabs",
            "save_labelstudio",
            "save_nwb",
            "save_skeleton",
            "save_slp",
            "save_ultralytics",
            "save_video",
            "load_label_images",
            "save_label_images",
            "merge_label_images",
        ],
        # Video reading functions from sleap_io.io.video_reading
        "io.seq": ["SeqVideo"],
        "io.nvdec": [
            "NVDECVideoReader",
            "is_nvdec_available",
            "probe_nvdec",
        ],
        "io.video_reading": [
            "VideoBackend",
            "CropVideoBackend",
            "get_default_decoder_threads",
            "get_default_frame_timestamps",
            "get_default_image_plugin",
            "get_default_video_plugin",
            "set_default_decoder_threads",
            "set_default_frame_timestamps",
            "set_default_image_plugin",
            "set_default_video_plugin",
            "get_available_video_backends",
            "get_available_image_backends",
            "get_installation_instructions",
        ],
        # Video writing from sleap_io.io.video_writing
        "io.video_writing": ["VideoWriter"],
        # Streaming label image writer and the save layout from sleap_io.io.slp
        "io.slp": ["LabelImageWriter", "SlpLayoutWarning", "resolve_slp_version"],
        # The process-wide switch for the format 3.0 defaults
        "io.format_defaults": ["get_v3_defaults", "set_v3_defaults", "v3_defaults"],
        # Remote URL loading helpers from sleap_io.io._remote
        "io._remote": ["clear_remote_cache", "RemoteIOError", "download"],
        # Rendering from sleap_io.rendering
        "rendering.core": ["render_video", "render_image"],
        "rendering.colors": ["get_palette"],
        "rendering.callbacks": ["RenderContext", "InstanceContext"],
        "rendering.overlays": [
            "draw_rois",
            "draw_masks",
            "draw_bboxes",
            "draw_centroids",
            "draw_label_image",
            "draw_trails",
        ],
        # Model classes from sleap_io.model.*
        "model.camera": [
            "Camera",
            "CameraGroup",
            "FrameGroup",
            "InstanceGroup",
            "RecordingSession",
        ],
        "model.category": ["Category"],
        "model.embedding": ["Embedding"],
        "model.event": ["Event", "EventType", "UserEvent", "PredictedEvent"],
        "model.identity": ["Identity"],
        "model.instance": [
            "Instance",
            "Instance3D",
            "PointState",
            "PredictedInstance",
            "PredictedInstance3D",
            "Track",
        ],
        "model.labeled_frame": ["LabeledFrame"],
        "model.bbox": ["BoundingBox", "UserBoundingBox", "PredictedBoundingBox"],
        "model.centroid": [
            "Centroid",
            "UserCentroid",
            "PredictedCentroid",
            "CENTROID_SKELETON",
            "get_centroid_skeleton",
        ],
        "model.label_image": [
            "LabelImage",
            "UserLabelImage",
            "PredictedLabelImage",
            "normalize_label_ids",
        ],
        "model.labels": ["Labels"],
        "model.mask": [
            "SegmentationMask",
            "UserSegmentationMask",
            "PredictedSegmentationMask",
        ],
        "model.labels_set": ["LabelsSet"],
        "model.matching": ["MatchResult"],
        "model.preview": ["PreviewFrame"],
        "model.roi": ["AnnotationType", "ROI", "UserROI", "PredictedROI"],
        "model.skeleton": [
            "Edge",
            "Node",
            "Skeleton",
            "Symmetry",
            "infer_symmetry_pairs_by_name",
        ],
        "model.suggestions": ["SuggestionFrame"],
        "model.video": ["Video"],
        # Transform module
        "transform.core": ["Transform"],
        "transform.video": ["transform_labels", "transform_video"],
        # Shared per-user SLEAP folder layout (~/.sleap)
        "home": ["sleap_home", "sleap_home_path"],
    },
)

# Add __version__ to __all__ (it's not in lazy_loader's __all__)
__all__ = ["__version__"] + __all__

# Force eager imports when EAGER_IMPORT=1 (used for testing and docs)
# The EAGER_IMPORT environment variable is set by:
# - tests/conftest.py (for pytest)
# - .github/workflows/docs.yml (for docs build)
# This ensures griffe/mkdocstrings can find all documented symbols
#
# Also auto-detect mkdocs runs (mkdocs imports griffe which imports us)
_is_mkdocs = "mkdocs" in sys.modules or "griffe" in sys.modules
if os.getenv("EAGER_IMPORT") or _is_mkdocs:
    # Trigger all lazy imports and add them to __dict__ for griffe/mkdocstrings
    _current_module = sys.modules[__name__]
    for _attr in list(__all__):
        if _attr != "__version__":
            try:
                # Get the attribute (triggers lazy import)
                _obj = __getattr__(_attr)
                # Add to module __dict__ so griffe can find it
                setattr(_current_module, _attr, _obj)
            except Exception:
                pass  # Ignore any import errors
    del _attr, _obj, _current_module
