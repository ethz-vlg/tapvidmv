"""Build an aggregate TAPVid-MV evaluation report."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np

from tapvidmv.evaluation.evaluate_model import STRUCTURAL_VIEW_KEYS, get_average_over_metrics
from tapvidmv.predictors.reconstruction_conditioned import MODEL_NAMES
from tapvidmv.predictors.reconstruction_sources import RECONSTRUCTION_SOURCES

SUMMARY_COLUMNS = [
    ("AJ", "all", "average_jaccard"),
    ("PTS", "all", "average_pts_within_thresh"),
    ("QV", "query_view", "average_pts_within_thresh"),
    ("NQV", "non_query_view", "average_pts_within_thresh"),
    ("OA", "all", "occlusion_accuracy"),
]
WORLD_COLUMNS = [
    ("W-PTS", "average_pts_within_thresh"),
    ("W-OA", "occlusion_accuracy"),
    ("W-EPE", "epe"),
    ("W@1", "pts_within_1"),
    ("W@2", "pts_within_2"),
    ("W@4", "pts_within_4"),
    ("W@8", "pts_within_8"),
    ("W@16", "pts_within_16"),
]
RECONSTRUCTION_COLUMNS = [
    ("D-AbsRel", ("depth", "abs_rel"), "lower", "scalar"),
    ("D-δ1", ("depth", "delta1"), "higher", "metric"),
    ("D-Cov", ("depth", "coverage"), "higher", "metric"),
    ("K-Ray°", ("intrinsics", "ray_error_deg"), "lower", "scalar"),
    ("Pose-AUC", ("extrinsics", "auc_30"), "higher", "metric"),
    ("PM-AUC", ("pointmap", "auc10cm"), "higher", "metric"),
    ("PM-EPE", ("pointmap", "epe_m"), "lower", "scalar"),
]
VIZ_COLUMNS = ["D", "M", "R"]
META_COLUMNS = ["N", "V", "Hash"]
HASH_BADGE_PALETTE = [
    ("#fee2e2", "#fff7ed", "#ef4444", "#7f1d1d"),
    ("#ffedd5", "#fef3c7", "#f97316", "#7c2d12"),
    ("#fef9c3", "#ecfccb", "#ca8a04", "#713f12"),
    ("#dcfce7", "#d1fae5", "#16a34a", "#14532d"),
    ("#ccfbf1", "#cffafe", "#0d9488", "#134e4a"),
    ("#dbeafe", "#e0f2fe", "#2563eb", "#1e3a8a"),
    ("#e0e7ff", "#ede9fe", "#4f46e5", "#312e81"),
    ("#f3e8ff", "#fae8ff", "#9333ea", "#581c87"),
    ("#fce7f3", "#ffe4e6", "#db2777", "#831843"),
    ("#e2e8f0", "#f1f5f9", "#475569", "#1e293b"),
    ("#cffafe", "#dbeafe", "#0891b2", "#164e63"),
    ("#ede9fe", "#fce7f3", "#7c3aed", "#4c1d95"),
]

THRESHOLDS = [1, 2, 4, 8, 16]
METRICS_SENTINEL = "metrics.json"
IGNORED_METHOD_DIRS = {
    "BKP",
    "omega_demo_inputs",
    "previews",
    "preview",
    "report",
    "reports",
    "vdpm_demo_inputs",
}
METHOD_ORDER = [f"reconstruction__{name}" for name in MODEL_NAMES] + [
    "reconstruction__st4rtrack",
    "reconstruction__lapa",
]
ALLOWED_RECONSTRUCTION_SOURCES = set(RECONSTRUCTION_SOURCES)
STANDALONE_METHODS = {
    "4rc",
    "any4d",
    "l4p",
    "omnix",
    "omnix_monocular",
    "spatialtrackerv2",
    "st4rtrack",
    "vdpm",
}
DEPTH_SOURCE_ORDER = {
    "standalone": 0,
    "vggt_omega": 1,
    "vggt": 2,
    "pi3": 3,
    "pi3x": 4,
    "dust3r": 5,
    "gt": 99,
}
DEFAULT_HIDDEN_METHODS = {
    "reconstruction__copycat",
    "reconstruction__cotracker1_offline",
    "reconstruction__cotracker1_online",
    "reconstruction__cotracker2_offline",
    "reconstruction__cotracker2_online",
    "reconstruction__mvtracker_cleandepth",
}
SCALING_SECTIONS = [
    (
        "median_on_queries",
        "Query-Median Scaling",
        "Camera-space 3DPT evaluates predicted camera-frame 3D tracks after one median scale estimated from query-frame depths.",
    ),
    (
        "median",
        "Global-Median Scaling",
        "Camera-space 3DPT evaluates predicted camera-frame 3D tracks after one median scale estimated from all finite GT-visible predictions.",
    ),
]
WORLD_SCALING_SECTIONS = [
    (
        "median",
        "Global-Median Scaling",
        "World-space 3DPT evaluates predicted world-frame tracks after one median scale estimated from all finite GT-visible predictions.",
    ),
    (
        "median_on_queries",
        "Query-Median Scaling",
        "World-space 3DPT evaluates predicted world-frame tracks after one median scale estimated from each track's query frame.",
    ),
]
DATA_SOURCE_ORDER = [
    "droid",
    "perpetua",
    "waymo",
    "hi4d",
    "harmony4d",
    "hi4d_test",
]
DEFAULT_DEPTH_SOURCE = "GT"
STANDALONE_DEFAULT_DEPTH_SOURCE = "-"
STANDALONE_DEPTH_SOURCE_NAMES = {
}
DEPTH_SOURCE_NAMES = {
    "vdpm": "V-DPM",
    "vggt_omega": "VGGT-Omega",
    "vggt": "VGGT",
    "pi3": "Pi3",
    "pi3x": "Pi3X",
    "dust3r": "DUSt3R",
}
METHOD_DISPLAY_NAMES = {
    "4rc": "4RC",
    "any4d": "Any4D",
    "l4p": "L4P",
    "omnix": "OmniX",
    "omnix_monocular": "OmniX (monocular)",
    "copycat": "CopyCat",
    "cotracker1_online": "CoTracker1 (online)",
    "cotracker1_offline": "CoTracker1 (offline)",
    "cotracker2_online": "CoTracker2 (online)",
    "cotracker2_offline": "CoTracker2 (offline)",
    "cotracker3_online": "CoTracker3 (online)",
    "cotracker3_offline": "CoTracker3 (offline)",
    "locotrack": "LocoTrack",
    "scenetracker": "SceneTracker",
    "delta": "DELTA",
    "spatracker_monocular_pretrained": "SpatialTracker (monocular pretrained)",
    "spatialtrackerv2": "SpatialTrackerV2",
    "tapip3d": "TAPIP3D",
    "lapa": "LAPA",
    "mvtracker": "MVTracker",
    "mvtracker_cleandepth": "MVTracker (clean depth)",
    "mvtap_oracle_multitimestep_query": "MV-TAP (oracle multi-timestep query)",
    "mvtap_oracle_multiview_query": "MV-TAP (oracle multi-view query)",
    "mvtap_oracle_multitimestep_query_no_depth": "MV-TAP (oracle multi-timestep query, w/o depth)",
    "mvtap_oracle_multiview_query_no_depth": "MV-TAP (oracle multi-view query, w/o depth)",
    "st4rtrack": "St4RTrack",
    "vdpm": "V-DPM",
}


def is_reportable_method_name(method: str) -> bool:
    """Decide whether a predictions directory name belongs in the report."""
    if (
            method in IGNORED_METHOD_DIRS
            or method.startswith("_")
            or method.startswith("debug_")
            or method.startswith("refactor_")
            or method.startswith("report")
            or method.startswith("smoke_")
            or method.endswith("_smoke")
            or "framewise" in method
    ):
        return False
    parts = method.split("__")
    if parts[0] == "reconstruction" and len(parts) >= 2:
        source = "__".join(parts[2:]) if len(parts) >= 3 else "gt"
        return parts[1] in METHOD_DISPLAY_NAMES and source in ALLOWED_RECONSTRUCTION_SOURCES
    return method in STANDALONE_METHODS


def cached_sequence_names(preview_root: Path, method: str, data_source: str) -> list[str]:
    """List sequences with saved metrics for one method and data source."""
    source_dir = preview_root / method / data_source
    if not source_dir.exists():
        return []
    return sorted(
        path.name
        for path in source_dir.iterdir()
        if path.is_dir() and (path / METRICS_SENTINEL).exists()
    )


def has_cached_metrics(preview_root: Path, method: str, data_sources: list[str]) -> bool:
    """Return whether any requested data source has saved metrics."""
    return any(cached_sequence_names(preview_root, method, data_source) for data_source in data_sources)


def discover_data_sources(preview_root: Path) -> list[str]:
    """Collect and order every data source with saved metrics."""
    method_names = [
        path.name
        for path in preview_root.iterdir()
        if path.is_dir() and is_reportable_method_name(path.name)
    ]
    data_sources = set()
    for method in method_names:
        method_dir = preview_root / method
        if not method_dir.exists():
            continue
        for source_dir in method_dir.iterdir():
            if not source_dir.is_dir():
                continue
            if cached_sequence_names(preview_root, method, source_dir.name):
                data_sources.add(source_dir.name)
    assert data_sources
    order = {name: idx for idx, name in enumerate(DATA_SOURCE_ORDER)}
    return sorted(data_sources, key=lambda name: (order.get(name, len(order)), name))


def discover_methods(preview_root: Path, data_sources: list[str]) -> list[str]:
    """Collect reportable method directories, deduplicating __gt variants."""
    methods = []
    for path in sorted(preview_root.iterdir()):
        if not path.is_dir() or not is_reportable_method_name(path.name):
            continue
        if has_cached_metrics(preview_root, path.name, data_sources):
            methods.append(path.name)
    assert methods
    explicit_gt_bases = {method[:-len("__gt")] for method in methods if method.endswith("__gt")}
    methods = [method for method in methods if method not in explicit_gt_bases]
    return methods


def sort_methods(methods: list[str]) -> list[str]:
    """Order methods by depth source, registry order, and display name."""
    order = {method: idx for idx, method in enumerate(METHOD_ORDER)}
    depth_order = DEPTH_SOURCE_ORDER

    def sort_key(method: str) -> tuple:
        """Build the (depth source, registry order, name) key for one method."""
        parts = method.split("__")
        base_method = "__".join(parts[:2]) if len(parts) >= 2 and parts[0] == "reconstruction" else method
        if parts[0] == "reconstruction":
            source = "__".join(parts[2:]) if len(parts) >= 3 else "gt"
        else:
            source = "standalone"
        return (
            depth_order.get(source, 3),
            display_depth_source(method),
            0 if base_method in order else 1 if not method.startswith("reconstruction__") else 2,
            order.get(base_method, display_method_name(method)),
            display_method_name(method),
        )

    return sorted(
        methods,
        key=sort_key,
    )


def metric_value(metrics: dict, scaling: str, bucket: str, key: str) -> float:
    """Read one camera-space metric, returning NaN when absent."""
    try:
        value = metrics[bucket][scaling][key]
    except KeyError:
        return float("nan")
    return float(np.asarray(value).reshape(-1)[0])


def world_metric_value(metrics: dict, scaling: str, key: str) -> float:
    """Read one world-space metric, returning NaN when absent."""
    try:
        value = metrics["world"][scaling][key]
    except KeyError:
        return float("nan")
    return float(np.asarray(value).reshape(-1)[0])


def reconstruction_metric_value(metrics: dict, path: tuple[str, str]) -> float:
    """Read one nested reconstruction diagnostic, returning NaN when absent."""
    try:
        value = metrics["reconstruction"][path[0]][path[1]]
    except KeyError:
        return float("nan")
    return float(np.asarray(value).reshape(-1)[0])


def format_metric(value: float) -> str:
    """Format a unit-interval metric as a percentage-like table value."""
    return "NA" if np.isnan(value) else f"{value * 100.0:.1f}"


def format_epe(value: float) -> str:
    """Format a scalar error while preserving missing and infinite states."""
    if np.isnan(value):
        return "NA"
    if np.isinf(value):
        return "inf"
    return f"{value:.3f}"


def metric_cell(value: float, rank_class: str = "") -> str:
    """Render one 0-1 metric as a color-graded table cell."""
    classes = "metric"
    if rank_class:
        classes += f" {rank_class}"
    if np.isnan(value):
        return f'<td class="{classes} metric-missing">NA</td>'
    t = max(0.0, min(1.0, float(value)))
    if t <= 0.5:
        a = t / 0.5
        rgb = (
            round(239 + (246 - 239) * a),
            round(138 + (213 - 138) * a),
            round(116 + (128 - 116) * a),
        )
    else:
        a = (t - 0.5) / 0.5
        rgb = (
            round(246 + (112 - 246) * a),
            round(213 + (186 - 213) * a),
            round(128 + (139 - 128) * a),
        )
    return (
        f'<td class="{classes}" style="background:rgb({rgb[0]},{rgb[1]},{rgb[2]})">'
        f"{format_metric(value)}</td>"
    )


def scalar_cell(value: float, rank_class: str = "") -> str:
    """Render one unbounded scalar metric as a table cell."""
    classes = "metric"
    if rank_class:
        classes += f" {rank_class}"
    if np.isnan(value):
        return f'<td class="{classes} metric-missing">NA</td>'
    return f'<td class="{classes}">{format_epe(value)}</td>'


def hash_badge_style(palette_idx: int) -> str:
    """Build the inline CSS for one label-hash badge palette."""
    bg_start, bg_end, border, text = HASH_BADGE_PALETTE[palette_idx]
    return (
        f"--hash-bg:linear-gradient(135deg,{bg_start},{bg_end});"
        f"--hash-border:{border};"
        f"--hash-text:{text}"
    )


def metadata_cells(metadata: dict, hash_styles: dict[str, str]) -> str:
    """Render the sequence-count, view-count, and label-hash cells."""
    if not metadata:
        return (
            '<td class="meta-cell metric-missing">NA</td>'
            '<td class="meta-cell metric-missing">NA</td>'
            '<td class="meta-cell hash-cell metric-missing">NA</td>'
        )
    num_sequences = metadata.get("num_sequences")
    avg_views = float(metadata.get("avg_num_views", float("nan")))
    label_hash = metadata.get("label_hash")
    label_text = metadata.get("label_text", "")
    num_sequences_text = "NA" if num_sequences is None else str(int(num_sequences))
    avg_views_text = "NA" if np.isnan(avg_views) else f"{avg_views:.1f}"
    hash_content = "NA"
    if label_hash:
        copy_text = f"aggregate_label_hash: {label_hash}\n{label_text}"
        hash_content = (
            f'<code style="{hash_styles[label_hash]}" data-copy-text="{html.escape(copy_text, quote=True)}">'
            f'{html.escape(label_hash[:6])}</code>'
        )
    return (
        f'<td class="meta-cell">{num_sequences_text}</td>'
        f'<td class="meta-cell{" metric-missing" if np.isnan(avg_views) else ""}">{avg_views_text}</td>'
        f'<td class="meta-cell hash-cell{" metric-missing" if not label_hash else ""}">{hash_content}</td>'
    )


def display_method_name(method: str) -> str:
    """Return the human-readable name for one method id."""
    parts = method.split("__")
    name = parts[1] if len(parts) >= 2 and parts[0] == "reconstruction" else method
    if name in METHOD_DISPLAY_NAMES:
        return METHOD_DISPLAY_NAMES[name]
    return name.replace("_", " ")


def display_depth_source(method: str) -> str:
    """Return the human-readable depth/reconstruction source label."""
    parts = method.split("__")
    if parts[0] != "reconstruction":
        return STANDALONE_DEPTH_SOURCE_NAMES.get(method, STANDALONE_DEFAULT_DEPTH_SOURCE)
    source = "__".join(parts[2:]) if len(parts) >= 3 else "gt"
    if source == "gt":
        return DEFAULT_DEPTH_SOURCE
    return DEPTH_SOURCE_NAMES.get(source, source.replace("__", " / ").replace("_", " "))


def default_checkbox_attr(method: str) -> str:
    """Return the initial HTML checkbox state for one method row."""
    return "" if method in DEFAULT_HIDDEN_METHODS else " checked"


def read_metrics_payload(path: Path) -> tuple[dict | list, dict | None]:
    """Read one metrics payload; a per-view list averages into one dict."""
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and "metrics" in payload:
        metrics_payload = payload["metrics"]
        if isinstance(metrics_payload, list):
            camera_views = [view_metrics for view_metrics in metrics_payload if view_metrics]
            metrics_out = (get_average_over_metrics(camera_views, allow_partial_keys=STRUCTURAL_VIEW_KEYS)
                           if camera_views else {})
        else:
            metrics_out = dict(metrics_payload)
        if payload.get("world"):
            metrics_out["world"] = payload["world"]
        if payload.get("reconstruction"):
            metrics_out["reconstruction"] = payload["reconstruction"]
        return metrics_out, payload.get("metadata")
    return payload, None


def read_cached_metrics(preview_root: Path, method: str, data_source: str, sequence_names: list[str]) -> dict:
    """Average saved sequence metrics for one method/dataset pair."""
    if not sequence_names:
        return {}
    per_sequence = []
    for sequence_name in sequence_names:
        metrics_path = preview_root / method / data_source / sequence_name / METRICS_SENTINEL
        metrics, _metadata = read_metrics_payload(metrics_path)
        if isinstance(metrics, list):
            per_sequence.append(get_average_over_metrics(metrics, allow_partial_keys=STRUCTURAL_VIEW_KEYS))
        else:
            per_sequence.append(metrics)
    return get_average_over_metrics(per_sequence)


def aggregate_metadata(
        preview_root: Path,
        method: str,
        data_source: str,
        sequence_names: list[str],
) -> dict:
    """Combine per-sequence label metadata into one method/dataset hash."""
    if not sequence_names:
        return {
            "num_sequences": 0,
            "avg_num_views": float("nan"),
            "label_hash": None,
            "label_text": "no cached metrics",
        }
    sequence_metadata = []
    missing_metadata = []
    for sequence_name in sequence_names:
        metrics_path = preview_root / method / data_source / sequence_name / METRICS_SENTINEL
        _metrics, metadata = read_metrics_payload(metrics_path)
        if metadata is None:
            missing_metadata.append(sequence_name)
            continue
        sequence_metadata.append(metadata)
    if missing_metadata:
        return {
            "num_sequences": len(sequence_names),
            "avg_num_views": float("nan"),
            "label_hash": None,
            "label_text": "missing embedded metadata in metrics.json for: " + ", ".join(missing_metadata),
        }

    digest = json.dumps(
        [
            {
                "sequence_name": item["sequence_name"],
                "label_hash": item["label_hash"],
                "num_frames": item["num_frames"],
                "num_tracks": item["num_tracks"],
                "num_views": item["num_views"],
            }
            for item in sequence_metadata
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    label_hash = hashlib.sha1(digest).hexdigest()[:12]
    label_text = "embedded in metrics.json\n" + "\n".join(
        f'{item["sequence_name"]}: {item["label_hash"]} | {item["label_text"]}'
        for item in sequence_metadata
    )
    return {
        "num_sequences": len(sequence_metadata),
        "avg_num_views": float(np.mean([item["num_views"] for item in sequence_metadata])),
        "label_hash": label_hash,
        "label_text": label_text,
    }


def ranking_classes(rows: list[dict], scaling: str, columns: list[tuple[str, str, str]]) -> dict[
    tuple[str, str, str, str], str]:
    """Mark the best and second-best method of every metric column."""
    classes = {}
    for data_source in rows[0]["metrics"]:
        for _, bucket, key in columns:
            values = []
            for row in rows:
                value = metric_value(row["metrics"][data_source], scaling, bucket, key)
                if not np.isnan(value):
                    values.append((value, row["method"]))
            values = sorted(values, reverse=True)
            if values:
                classes[(values[0][1], data_source, bucket, key)] = "best"
            if len(values) > 1:
                classes[(values[1][1], data_source, bucket, key)] = "second"
    return classes


def detail_page_path(out_dir: Path, method: str, data_source: str) -> Path:
    """Return the detail-page path for one method and data source."""
    return out_dir / "details" / method / data_source / "index.html"


def report_dataset_cells(row: dict, data_source: str, *, dataset_start: bool = False) -> str:
    """Render the details/MP4/RRD link cells of one dataset column."""
    start_class = " dataset-start" if dataset_start else ""
    if not row["metadata"][data_source].get("num_sequences"):
        return (
            f'<td class="details-cell report-col link-col{start_class}"></td>'
            '<td class="details-cell report-col link-col"></td>'
            '<td class="details-cell report-col link-col"></td>'
        )
    report_dir = row["report_dir"]
    artifacts = row["artifacts"][data_source]
    details_href = html.escape(row["detail_hrefs"][data_source])
    first_preview = next(
        (sequence["visual_index"] for sequence in artifacts["sequences"] if sequence["visual_index"].exists()),
        None,
    )
    first_rrd = next((path for sequence in artifacts["sequences"] for path in sequence["rrds"]), None)
    details_link = (
        f'<a class="icon-link icon-details" href="{details_href}" title="Open detailed metrics" '
        f'aria-label="Open detailed metrics">'
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 6.5h14M5 12h14M5 17.5h14"/></svg></a>'
    )
    mp4_link = ""
    if artifacts["mp4"] and first_preview is not None:
        href = html.escape(os.path.relpath(first_preview, report_dir))
        mp4_link = (
            f'<a class="icon-link icon-mp4" href="{href}" title="Open first visual preview with MP4 artifacts" '
            f'aria-label="Open first visual preview with MP4 artifacts">'
            '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16v12H4zM8 6v12M16 6v12M4 10h4M4 14h4M16 10h4M16 14h4"/></svg></a>'
        )
    rrd_link = ""
    if first_rrd is not None:
        href = html.escape(os.path.relpath(first_rrd, report_dir))
        rrd_link = (
            f'<a class="icon-link icon-rrd" href="{href}" title="Download Rerun recording" '
            f'aria-label="Download Rerun recording">'
            '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 4.5 7.25v9.5L12 21l7.5-4.25v-9.5zM12 3v18M4.5 7.25 12 11.5l7.5-4.25"/></svg></a>'
        )
    return (
        f'<td class="details-cell report-col link-col{start_class}">{details_link}</td>'
        f'<td class="details-cell report-col link-col">{mp4_link}</td>'
        f'<td class="details-cell report-col link-col">{rrd_link}</td>'
    )


def mp4_label(path: Path) -> str:
    """Derive a human-readable label from an overlay MP4 filename."""
    parts = path.stem.split("_")
    view = parts[0].replace("view", "View ")
    direction = "Forward" if "forward" in parts else "Backward"
    if "queried" in parts:
        subset = "Query-view tracks"
    elif "non" in parts and "query" in parts:
        subset = "Non-query-view tracks"
    elif "all" in parts:
        subset = "All selected tracks"
    else:
        subset = "Track overlay"
    return f"{view} · {subset} · {direction}"


def cached_artifacts(preview_root: Path, method: str, data_source: str, sequence_names: list[str]) -> dict:
    """Index saved preview artifacts (MP4s, RRDs, metrics) per sequence."""
    sequence_infos = []
    has_mp4 = False
    has_rrd = False
    for sequence_name in sequence_names:
        sequence_dir = preview_root / method / data_source / sequence_name
        mp4s = sorted(sequence_dir.glob("*.mp4"))
        rrds = sorted(sequence_dir.glob("*.rrd"))
        has_mp4 |= bool(mp4s)
        has_rrd |= bool(rrds)
        sequence_infos.append({
            "name": sequence_name,
            "dir": sequence_dir,
            "visual_index": sequence_dir / "index.html",
            "mp4s": mp4s,
            "rrds": rrds,
            "metrics_path": sequence_dir / METRICS_SENTINEL,
        })
    return {"mp4": has_mp4, "rrd": has_rrd, "sequences": sequence_infos}


def build_summary_table(
        rows: list[dict],
        data_sources: list[str],
        scaling: str,
        hash_styles: dict[str, str],
        *,
        include_visual_links: bool = True,
) -> str:
    """Build the compact camera-space headline table."""
    classes = ranking_classes(rows, scaling, SUMMARY_COLUMNS)
    visual_columns = VIZ_COLUMNS if include_visual_links else []
    colgroup = (
            '<col style="width:var(--method-col-width)"><col style="width:139px">'
            + (
                '<col style="width:27px">' * len(visual_columns)
                + '<col style="width:44px">' * len(SUMMARY_COLUMNS)
                + '<col style="width:44px"><col style="width:44px"><col style="width:68px">'
            ) * len(data_sources)
    )
    group_header = "".join(
        f'<th class="dataset-{idx}" colspan="{len(visual_columns) + len(META_COLUMNS) + len(SUMMARY_COLUMNS)}">'
        f'{html.escape(data_source)}</th>'
        for idx, data_source in enumerate(data_sources)
    )
    metric_header = ""
    sort_col = 2
    for idx, _ in enumerate(data_sources):
        for label in visual_columns:
            metric_header += f'<th class="dataset-{idx} utility-head">{html.escape(label)}</th>'
            sort_col += 1
        for column_idx, (label, _, _) in enumerate(SUMMARY_COLUMNS):
            metric_header += (
                f'<th class="dataset-{idx}" '
                f'data-sort-col="{sort_col}">{html.escape(label)}</th>'
            )
            sort_col += 1
        for label in META_COLUMNS:
            metric_header += f'<th class="dataset-{idx} meta-head">{html.escape(label)}</th>'
            sort_col += 1
    body = []
    for row in rows:
        cells = [
            f'<td class="method-name row-label" title="{html.escape(row["method"])}">{html.escape(display_method_name(row["method"]))}</td>',
            f'<td class="details-cell report-col depth-col">{html.escape(display_depth_source(row["method"]))}</td>',
        ]
        for data_source_idx, data_source in enumerate(data_sources):
            if include_visual_links:
                cells.append(report_dataset_cells(row, data_source, dataset_start=data_source_idx > 0))
            for column_idx, (_, bucket, key) in enumerate(SUMMARY_COLUMNS):
                value = metric_value(row["metrics"][data_source], scaling, bucket, key)
                rank_class = classes.get((row["method"], data_source, bucket, key), "")
                if not include_visual_links and data_source_idx > 0 and column_idx == 0:
                    rank_class = f"{rank_class} dataset-start".strip()
                cells.append(metric_cell(value, rank_class))
            cells.append(metadata_cells(row["metadata"][data_source], hash_styles))
        body.append(f'<tr data-method="{html.escape(row["method"])}">{"".join(cells)}</tr>')
    return f"""
<div class="table-wrap summary">
  <table class="tbl">
    <colgroup>{colgroup}</colgroup>
    <thead>
      <tr><th class="row-label" rowspan="2">Baseline</th><th class="report-col depth-col" rowspan="2">Depth</th>{group_header}</tr>
      <tr>{metric_header}</tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</div>
"""


def build_world_table(rows: list[dict], data_sources: list[str], scaling: str, hash_styles: dict[str, str]) -> str:
    """Render the world-space metric table for one scaling."""
    colgroup = (
            '<col style="width:var(--method-col-width)"><col style="width:139px">'
            + (
                '<col style="width:54px">' * len(WORLD_COLUMNS)
                + '<col style="width:44px"><col style="width:44px"><col style="width:68px">'
            ) * len(data_sources)
    )
    group_header = "".join(
        f'<th class="dataset-{idx}" colspan="{len(WORLD_COLUMNS) + len(META_COLUMNS)}">'
        f'{html.escape(data_source)}</th>'
        for idx, data_source in enumerate(data_sources)
    )
    metric_header = ""
    sort_col = 2
    for idx, _ in enumerate(data_sources):
        for label, key in WORLD_COLUMNS:
            direction = "lower" if key == "epe" else "higher"
            metric_header += (
                f'<th class="dataset-{idx}" '
                f'data-sort-col="{sort_col}" data-rank-direction="{direction}">'
                f'{html.escape(label)}</th>'
            )
            sort_col += 1
        for label in META_COLUMNS:
            metric_header += f'<th class="dataset-{idx} meta-head">{html.escape(label)}</th>'
            sort_col += 1
    body = []
    for row in rows:
        cells = [
            f'<td class="method-name row-label" title="{html.escape(row["method"])}">{html.escape(display_method_name(row["method"]))}</td>',
            f'<td class="details-cell report-col depth-col">{html.escape(display_depth_source(row["method"]))}</td>',
        ]
        for data_source_idx, data_source in enumerate(data_sources):
            for column_idx, (label, key) in enumerate(WORLD_COLUMNS):
                value = world_metric_value(row["metrics"][data_source], scaling, key)
                rank_class = "dataset-start" if data_source_idx > 0 and column_idx == 0 else ""
                if key == "epe":
                    cells.append(scalar_cell(value, rank_class))
                else:
                    cells.append(metric_cell(value, rank_class))
            cells.append(metadata_cells(row["metadata"][data_source], hash_styles))
        body.append(f'<tr data-method="{html.escape(row["method"])}">{"".join(cells)}</tr>')
    return f"""
<div class="table-wrap wide world">
  <table class="tbl">
    <colgroup>{colgroup}</colgroup>
    <thead>
      <tr><th class="row-label" rowspan="2">Baseline</th><th class="report-col depth-col" rowspan="2">Depth</th>{group_header}</tr>
      <tr>{metric_header}</tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</div>
"""


def build_reconstruction_table(
        rows: list[dict],
        data_sources: list[str],
        hash_styles: dict[str, str],
) -> str:
    """Build the depth, calibration, pose, and point-map diagnostics table."""
    rank_classes = {}
    for data_source in data_sources:
        for _label, path, direction, _cell_type in RECONSTRUCTION_COLUMNS:
            values = [
                (reconstruction_metric_value(row["metrics"][data_source], path), row["method"])
                for row in rows
            ]
            values = [(value, method) for value, method in values if np.isfinite(value)]
            values.sort(reverse=direction == "higher")
            if values:
                rank_classes[(values[0][1], data_source, path)] = "best"
            if len(values) > 1:
                rank_classes[(values[1][1], data_source, path)] = "second"

    colgroup = (
        '<col style="width:var(--method-col-width)"><col style="width:139px">'
        + (
            '<col style="width:60px">' * len(RECONSTRUCTION_COLUMNS)
            + '<col style="width:44px"><col style="width:44px"><col style="width:68px">'
        ) * len(data_sources)
    )
    group_header = "".join(
        f'<th class="dataset-{idx}" colspan="{len(RECONSTRUCTION_COLUMNS) + len(META_COLUMNS)}">'
        f'{html.escape(data_source)}</th>'
        for idx, data_source in enumerate(data_sources)
    )
    metric_header = ""
    sort_col = 2
    for idx, _data_source in enumerate(data_sources):
        for label, _path, direction, _cell_type in RECONSTRUCTION_COLUMNS:
            metric_header += (
                f'<th class="dataset-{idx}" data-sort-col="{sort_col}" '
                f'data-rank-direction="{direction}">'
                f'{html.escape(label)}</th>'
            )
            sort_col += 1
        for label in META_COLUMNS:
            metric_header += f'<th class="dataset-{idx} meta-head">{html.escape(label)}</th>'
            sort_col += 1

    body = []
    for row in rows:
        cells = [
            f'<td class="method-name row-label" title="{html.escape(row["method"])}">'
            f'{html.escape(display_method_name(row["method"]))}</td>',
            f'<td class="details-cell report-col depth-col">'
            f'{html.escape(display_depth_source(row["method"]))}</td>',
        ]
        for data_source_idx, data_source in enumerate(data_sources):
            for column_idx, (_label, path, _direction, cell_type) in enumerate(
                    RECONSTRUCTION_COLUMNS
            ):
                value = reconstruction_metric_value(row["metrics"][data_source], path)
                rank_class = rank_classes.get((row["method"], data_source, path), "")
                if data_source_idx > 0 and column_idx == 0:
                    rank_class = f"{rank_class} dataset-start".strip()
                cells.append(
                    metric_cell(value, rank_class)
                    if cell_type == "metric"
                    else scalar_cell(value, rank_class)
                )
            cells.append(metadata_cells(row["metadata"][data_source], hash_styles))
        body.append(f'<tr data-method="{html.escape(row["method"])}">{"".join(cells)}</tr>')
    return f"""
<div class="table-wrap wide reconstruction">
  <table class="tbl">
    <colgroup>{colgroup}</colgroup>
    <thead>
      <tr><th class="row-label" rowspan="2">Baseline</th><th class="report-col depth-col" rowspan="2">Depth</th>{group_header}</tr>
      <tr>{metric_header}</tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</div>
"""


def threshold_columns(metric_prefix: str) -> list[tuple[str, str, str]]:
    """Expand one metric prefix across buckets and standard thresholds."""
    columns = []
    for label, bucket in [("PTS", "all"), ("Query view only", "query_view"), ("Non-query views", "non_query_view")]:
        for threshold in THRESHOLDS:
            columns.append((f"{label}@{threshold}", bucket, f"{metric_prefix}_{threshold}"))
    return columns


def build_threshold_table(rows: list[dict], data_sources: list[str], scaling: str, metric_prefix: str,
                          all_group_label: str, hash_styles: dict[str, str]) -> str:
    """Render the per-threshold metric table for one scaling."""
    columns = threshold_columns(metric_prefix)
    classes = ranking_classes(rows, scaling, columns)
    per_dataset_colspan = len(META_COLUMNS) + len(columns)
    colgroup = (
            '<col style="width:var(--method-col-width)"><col style="width:139px">'
            + (
                '<col style="width:44px">' * len(columns)
                + '<col style="width:44px"><col style="width:44px"><col style="width:68px">'
            ) * len(data_sources)
    )
    group_header = "".join(
        f'<th class="dataset-{idx}" colspan="{per_dataset_colspan}">{html.escape(data_source)}</th>'
        for idx, data_source in enumerate(data_sources)
    )
    metric_header = ""
    for idx, _ in enumerate(data_sources):
        for group_idx, group_label in enumerate((
                all_group_label,
                f"{all_group_label} (query view only)",
                f"{all_group_label} (non-query views)",
        )):
            metric_header += (
                f'<th class="dataset-{idx} metric-group" '
                f'colspan="{len(THRESHOLDS)}">{group_label}</th>'
            )
        metric_header += f'<th class="dataset-{idx} metric-group" colspan="{len(META_COLUMNS)}">Eval Set</th>'
    threshold_header = ""
    sort_col = 2
    for idx, _ in enumerate(data_sources):
        for group_idx, _group_label in enumerate(("PTS", "QV", "NQV")):
            for threshold_idx, threshold in enumerate(THRESHOLDS):
                threshold_header += (
                    f'<th class="dataset-{idx}" '
                    f'data-sort-col="{sort_col}">@{threshold}</th>'
                )
                sort_col += 1
        for label in META_COLUMNS:
            threshold_header += f'<th class="dataset-{idx} meta-head">{html.escape(label)}</th>'
            sort_col += 1
    body = []
    for row in rows:
        cells = [
            f'<td class="method-name row-label" title="{html.escape(row["method"])}">{html.escape(display_method_name(row["method"]))}</td>',
            f'<td class="details-cell report-col depth-col">{html.escape(display_depth_source(row["method"]))}</td>',
        ]
        for data_source_idx, data_source in enumerate(data_sources):
            for column_idx, (_, bucket, key) in enumerate(columns):
                value = metric_value(row["metrics"][data_source], scaling, bucket, key)
                rank_class = classes.get((row["method"], data_source, bucket, key), "")
                if data_source_idx > 0 and column_idx == 0:
                    rank_class = f"{rank_class} dataset-start".strip()
                cells.append(metric_cell(value, rank_class))
            cells.append(metadata_cells(row["metadata"][data_source], hash_styles))
        body.append(f'<tr data-method="{html.escape(row["method"])}">{"".join(cells)}</tr>')
    return f"""
<div class="table-wrap wide thresholds">
  <table class="tbl">
    <colgroup>{colgroup}</colgroup>
    <thead>
      <tr><th class="row-label" rowspan="3">Baseline</th><th class="report-col depth-col" rowspan="3">Depth</th>{group_header}</tr>
      <tr>{metric_header}</tr>
      <tr>{threshold_header}</tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</div>
"""


def write_detail_pages(rows: list[dict], out_dir: Path) -> None:
    """Write per-method/data-source detail pages with artifact links."""
    details_root = out_dir / "details"
    if details_root.exists():
        for old_index in details_root.glob("*/*/index.html"):
            old_index.unlink()
    for row in rows:
        method = row["method"]
        for data_source, artifacts in row["artifacts"].items():
            if not row["metadata"][data_source].get("num_sequences"):
                continue
            detail_path = detail_page_path(out_dir, method, data_source)
            sequence_cards = []
            sequence_metric_sections = []
            for sequence in artifacts["sequences"]:
                metrics_path = sequence["metrics_path"]
                metrics_text = metrics_path.read_text()
                visual_href = (
                    html.escape(os.path.relpath(sequence["visual_index"], detail_path.parent))
                    if sequence["visual_index"].exists()
                    else ""
                )
                card_class = "sequence-card" if visual_href else "sequence-card no-preview"
                preview_badge = (
                    f'<a class="badge preview" href="{visual_href}">Preview</a>'
                    if visual_href
                    else '<span class="badge muted">No preview</span>'
                )
                track_review_dir = sequence["visual_index"].parent / "track_previews"
                track_review_index = track_review_dir / "index.html"
                track_review_badge = ""
                if track_review_index.exists():
                    track_review_count = len(json.loads((track_review_dir / "manifest.json").read_text()))
                    track_review_href = html.escape(os.path.relpath(track_review_index, detail_path.parent))
                    track_review_badge = (
                        f'<a class="badge track-review" href="{track_review_href}">'
                        f"Tracks {track_review_count}</a>"
                    )
                rrd_badges = "".join(
                    f'<a class="badge rrd" href="{html.escape(os.path.relpath(path, detail_path.parent))}" '
                    f'title="{html.escape(path.name)}">{"RRD" if len(sequence["rrds"]) == 1 else f"RRD {idx + 1}"}</a>'
                    for idx, path in enumerate(sequence["rrds"])
                )
                if not rrd_badges:
                    rrd_badges = '<span class="badge muted">RRD x0</span>'
                mp4_badges = "".join(
                    f'<a class="badge mp4" href="{html.escape(os.path.relpath(path, detail_path.parent))}" '
                    f'title="{html.escape(path.name)}">{html.escape(mp4_label(path))}</a>'
                    for path in sequence["mp4s"]
                )
                if not mp4_badges:
                    mp4_badges = '<span class="badge muted">MP4 x0</span>'
                sequence_cards.append(f"""
      <article class="{card_class}">
        <strong>{html.escape(sequence["name"])}</strong>
        <span class="badge-row">{preview_badge}{track_review_badge}{rrd_badges}{mp4_badges}</span>
      </article>
""")
                sequence_metric_sections.append(f"""
      <details class="metric-details">
        <summary>{html.escape(sequence["name"])} metrics.json</summary>
        <pre class="code"><code>{html.escape(metrics_text)}</code></pre>
      </details>
""")
            detail_path.parent.mkdir(parents=True, exist_ok=True)
            detail_path.write_text(f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(display_method_name(method))} · {html.escape(data_source)} · TAPVid-MV Details</title>
<style>
body {{
  margin: 0;
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
  color: #18201c;
  background:
    radial-gradient(circle at 12% 8%, rgba(20, 184, 166, .22), transparent 25rem),
    linear-gradient(135deg, #fbfbf4 0%, #edf4f1 52%, #f8f3ed 100%);
}}
.page {{ width: min(1320px, calc(100vw - 48px)); margin: 0 auto; padding: 30px 0 48px; }}
h1 {{ margin: 0; font-size: clamp(28px, 4vw, 50px); letter-spacing: -0.045em; }}
h2 {{ margin: 0; font-size: 18px; letter-spacing: -0.02em; }}
.hero p {{ color: #66736d; }}
.panel {{
  margin-top: 16px;
  padding: 16px;
  border: 1px solid #d9e1dc;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.90);
  box-shadow: 0 18px 48px rgba(27, 45, 37, 0.10);
}}
.section-head {{ display: flex; gap: 12px; align-items: center; justify-content: space-between; flex-wrap: wrap; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.pill {{
  display: inline-flex;
  max-width: 360px;
  padding: 6px 9px;
  border-radius: 999px;
  color: #176c52;
  background: rgba(23, 108, 82, 0.10);
  text-decoration: none;
  font-size: 12px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
.missing-link {{ color: #94a3b8; font-size: 13px; }}
.sequence-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; margin-top: 14px; }}
.sequence-card {{
  display: grid;
  gap: 10px;
  padding: 14px;
  border: 2px solid #0f766e;
  border-radius: 16px;
  background: linear-gradient(135deg, #ecfeff, #f0fdf4);
  color: #0f172a;
  text-decoration: none;
  box-shadow: 0 12px 30px rgba(15, 118, 110, .14);
}}
.sequence-card.no-preview {{ border-color: #cbd5e1; background: #f8fafc; box-shadow: none; }}
.sequence-card strong {{ overflow-wrap: anywhere; }}
.badge-row {{ display: flex; flex-wrap: wrap; gap: 7px; }}
.badge {{
  display: inline-flex;
  align-items: center;
  padding: 6px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 900;
  letter-spacing: .035em;
  text-transform: uppercase;
  text-decoration: none;
}}
.badge.preview {{ color: #064e3b; background: #bbf7d0; }}
.badge.track-review {{ color: #831843; background: #fbcfe8; }}
.badge.rrd {{ color: #7c2d12; background: #fed7aa; }}
.badge.mp4 {{ color: #1e3a8a; background: #bfdbfe; }}
.badge.muted {{ color: #64748b; background: #e2e8f0; }}
.direct-links {{ color: #475569; font-size: 13px; }}
.direct-links a {{ color: #0f766e; font-weight: 800; text-decoration: none; }}
.muted-text {{ color: #94a3b8; }}
.metric-details {{
  margin-top: 10px;
  border: 1px solid #d9e1dc;
  border-radius: 14px;
  background: rgba(255, 255, 255, .82);
  overflow: hidden;
}}
.metric-details summary {{ cursor: pointer; padding: 11px 13px; font-weight: 800; }}
.metric-details .code {{ margin: 0; border-radius: 0; }}
.code {{
  max-height: 560px;
  margin: 12px 0 0;
  padding: 14px;
  overflow: auto;
  border-radius: 14px;
  background: #0f172a;
  color: #dbeafe;
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 13px;
  line-height: 1.45;
}}
code {{ font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace; }}
@media (max-width: 680px) {{
  .page {{ width: min(100vw - 24px, 1320px); padding-top: 20px; }}
  .panel {{ padding: 12px; border-radius: 16px; }}
}}
</style>
<main class="page">
  <header class="hero">
    <h1>{html.escape(display_method_name(method))}</h1>
    <p><code>{html.escape(method)}</code> on <code>{html.escape(data_source)}</code> with depth source <code>{html.escape(display_depth_source(method))}</code>.</p>
    <div class="pill-row"><a class="pill" href="{html.escape(os.path.relpath(out_dir / "index.html", detail_path.parent))}">aggregate report</a></div>
  </header>
  <section class="panel">
    <div class="section-head"><h2>Sequences</h2><p>Open a sequence preview or per-track review; badges show which visual artifacts are present.</p></div>
    <div class="sequence-grid">{''.join(sequence_cards)}</div>
  </section>
  <section class="panel">
    <div class="section-head"><h2>Aggregate Metrics</h2></div>
    <pre class="code"><code>{html.escape(json.dumps(row["metrics"][data_source], indent=2, sort_keys=True))}</code></pre>
  </section>
  <section class="panel">
    <div class="section-head"><h2>Per-Sequence Metrics</h2></div>
    {''.join(sequence_metric_sections)}
  </section>
</main>
""", encoding="utf-8")


def write_report(rows: list[dict], data_sources: list[str], sequence_names_by_source: dict[str, list[str]],
                 out_path: Path) -> None:
    """Write the aggregate report page and its detail pages."""
    write_detail_pages(rows, out_path.parent)
    label_hashes = []
    for row in rows:
        for data_source in data_sources:
            label_hash = row["metadata"][data_source].get("label_hash")
            if label_hash and label_hash not in label_hashes:
                label_hashes.append(label_hash)
    hash_styles = {
        label_hash: hash_badge_style(idx % len(HASH_BADGE_PALETTE))
        for idx, label_hash in enumerate(label_hashes)
    }
    source_items = "".join(
        f'<span class="source-pill"><strong>{html.escape(source)}</strong>'
        f'<em>{len(sequence_names_by_source[source])} seq</em></span>'
        for source in data_sources
    )
    method_controls = "".join(
        f'<div class="method-control" data-method-control="{html.escape(row["method"])}">'
        f'<label class="method-check"><input type="checkbox" data-method-toggle="{html.escape(row["method"])}"{default_checkbox_attr(row["method"])}> '
        f'<span title="{html.escape(row["method"])}">{html.escape(display_method_name(row["method"]))} · {html.escape(display_depth_source(row["method"]))}</span></label>'
        f'<button class="order-btn" type="button" data-move-method="{html.escape(row["method"])}" data-direction="up" title="Move up">↑</button>'
        f'<button class="order-btn" type="button" data-move-method="{html.escape(row["method"])}" data-direction="down" title="Move down">↓</button>'
        f"</div>"
        for row in rows
    )
    camera_scaling_options = "".join(
        f'<option value="{html.escape(scaling)}">{html.escape(title)}</option>'
        for scaling, title, _description in SCALING_SECTIONS
    )
    camera_scaling_views = "\n".join(
        f"""
    <div class="scaling-view" data-scaling-view="camera" data-scaling="{html.escape(scaling)}"{" hidden" if index else ""}>
    <p class="metric-note">{html.escape(description)} Scores are shown on a 0-100 scale. <code>AJ</code> is average Jaccard, <code>PTS</code> is average point accuracy over thresholds, <code>QV</code>/<code>NQV</code> are PTS restricted to target views that match or differ from the query view, and <code>OA</code> is occlusion accuracy. Metrics that require unavailable per-view visibility or predicted camera transforms for non-query views are shown as <code>NA</code>.</p>
    <h3>Summary</h3>
    <p class="metric-note"><code>D</code>, <code>M</code>, and <code>R</code> link to method/dataset details, MP4 previews, and Rerun previews when available. Summary columns report <code>AJ</code>, averaged <code>PTS</code>, query-view <code>PTS</code>, non-query-view <code>PTS</code>, and <code>OA</code>. <code>N</code>, <code>V</code>, and <code>Hash</code> show the number of evaluated sequences, average number of views, and six-character aggregate GT-label hash for that method/dataset pair.</p>
    {build_summary_table(rows, data_sources, scaling, hash_styles)}
    <h3>PTS Thresholds</h3>
    <p class="metric-note"><code>PTS@k</code> is point accuracy at threshold <code>k</code>. Query-view and non-query-view groups use the same thresholds on their respective subsets.</p>
    {build_threshold_table(rows, data_sources, scaling, "pts_within", "PTS", hash_styles)}
    <h3>AJ Thresholds</h3>
    <p class="metric-note"><code>AJ@k</code> is Jaccard at threshold <code>k</code>. Query-view and non-query-view groups use the same Jaccard thresholds on their respective subsets.</p>
    {build_threshold_table(rows, data_sources, scaling, "jaccard", "AJ", hash_styles)}
    </div>
"""
        for index, (scaling, _title, description) in enumerate(SCALING_SECTIONS)
    )
    camera_space_sections = f"""
  <section class="panel" data-scaling-panel="camera">
    <div class="section-toolbar">
      <h2>Multi-View 3DPT (Camera Space)</h2>
      <label class="scaling-control">Scaling
        <select data-scaling-select="camera">{camera_scaling_options}</select>
      </label>
    </div>
    {camera_scaling_views}
  </section>
"""
    tracking_2d_section = f"""
  <section class="panel">
    <h2>Multi-View 2DPT</h2>
    <p class="metric-note">Official TAP-Vid <code>strided</code> metrics evaluate every frame except the query frame after anisotropically scaling pixel coordinates to <code>256x256</code>. <code>QV</code>/<code>NQV</code> restrict PTS to matching/different query and target views. AJ and OA are <code>NA</code> when per-view visibility is unavailable.</p>
    <h3>Summary</h3>
    {build_summary_table(rows, data_sources, "tapvid2d", hash_styles, include_visual_links=False)}
    <h3>PTS Thresholds</h3>
    {build_threshold_table(rows, data_sources, "tapvid2d", "pts_within", "PTS", hash_styles)}
    <h3>AJ Thresholds</h3>
    {build_threshold_table(rows, data_sources, "tapvid2d", "jaccard", "AJ", hash_styles)}
  </section>
"""
    world_scaling_options = "".join(
        f'<option value="{html.escape(scaling)}">{html.escape(title)}</option>'
        for scaling, title, _description in WORLD_SCALING_SECTIONS
    )
    world_scaling_views = "\n".join(
        f"""
    <div class="scaling-view" data-scaling-view="world" data-scaling="{html.escape(scaling)}"{" hidden" if index else ""}>
    <p class="metric-note">{html.escape(description)} <code>W-PTS</code> is average world-space point accuracy over thresholds, <code>W-EPE</code> is Euclidean endpoint error in world units, and <code>W@k</code> is point accuracy at threshold <code>k</code>. Methods without a saved world-space prediction family are shown as <code>NA</code>.</p>
    {build_world_table(rows, data_sources, scaling, hash_styles)}
    </div>
"""
        for index, (scaling, _title, description) in enumerate(WORLD_SCALING_SECTIONS)
    )
    world_space_section = f"""
  <section class="panel" data-scaling-panel="world">
    <div class="section-toolbar">
      <h2>Multi-View 3DPT (World Space)</h2>
      <label class="scaling-control">Scaling
        <select data-scaling-select="world">{world_scaling_options}</select>
      </label>
    </div>
    {world_scaling_views}
  </section>
"""
    reconstruction_section = f"""
  <section class="panel">
    <h2>Reconstruction Quality</h2>
    <p class="metric-note"><code>D-AbsRel</code>/<code>D-δ1</code> are per-frame median-scaled depth metrics, and <code>D-Cov</code> is valid predicted-depth coverage over valid GT depth. <code>K-Ray°</code> is mean camera-ray angular error. <code>Pose-AUC</code> is VGGT relative-pose AUC@30. <code>PM-AUC</code>/<code>PM-EPE</code> evaluate point maps after one shared Sim(3) alignment for multi-view reconstructions or one alignment per independently reconstructed view. Missing geometry or GT depth is shown as <code>NA</code>.</p>
    {build_reconstruction_table(rows, data_sources, hash_styles)}
  </section>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TAPVid-MV Results</title>
<style>
:root {{
  color-scheme: light;
  --method-col-width: clamp(280px, 24vw, 420px);
  --bg: #f2f6f3;
  --card: #ffffff;
  --text: #0f172a;
  --muted: #64748b;
  --line: #d8e1ec;
  --head: #eef4fb;
  --accent: #0f766e;
  --accent-soft: #dff5ef;
  --best: #052e16;
  --second: #713f12;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
  font-size: 16px;
  color: var(--text);
  background:
    radial-gradient(circle at 12% 8%, rgba(20, 184, 166, .28), transparent 25rem),
    radial-gradient(circle at 85% 4%, rgba(251, 191, 36, .28), transparent 24rem),
    radial-gradient(circle at 74% 92%, rgba(59, 130, 246, .20), transparent 28rem),
    linear-gradient(rgba(15, 23, 42, .045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(15, 23, 42, .045) 1px, transparent 1px),
    linear-gradient(135deg, #fffaf0 0%, #eef7f6 42%, #edf3ff 100%);
  background-size: auto, auto, auto, 34px 34px, 34px 34px, auto;
}}
.page {{ width: min(1760px, calc(100vw - 28px)); margin: 0 auto; padding: 18px 0 42px; }}
.hero {{
  padding: 18px 20px 19px;
  border: 1px solid var(--line);
  border-radius: 14px;
  background:
    linear-gradient(135deg, rgba(255,255,255,.94), rgba(240,250,246,.88)),
    radial-gradient(circle at 96% 14%, rgba(251, 191, 36, .22), transparent 18rem);
  box-shadow: 0 12px 36px rgba(15, 23, 42, .08);
}}
h1 {{ margin: 0; font-size: clamp(30px, 3.2vw, 46px); letter-spacing: -0.045em; line-height: 0.95; }}
h2 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
h3 {{ margin: 16px 0 7px; font-size: 14px; color: #334155; letter-spacing: .035em; text-transform: uppercase; }}
p {{ color: var(--muted); }}
.hero p {{ margin: 8px 0 0; font-size: 15px; }}
.section-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}}
.scaling-control {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: #334155;
  font-size: 14px;
  font-weight: 800;
}}
.scaling-control select {{
  min-width: 190px;
  padding: 7px 10px;
  border: 1px solid #cbd8e4;
  border-radius: 999px;
  background: #fff;
  color: #0f172a;
  font: inherit;
  font-weight: 700;
}}
.scaling-view[hidden] {{ display: none !important; }}
.panel {{
  margin-top: 14px;
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: rgba(255, 255, 255, .88);
  backdrop-filter: blur(8px);
  box-shadow: 0 12px 34px rgba(15, 23, 42, .08);
}}
.controls {{
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
  align-items: start;
}}
.baseline-panel {{ width: 340px; max-width: 100%; }}
.source-list {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
.source-pill {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 10px;
  background: #f8fafc;
  border: 1px solid var(--line);
  font-size: 14px;
}}
.source-pill em {{ color: var(--muted); font-style: normal; }}
.checks {{ display: grid; grid-template-columns: minmax(0, 300px); gap: 6px; margin-top: 10px; }}
.baseline-actions {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
.baseline-action {{
  padding: 6px 10px;
  border: 1px solid #cbd8e4;
  border-radius: 999px;
  background: #fff;
  color: #334155;
  font-size: 14px;
  line-height: 1.15;
  cursor: pointer;
}}
.baseline-action:hover {{ background: #eef4fb; }}
.method-control {{
  display: inline-grid;
  grid-template-columns: minmax(0, 1fr) auto auto;
  align-items: center;
  gap: 3px;
}}
.method-check {{
  display: inline-grid;
  grid-template-columns: auto minmax(0, 1fr);
  align-items: start;
  column-gap: 6px;
  width: 100%;
  padding: 6px 10px;
  border: 1px solid #cbd8e4;
  border-radius: 999px;
  background: #f8fbff;
  color: #263548;
  font-size: 14px;
  line-height: 1.25;
}}
.method-check span {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.method-check input {{ margin: 1px 0 0; }}
.order-btn {{
  width: 27px;
  height: 27px;
  padding: 0;
  border: 1px solid #cbd8e4;
  border-radius: 999px;
  background: #fff;
  color: #334155;
  font-size: 14px;
  line-height: 1;
  cursor: pointer;
}}
.order-btn:hover {{ background: #eef4fb; }}
.table-wrap {{
  margin-top: 9px;
  width: fit-content;
  max-width: 100%;
  overflow-x: auto;
  overflow-y: hidden;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: white;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .9);
}}
.tbl {{
  width: max-content;
  border-collapse: separate;
  border-spacing: 0;
  table-layout: fixed;
}}
.tbl th, .tbl td {{
  border-right: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: 5px 5px;
  font-size: 15px;
  line-height: 1.2;
  text-align: right;
  white-space: nowrap;
}}
.tbl th {{
  position: sticky;
  top: 0;
  z-index: 4;
  color: #334155;
  background: var(--head);
  font-weight: 700;
  text-align: center;
}}
.tbl th[data-sort-col] {{
  cursor: pointer;
  user-select: none;
}}
.tbl th[data-sort-col]:hover {{
  background: #ddebf8 !important;
}}
.tbl th.sort-desc::after {{
  content: "";
  display: inline-block;
  margin-left: 4px;
  border-left: 4px solid transparent;
  border-right: 4px solid transparent;
  border-top: 5px solid #475569;
  vertical-align: middle;
}}
.tbl th.sort-asc::after {{
  content: "";
  display: inline-block;
  margin-left: 4px;
  border-left: 4px solid transparent;
  border-right: 4px solid transparent;
  border-bottom: 5px solid #475569;
  vertical-align: middle;
}}
.tbl thead tr:nth-child(2) th {{ top: 28px; z-index: 4; background: #f6f9fd; }}
.thresholds .tbl thead tr:nth-child(3) th {{ top: 56px; z-index: 4; background: #fbfdff; }}
.tbl .row-label {{
  position: sticky;
  left: 0;
  z-index: 30;
  min-width: var(--method-col-width);
  max-width: var(--method-col-width);
  text-align: left;
  white-space: normal;
  overflow-wrap: break-word;
  word-break: normal;
  background: #f8fbff;
  box-shadow: 1px 0 0 var(--line);
}}
.tbl thead .row-label {{ z-index: 40; }}
.report-col {{
  min-width: 58px;
  max-width: 58px;
  text-align: center;
  background: #fbfdff;
}}
.depth-col {{
  min-width: 139px;
  max-width: 139px;
}}
.tbl th.report-col, .tbl td.report-col {{ text-align: center; }}
.method-name {{ font-weight: 800; color: #172033; }}
.details-cell {{ text-align: center; }}
.link-col {{
  min-width: 27px;
  max-width: 27px;
  padding-left: 2px !important;
  padding-right: 1px !important;
  text-align: left !important;
}}
.link-icons {{
  display: inline-flex;
  align-items: center;
  justify-content: flex-start;
  gap: 3px;
}}
.icon-link {{
  display: inline-grid;
  place-items: center;
  width: 23px;
  height: 23px;
  border-radius: 6px;
  color: #075985;
  background: #e0f2fe;
  text-decoration: none;
}}
.icon-link svg {{
  width: 18px;
  height: 18px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2.1;
  stroke-linecap: round;
  stroke-linejoin: round;
}}
.icon-mp4 {{
  color: #14532d;
  background: #dcfce7;
}}
.icon-rrd {{
  color: #713f12;
  background: #fef3c7;
}}
.empty-link {{ color: #94a3b8; }}
.metric {{
  min-width: 44px;
  max-width: 44px;
  text-align: center;
  color: var(--text);
}}
.meta-cell {{
  min-width: 44px;
  max-width: 44px;
  text-align: center !important;
  color: var(--text);
  background: transparent;
  font-weight: 400;
}}
.hash-cell {{
  position: relative;
  min-width: 68px;
  max-width: 68px;
  cursor: default;
}}
.hash-cell code {{
  display: inline-block;
  padding: 2px 6px;
  border-radius: 6px;
  border: 1px solid var(--hash-border, #111827);
  background: var(--hash-bg, #111827);
  color: var(--hash-text, #e5e7eb);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: .02em;
}}
.hash-cell code[data-copy-text] {{
  cursor: copy;
}}
.hash-cell code[data-copy-text]:hover {{
  filter: saturate(1.25) brightness(.96);
}}
.hash-cell code.copied::after {{
  content: "copied";
  position: absolute;
  left: 50%;
  top: -22px;
  transform: translateX(-50%);
  padding: 2px 6px;
  border-radius: 999px;
  background: #000;
  color: white;
  font-size: 11px;
  font-weight: 800;
  pointer-events: none;
  z-index: 30;
}}
.metric.best {{
  font-weight: 800;
  box-shadow: inset 0 0 0 2px rgba(5, 46, 22, .34);
}}
.metric.second {{
  text-decoration: underline;
  text-underline-offset: 3px;
  text-decoration-thickness: 2px;
}}
.metric-missing {{
  color: #94a3b8;
  background: #f1f5f9 !important;
}}
.dataset-0 {{ background: #eaf3ff !important; }}
.dataset-1 {{ background: #eef9ef !important; }}
.dataset-2 {{ background: #fff5df !important; }}
.dataset-3 {{ background: #f4efff !important; }}
.dataset-4 {{ background: #ebfbfb !important; }}
.dataset-start {{
  position: relative;
  border-left-color: var(--line) !important;
  box-shadow: none !important;
}}
.dataset-start::before {{
  content: "";
  position: absolute;
  left: -1px;
  top: -1px;
  bottom: -1px;
  width: 2px;
  background: #000;
  pointer-events: none;
  z-index: 2;
}}
.metric-group {{
  border-left: 2px solid #b7c8d9;
  background: var(--head) !important;
}}
.metric-note {{
  max-width: 1120px;
  margin: 7px 0 10px;
  color: #475569;
  font-size: 14px;
  line-height: 1.45;
}}
.metric-note code {{
  padding: 1px 4px;
  border-radius: 4px;
  background: #eef4fb;
  color: #1e3a5f;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
}}
@media (max-width: 760px) {{
  .page {{ width: min(100vw - 18px, 1760px); padding-top: 14px; }}
  .panel {{ padding: 10px; }}
}}
</style>
<main class="page">
  <header class="hero">
    <h1>TAPVid-MV Results</h1>
    <p>Aggregate report over saved predictions. Accuracy-like metrics are shown on a 0-100 scale.</p>
    <div class="source-list">{source_items}</div>
  </header>
  <section class="panel controls">
    <div class="baseline-panel">
      <h2>Baselines</h2>
      <p class="metric-note">Checkboxes and row order persist locally. Use arrows to match the preferred table order.</p>
      <div class="baseline-actions">
        <button class="baseline-action" type="button" data-select-all>select all</button>
        <button class="baseline-action" type="button" data-deselect-all>deselect all</button>
        <button class="baseline-action" type="button" data-reset-order>reset order</button>
      </div>
      <div class="checks" id="method-controls">{method_controls}</div>
    </div>
  </section>
  {camera_space_sections}
  {tracking_2d_section}
  {world_space_section}
  {reconstruction_section}
</main>
<script>
const storagePrefix = "tapvidmv-report:";
const orderKey = storagePrefix + "method-order";
const visibilityKey = storagePrefix + "method-visibility";
if (new URLSearchParams(window.location.search).has("fresh")) {{
  localStorage.removeItem(orderKey);
  localStorage.removeItem(visibilityKey);
}}

function metricSortValue(cell) {{
  if (!cell) return Number.NEGATIVE_INFINITY;
  const text = (cell.textContent || "").trim();
  if (text === "NA" || text === "--" || text === "") return Number.NEGATIVE_INFINITY;
  const value = Number.parseFloat(text);
  return Number.isFinite(value) ? value : Number.NEGATIVE_INFINITY;
}}

function clearSortState() {{
  for (const header of document.querySelectorAll("th.sort-asc, th.sort-desc")) {{
    header.dataset.sortState = "";
    header.classList.remove("sort-asc", "sort-desc");
  }}
}}

function updateRankings() {{
  for (const table of document.querySelectorAll(".tbl")) {{
    const tbody = table.tBodies[0];
    if (!tbody) continue;
    const rows = Array.from(tbody.rows);
    const numColumns = Math.max(0, ...rows.map(row => row.cells.length));
    for (let col = 0; col < numColumns; col++) {{
      const rankDirection = table.querySelector(`th[data-sort-col="${{col}}"]`)?.dataset.rankDirection || "higher";
      const cells = rows.map(row => row.cells[col]).filter(cell => cell && cell.classList.contains("metric"));
      for (const cell of cells) {{
        cell.classList.remove("best", "second");
      }}
      const visibleCells = cells
        .filter(cell => cell.parentElement && cell.parentElement.style.display !== "none")
        .map(cell => [cell, metricSortValue(cell)])
        .filter(([_cell, value]) => Number.isFinite(value) && value > Number.NEGATIVE_INFINITY)
        .sort((a, b) => {{
          if (a[1] === b[1]) {{
            return (a[0].parentElement?.cells[0]?.textContent || "").localeCompare(
              b[0].parentElement?.cells[0]?.textContent || ""
            );
          }}
          return rankDirection === "lower" ? a[1] - b[1] : b[1] - a[1];
        }});
      if (visibleCells[0]) visibleCells[0][0].classList.add("best");
      if (visibleCells[1]) visibleCells[1][0].classList.add("second");
    }}
  }}
}}

for (const header of document.querySelectorAll("th[data-sort-col]")) {{
  header.addEventListener("click", () => {{
    const table = header.closest("table");
    const tbody = table && table.tBodies[0];
    if (!tbody) return;
    const col = Number.parseInt(header.dataset.sortCol, 10);
    for (const other of table.querySelectorAll("th.sort-asc, th.sort-desc")) {{
      if (other !== header) {{
        other.dataset.sortState = "";
      }}
      other.classList.remove("sort-asc", "sort-desc");
    }}
    const nextState = header.dataset.sortState === "desc" ? "asc" : header.dataset.sortState === "asc" ? "" : "desc";
    header.dataset.sortState = nextState;
    if (!nextState) {{
      applyMethodOrder(currentMethodOrder());
      return;
    }}
    header.classList.add(nextState === "asc" ? "sort-asc" : "sort-desc");
    const rows = Array.from(tbody.rows);
    rows.sort((a, b) => {{
      const av = metricSortValue(a.cells[col]);
      const bv = metricSortValue(b.cells[col]);
      if (av === bv) {{
        return (a.cells[0]?.textContent || "").localeCompare(b.cells[0]?.textContent || "");
      }}
      return nextState === "asc" ? av - bv : bv - av;
    }});
    for (const row of rows) tbody.appendChild(row);
  }});
}}

function currentMethodOrder() {{
  return Array.from(document.querySelectorAll("[data-method-control]")).map(control => control.dataset.methodControl);
}}

function applyMethodOrder(methods) {{
  const controls = document.getElementById("method-controls");
  for (const method of methods) {{
    const control = controls.querySelector(`[data-method-control="${{CSS.escape(method)}}"]`);
    if (control) controls.appendChild(control);
  }}
  for (const tbody of document.querySelectorAll("tbody")) {{
    for (const method of methods) {{
      const row = tbody.querySelector(`tr[data-method="${{CSS.escape(method)}}"]`);
      if (row) tbody.appendChild(row);
    }}
  }}
}}

function saveMethodOrder() {{
  localStorage.setItem(orderKey, JSON.stringify(currentMethodOrder()));
}}

function savedVisibility() {{
  try {{
    return JSON.parse(localStorage.getItem(visibilityKey) || "{{}}");
  }} catch (_err) {{
    return {{}};
  }}
}}

function saveVisibility() {{
  const visibility = {{}};
  for (const checkbox of document.querySelectorAll("[data-method-toggle]")) {{
    visibility[checkbox.dataset.methodToggle] = checkbox.checked;
  }}
  localStorage.setItem(visibilityKey, JSON.stringify(visibility));
}}

function applyVisibility() {{
  const visibility = savedVisibility();
  for (const checkbox of document.querySelectorAll("[data-method-toggle]")) {{
    if (Object.prototype.hasOwnProperty.call(visibility, checkbox.dataset.methodToggle)) {{
      checkbox.checked = Boolean(visibility[checkbox.dataset.methodToggle]);
    }}
    for (const row of document.querySelectorAll(`tr[data-method="${{CSS.escape(checkbox.dataset.methodToggle)}}"]`)) {{
      row.style.display = checkbox.checked ? "" : "none";
    }}
  }}
  updateRankings();
}}

function applyScalingSelection(group, scaling) {{
  for (const view of document.querySelectorAll(`[data-scaling-view="${{CSS.escape(group)}}"]`)) {{
    view.hidden = view.dataset.scaling !== scaling;
  }}
  updateRankings();
}}

for (const select of document.querySelectorAll("[data-scaling-select]")) {{
  select.addEventListener("change", () => {{
    applyScalingSelection(select.dataset.scalingSelect, select.value);
  }});
  applyScalingSelection(select.dataset.scalingSelect, select.value);
}}

async function copyText(text) {{
  if (navigator.clipboard && window.isSecureContext) {{
    await navigator.clipboard.writeText(text);
    return;
  }}
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.left = "-9999px";
  textarea.style.top = "0";
  document.body.appendChild(textarea);
  textarea.focus();
  textarea.select();
  document.execCommand("copy");
  textarea.remove();
}}

for (const cell of document.querySelectorAll(".hash-cell code[data-copy-text]")) {{
  cell.addEventListener("click", async event => {{
    event.stopPropagation();
    try {{
      await copyText(cell.dataset.copyText || "");
      cell.classList.add("copied");
      window.setTimeout(() => cell.classList.remove("copied"), 900);
    }} catch (_err) {{
      cell.classList.remove("copied");
    }}
  }});
}}

const defaultOrder = currentMethodOrder();
try {{
  const savedOrder = JSON.parse(localStorage.getItem(orderKey) || "[]");
  applyMethodOrder(savedOrder.concat(defaultOrder.filter(method => !savedOrder.includes(method))));
}} catch (_err) {{
  applyMethodOrder(defaultOrder);
}}
applyVisibility();

for (const checkbox of document.querySelectorAll("[data-method-toggle]")) {{
  checkbox.addEventListener("change", () => {{
    saveVisibility();
    applyVisibility();
  }});
}}

for (const button of document.querySelectorAll("[data-move-method]")) {{
  button.addEventListener("click", () => {{
    const order = currentMethodOrder();
    const idx = order.indexOf(button.dataset.moveMethod);
    const step = button.dataset.direction === "up" ? -1 : 1;
    const next = idx + step;
    if (idx < 0 || next < 0 || next >= order.length) return;
    [order[idx], order[next]] = [order[next], order[idx]];
    clearSortState();
    applyMethodOrder(order);
    saveMethodOrder();
  }});
}}

document.querySelector("[data-select-all]").addEventListener("click", () => {{
  for (const checkbox of document.querySelectorAll("[data-method-toggle]")) {{
    checkbox.checked = true;
  }}
  saveVisibility();
  applyVisibility();
}});

document.querySelector("[data-deselect-all]").addEventListener("click", () => {{
  for (const checkbox of document.querySelectorAll("[data-method-toggle]")) {{
    checkbox.checked = false;
  }}
  saveVisibility();
  applyVisibility();
}});

document.querySelector("[data-reset-order]").addEventListener("click", () => {{
  clearSortState();
  applyMethodOrder(defaultOrder);
  saveMethodOrder();
}});
</script>
""",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse report-builder command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview_root", type=Path, default=Path("tapvidmv_predictions/previews"))
    parser.add_argument("--out_path", type=Path, default=Path("tapvidmv_predictions/report/index.html"))
    return parser.parse_args()


def main() -> None:
    """Discover saved metrics and build the aggregate report."""
    args = parse_args()
    data_sources = discover_data_sources(args.preview_root)
    methods = discover_methods(args.preview_root, data_sources)
    methods = sort_methods(methods)
    sequence_names_by_method_source = {
        (method, data_source): cached_sequence_names(args.preview_root, method, data_source)
        for method in methods
        for data_source in data_sources
    }
    sequence_names_by_source = {
        data_source: sorted({
            sequence_name
            for method in methods
            for sequence_name in sequence_names_by_method_source[(method, data_source)]
        })
        for data_source in data_sources
    }
    assert all(sequence_names_by_source.values())
    metrics_by_method_source = {
        (method, data_source): read_cached_metrics(
            args.preview_root,
            method,
            data_source,
            sequence_names_by_method_source[(method, data_source)],
        )
        for method in methods
        for data_source in data_sources
    }
    metadata_by_method_source = {
        (method, data_source): aggregate_metadata(
            args.preview_root,
            method,
            data_source,
            sequence_names_by_method_source[(method, data_source)],
        )
        for method in methods
        for data_source in data_sources
    }
    artifacts_by_method_source = {
        (method, data_source): cached_artifacts(
            args.preview_root,
            method,
            data_source,
            sequence_names_by_method_source[(method, data_source)],
        )
        for method in methods
        for data_source in data_sources
    }
    rows = []
    for method in methods:
        rows.append(
            {
                "method": method,
                "report_dir": args.out_path.parent,
                "metrics": {
                    data_source: metrics_by_method_source[(method, data_source)]
                    for data_source in data_sources
                },
                "metadata": {
                    data_source: metadata_by_method_source[(method, data_source)]
                    for data_source in data_sources
                },
                "artifacts": {
                    data_source: artifacts_by_method_source[(method, data_source)]
                    for data_source in data_sources
                },
                "detail_hrefs": {
                    data_source: os.path.relpath(
                        detail_page_path(args.out_path.parent, method, data_source),
                        args.out_path.parent,
                    )
                    for data_source in data_sources
                },
            }
        )
    assert rows
    write_report(rows, data_sources, sequence_names_by_source, args.out_path)
    print(args.out_path)


if __name__ == "__main__":
    main()
