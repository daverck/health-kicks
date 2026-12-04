"""Sliding-window segmentation, dynamic peak alignment, and activity label helpers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from app.ml.features import compute_window_features

logger = logging.getLogger("train_detector")

DEFAULT_EXCLUDED_LABELS: set[str] = {"stairs"}
PUNCTUAL_EVENT_LABELS: set[str] = {"stumble_recover", "sit_down", "stand_up", "jump", "lie_down"}


def is_punctual_event(label: str) -> bool:
    """Returns True if the label represents a discrete, punctual transition event (falls, stumbles)."""
    return label.startswith("fall_") or label in ("fall", "stumble_recover") or label in PUNCTUAL_EVENT_LABELS


def is_fall_activity(label: str) -> bool:
    """Returns True if label corresponds to a critical fall (family 'fall_*')."""
    lbl = str(label).lower()
    return lbl.startswith("fall_") and lbl != "fall_recovery"


def is_benign_activity(label: str) -> bool:
    """Returns True if label corresponds to normal activity or resting."""
    return not is_fall_activity(label)


def locate_dynamic_event_peak(df: pd.DataFrame) -> int | None:
    """Locates the sample index of the dynamic impact/transition in a punctual event session.

    Uses combined acceleration deviation from gravity and angular velocity magnitude.
    Returns None if the signal is uniform/stationary without a distinct dynamic peak.
    """
    if len(df) < 5:
        return None
    ax = df["ax"].to_numpy(dtype=float)
    ay = df["ay"].to_numpy(dtype=float)
    az = df["az"].to_numpy(dtype=float)
    gx = df["gx"].to_numpy(dtype=float)
    gy = df["gy"].to_numpy(dtype=float)
    gz = df["gz"].to_numpy(dtype=float)

    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    g_ref = 9.81 if float(np.median(acc_mag)) > 5.0 else 1.0
    gyro_norm = 100.0 if float(np.median(gyro_mag)) > 10.0 else 2.0
    metric = np.abs(acc_mag - g_ref) + (gyro_mag / gyro_norm)

    if (np.max(metric) - np.min(metric)) < 0.15:
        return None

    return int(np.argmax(metric))


@overload
def build_dataset_from_sessions(
    sessions_data: list[dict[str, Any]],
    window_size_sec: float = ...,
    step_sec: float = ...,
    min_sessions_per_class: int = ...,
    max_sessions_per_class: int | None = ...,
    excluded_labels: set[str] | None = ...,
    min_date: str | None = ...,
    return_summary: Literal[False] = ...,
) -> tuple[pd.DataFrame, np.ndarray]: ...


@overload
def build_dataset_from_sessions(
    sessions_data: list[dict[str, Any]],
    window_size_sec: float = ...,
    step_sec: float = ...,
    min_sessions_per_class: int = ...,
    max_sessions_per_class: int | None = ...,
    excluded_labels: set[str] | None = ...,
    min_date: str | None = ...,
    *,
    return_summary: Literal[True],
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]: ...


def build_dataset_from_sessions(
    sessions_data: list[dict[str, Any]],
    window_size_sec: float = 2.0,
    step_sec: float = 0.5,
    min_sessions_per_class: int = 0,
    max_sessions_per_class: int | None = None,
    excluded_labels: set[str] | None = None,
    min_date: str | None = None,
    return_summary: bool = False,
) -> tuple[pd.DataFrame, np.ndarray] | tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Splits each session into sliding windows and extracts features.

    Filters out sessions with excluded labels (e.g. legacy 'stairs') and classes
    with fewer than min_sessions_per_class sessions. For punctual events (falls,
    stumble_recover), uses event-centric windowing to reject idle post-fall tails.
    Supports capping to the N most recent sessions per class via max_sessions_per_class.
    """
    if excluded_labels is None:
        excluded_labels = DEFAULT_EXCLUDED_LABELS

    X_rows: list[dict[str, float]] = []
    y_labels: list[str] = []

    # Pre-filter sessions by class count if required
    class_counts: dict[str, int] = {}
    for s in sessions_data:
        lbl = s.get("label")
        if lbl and lbl not in excluded_labels:
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

    candidate_sessions: list[dict[str, Any]] = []
    for session in sessions_data:
        label = session.get("label")
        if not label or label in excluded_labels:
            continue
        readings = session.get("readings", [])
        if len(readings) < 5:
            continue

        if min_date:
            first_ts = readings[0].get("timestamp") or readings[0].get("timestamp_epoch_us")
            if first_ts:
                try:
                    sess_date = datetime.fromtimestamp(float(first_ts) / 1e6, UTC).strftime("%Y-%m-%d")
                    if sess_date < min_date:
                        continue
                except Exception:
                    pass

        if min_sessions_per_class > 0 and class_counts.get(label, 0) < min_sessions_per_class:
            continue
        candidate_sessions.append(session)

    # Optional recency filtering: limit to N most recent sessions per class
    valid_sessions: list[dict[str, Any]] = []
    if max_sessions_per_class is not None and max_sessions_per_class > 0:
        by_class: dict[str, list[dict[str, Any]]] = {}
        for s in candidate_sessions:
            by_class.setdefault(str(s["label"]), []).append(s)

        for lbl, class_sess in by_class.items():
            def _get_ts(sess: dict[str, Any]) -> float:
                rds = sess.get("readings", [])
                if rds:
                    return float(rds[-1].get("timestamp", 0) or rds[0].get("timestamp", 0))
                return 0.0

            class_sess.sort(key=_get_ts, reverse=True)
            kept = class_sess[:max_sessions_per_class]
            if len(class_sess) > max_sessions_per_class:
                logger.info(
                    "Capped class '%s' from %d to %d most recent sessions.",
                    lbl,
                    len(class_sess),
                    max_sessions_per_class,
                )
            valid_sessions.extend(kept)
    else:
        valid_sessions = candidate_sessions

    for session in valid_sessions:
        label = str(session.get("label") or "")
        if not label:
            continue
        readings = session.get("readings", [])

        df = pd.DataFrame(readings)

        # Check required IMU columns
        required_cols = {"ax", "ay", "az", "gx", "gy", "gz"}
        if not required_cols.issubset(df.columns):
            continue

        # Chronological sort if timestamp available
        ts_col = None
        for candidate in ["timestamp", "timestamp_epoch_us", "ts"]:
            if candidate in df.columns:
                ts_col = candidate
                break

        if ts_col:
            df = df.sort_values(ts_col).reset_index(drop=True)
            ts_vals = df[ts_col].to_numpy(dtype=float)
            delta_ts = ts_vals[-1] - ts_vals[0]

            t0 = ts_vals[0]
            if t0 > 1e14 or delta_ts > 100_000:
                scale = 1e6  # Microseconds
            elif t0 > 1e11 or delta_ts > 100:
                scale = 1e3  # Milliseconds
            elif delta_ts > 0:
                scale = 1.0  # Seconds
            else:
                scale = None
        else:
            scale = None

        total_samples = len(df)
        windows_extracted = 0

        # Detect dynamic event peak for punctual events (falls, stumble_recover)
        punctual = is_punctual_event(label)
        peak_idx = locate_dynamic_event_peak(df) if punctual else None

        if scale and scale > 0 and (delta_ts / scale) >= window_size_sec:
            t_sec = (ts_vals - ts_vals[0]) / scale
            max_t = t_sec[-1]
            curr_t = 0.0
            t_peak = float(t_sec[peak_idx]) if peak_idx is not None else None
            last_extracted_start = -1.0

            while curr_t + window_size_sec <= max_t + 1e-5:
                # Event-centric windowing: reject windows that don't cover the dynamic event
                if t_peak is not None:
                    is_event_window = curr_t <= t_peak <= curr_t + window_size_sec
                    if not is_event_window:
                        curr_t += step_sec
                        continue

                window_mask = (t_sec >= curr_t) & (t_sec <= curr_t + window_size_sec)
                window_df = df.loc[window_mask]
                if len(window_df) >= 5:
                    feat = compute_window_features(window_df)
                    X_rows.append(feat)
                    y_labels.append(label)
                    windows_extracted += 1
                    last_extracted_start = curr_t
                curr_t += step_sec

            # Tail-window alignment: capture final window ending at max_t if not covered
            tail_start_t = max_t - window_size_sec
            if tail_start_t > 0 and (last_extracted_start < 0 or (tail_start_t - last_extracted_start) >= 0.1):
                if t_peak is None or (tail_start_t <= t_peak <= max_t):
                    tail_mask = (t_sec >= tail_start_t) & (t_sec <= max_t)
                    tail_df = df.loc[tail_mask]
                    if len(tail_df) >= 5:
                        feat = compute_window_features(tail_df)
                        X_rows.append(feat)
                        y_labels.append(label)
                        windows_extracted += 1
        else:
            duration_hint = float(session.get("duration_sec", 5.0) or 5.0)
            samples_per_sec = max(total_samples / max(duration_hint, 0.5), 10.0)
            window_samples = max(int(window_size_sec * samples_per_sec), 5)
            step_samples = max(int(step_sec * samples_per_sec), 1)
            last_extracted_start_idx = -1

            for start in range(0, total_samples - window_samples + 1, step_samples):
                if peak_idx is not None:
                    is_event_window = start <= peak_idx <= start + window_samples
                    if not is_event_window:
                        continue

                window_df = df.iloc[start : start + window_samples]
                feat = compute_window_features(window_df)
                X_rows.append(feat)
                y_labels.append(label)
                windows_extracted += 1
                last_extracted_start_idx = start

            # Tail-window alignment (index-based)
            if total_samples >= window_samples:
                tail_start_idx = total_samples - window_samples
                min_diff_samples = max(int(0.1 * samples_per_sec), 1)
                if tail_start_idx > 0 and (
                    last_extracted_start_idx < 0 or (tail_start_idx - last_extracted_start_idx) >= min_diff_samples
                ):
                    if peak_idx is None or (tail_start_idx <= peak_idx <= total_samples):
                        window_df = df.iloc[tail_start_idx:total_samples]
                        feat = compute_window_features(window_df)
                        X_rows.append(feat)
                        y_labels.append(label)
                        windows_extracted += 1

        if windows_extracted == 0 and total_samples >= 5:
            feat = compute_window_features(df)
            X_rows.append(feat)
            y_labels.append(label)

    summary: dict[str, Any] = {
        "total_windows": len(X_rows),
        "total_sessions": len(valid_sessions),
        "session_ids": [
            str(s.get("session_id") or s.get("id"))
            for s in valid_sessions
            if (s.get("session_id") or s.get("id"))
        ],
        "class_sessions": {
            lbl: sum(1 for s in valid_sessions if s.get("label") == lbl)
            for lbl in set(s.get("label") for s in valid_sessions if s.get("label"))
        },
        "class_windows": (
            {lbl: int(np.sum(np.array(y_labels) == lbl)) for lbl in set(y_labels)}
            if y_labels
            else {}
        ),
    }

    if not X_rows:
        df_res, y_res = pd.DataFrame(), np.array([])
        return (df_res, y_res, summary) if return_summary else (df_res, y_res)

    df_res, y_res = pd.DataFrame(X_rows), np.array(y_labels)
    return (df_res, y_res, summary) if return_summary else (df_res, y_res)
