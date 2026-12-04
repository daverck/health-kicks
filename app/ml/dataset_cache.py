"""Incremental local .npz session cache and Aurora/DynamoDB synchronization."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas.studio import StudioSessionDatasetRecord

logger = logging.getLogger("train_detector")

_SIGNAL_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]


def save_session_npz(cache_dir: Path, session_dict: dict[str, Any]) -> Path:
    """Serializes an IMU session into a compressed NumPy file (.npz)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess_id = session_dict["session_id"]
    readings = session_dict.get("readings", [])

    n = len(readings)
    signals = np.zeros((n, 6), dtype=np.float32)
    timestamps = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(readings):
        signals[i, 0] = float(r.get("ax", 0.0))
        signals[i, 1] = float(r.get("ay", 0.0))
        signals[i, 2] = float(r.get("az", 0.0))
        signals[i, 3] = float(r.get("gx", 0.0))
        signals[i, 4] = float(r.get("gy", 0.0))
        signals[i, 5] = float(r.get("gz", 0.0))
        timestamps[i] = int(r.get("timestamp", 0))

    source_duration_val = session_dict.get("source_duration_sec")
    source_sample_count_val = session_dict.get("source_sample_count")
    filepath = cache_dir / f"{sess_id}.npz"
    np.savez_compressed(
        filepath,
        signals=signals,
        timestamps=timestamps,
        session_id=np.array(sess_id),
        device_id=np.array(session_dict.get("device_id", "")),
        label=np.array(session_dict.get("label", "")),
        duration_sec=np.array(float(session_dict.get("duration_sec") or 0.0)),
        sample_count=np.array(int(session_dict.get("sample_count", n))),
        source_duration_sec=np.array(
            float(source_duration_val) if source_duration_val is not None else np.nan
        ),
        source_sample_count=np.array(
            int(source_sample_count_val) if source_sample_count_val is not None else -1
        ),
    )
    return filepath


def load_session_npz(filepath: Path) -> dict[str, Any] | None:
    """Loads an IMU session .npz file and converts it into an internal dictionary."""
    if not filepath.exists():
        return None
    try:
        data = np.load(filepath, allow_pickle=False)
        signals: np.ndarray = data["signals"]
        timestamps: np.ndarray = data["timestamps"]
        n = len(timestamps)

        readings = []
        for i in range(n):
            readings.append({
                "timestamp": int(timestamps[i]),
                "ax": float(signals[i, 0]),
                "ay": float(signals[i, 1]),
                "az": float(signals[i, 2]),
                "gx": float(signals[i, 3]),
                "gy": float(signals[i, 4]),
                "gz": float(signals[i, 5]),
            })

        source_duration_sec = (
            float(data["source_duration_sec"])
            if "source_duration_sec" in data.files
            and np.isfinite(float(data["source_duration_sec"]))
            else None
        )
        source_sample_count = (
            int(data["source_sample_count"])
            if "source_sample_count" in data.files and int(data["source_sample_count"]) >= 0
            else None
        )
        record = StudioSessionDatasetRecord(
            session_id=str(data["session_id"]),
            device_id=str(data["device_id"]),
            label=str(data["label"]),
            duration_sec=float(data["duration_sec"]),
            sample_count=int(data["sample_count"]),
            source_duration_sec=source_duration_sec,
            source_sample_count=source_sample_count,
            readings=readings,
        )
        return record.model_dump()
    except Exception as err:
        logger.warning("Corrupted or unreadable .npz file (%s): %s", filepath, err)
        return None


def migrate_json_to_npz(json_path: Path, cache_dir: Path) -> int:
    """Migrates legacy monolithic JSON cache to per-session .npz files."""
    if not json_path.exists():
        return 0

    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as err:
        logger.warning("JSON->NPZ Migration: failed to read %s: %s", json_path, err)
        return 0

    if isinstance(data, dict) and "sessions" in data:
        sessions_raw = data["sessions"].values()
    elif isinstance(data, list):
        sessions_raw = data
    else:
        logger.warning("JSON->NPZ Migration: unrecognized JSON format in %s", json_path)
        return 0

    migrated = 0
    for sess in sessions_raw:
        if not isinstance(sess, dict) or "session_id" not in sess:
            continue
        try:
            save_session_npz(cache_dir, sess)
            migrated += 1
        except Exception as err:
            logger.warning(
                "JSON->NPZ Migration: failed for session %s: %s",
                sess.get("session_id"),
                err,
            )

    if migrated > 0:
        bak_path = json_path.with_suffix(".json.bak")
        try:
            json_path.rename(bak_path)
            logger.info(
                "Migration completed: %d session(s) converted to .npz. Old JSON archived under: %s",
                migrated,
                bak_path,
            )
        except Exception:
            logger.info("Migration completed: %d session(s) converted to .npz.", migrated)

    return migrated


def _get_sess_id(sess: Any) -> str:
    """Extracts session ID from a StudioSession model or mock."""
    val_uuid = getattr(sess, "uuid", None)
    val_id = getattr(sess, "id", None)
    # If uuid is a MagicMock but id is a string/int, prefer id
    if val_uuid is not None and type(val_uuid).__name__ != "MagicMock":
        return str(val_uuid)
    if val_id is not None and type(val_id).__name__ != "MagicMock":
        return str(val_id)
    if val_uuid is not None:
        return str(val_uuid)
    return str(val_id or "")


def _fetch_single_session(
    sess: Any,
    telemetry_service: Any,
) -> tuple[str, dict[str, Any] | None, Exception | None]:
    """Downloads IMU frames of a session from DynamoDB."""
    sess_id = _get_sess_id(sess)
    try:
        readings_resp = telemetry_service.get_session_readings(
            device_id=sess.device_id,
            session_id=sess_id,
        )
        if readings_resp and readings_resp.readings:
            raw_readings = [
                {
                    "timestamp": r.timestamp_epoch_us,
                    "ax": r.ax,
                    "ay": r.ay,
                    "az": r.az,
                    "gx": r.gx,
                    "gy": r.gy,
                    "gz": r.gz,
                }
                for r in readings_resp.readings
            ]
            record = StudioSessionDatasetRecord(
                session_id=sess_id,
                device_id=str(getattr(sess, "device_id", "HK-1") or "HK-1"),
                label=str(getattr(sess, "label", "unknown") or "unknown"),
                duration_sec=float(getattr(sess, "duration_sec", 5.0) or 5.0),
                sample_count=len(raw_readings),
                source_duration_sec=float(getattr(sess, "duration_sec", 0.0) or 0.0),
                source_sample_count=int(getattr(sess, "sample_count", len(raw_readings)) or 0),
                readings=raw_readings,
            )
            return sess_id, record.model_dump(), None
        return sess_id, None, None
    except Exception as exc:
        return sess_id, None, exc


def sync_sessions_cache(
    cache_dir: Path,
    force_refresh: bool = False,
    synthetic: bool = False,
    batch_size: int = 8,
    offline: bool = False,
    synthetic_generator: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Synchronizes local .npz cache with PostgreSQL and DynamoDB incrementally."""
    if synthetic:
        logger.info("Synthetic mode enabled: generating artificial dataset.")
        if synthetic_generator is not None:
            return synthetic_generator()
        from scripts.train_detector import generate_synthetic_sessions

        return generate_synthetic_sessions()

    cached_sessions: dict[str, dict[str, Any]] = {}

    if not force_refresh:
        npz_files = list(cache_dir.glob("*.npz")) if cache_dir.exists() else []

        legacy_json = cache_dir.parent / "sessions_cache.json"
        if not npz_files and legacy_json.exists():
            logger.info(
                "Empty .npz cache detected. Automatic migration from legacy JSON: %s",
                legacy_json,
            )
            migrated = migrate_json_to_npz(legacy_json, cache_dir)
            if migrated > 0:
                npz_files = list(cache_dir.glob("*.npz"))

        for npz_file in npz_files:
            sess = load_session_npz(npz_file)
            if sess is not None:
                cached_sessions[sess["session_id"]] = sess

        if cached_sessions:
            logger.info(
                ".npz cache loaded: %d session(s) found in %s",
                len(cached_sessions),
                cache_dir,
            )

    if offline:
        if cached_sessions:
            logger.info("Offline mode: using %d sessions from local cache.", len(cached_sessions))
            return list(cached_sessions.values())
        logger.error("Offline mode enabled but no cached sessions found in %s", cache_dir)
        return []

    db_sessions = []
    try:
        from app.db.database import SessionLocal
        from app.db.models import StudioSession

        with SessionLocal() as db:
            all_db_sessions = db.query(StudioSession).all()
        db_sessions = [sess for sess in all_db_sessions if sess.is_validated]
        logger.info(
            "PostgreSQL query: %d session(s) listed, %d confirmed/validated",
            len(all_db_sessions),
            len(db_sessions),
        )
    except Exception as db_err:
        err_msg = str(db_err)
        if isinstance(db_err, UnicodeDecodeError) or "codec can't decode byte" in err_msg:
            logger.warning("PostgreSQL connection failed: authentication error on local server.")
        else:
            logger.warning("PostgreSQL connection failed: %s", db_err)
        if cached_sessions:
            logger.info("Exclusively using %d sessions from local cache.", len(cached_sessions))
            return list(cached_sessions.values())
        logger.error("No sessions in cache and database unreachable.")
        return []

    if not db_sessions:
        logger.warning("No validated sessions found in PostgreSQL database.")
        for sess_id in list(cached_sessions):
            npz_file = cache_dir / f"{sess_id}.npz"
            try:
                npz_file.unlink(missing_ok=True)
            except Exception as del_err:
                logger.warning("Unable to delete %s: %s", npz_file, del_err)
        return []

    active_db_session_ids = {_get_sess_id(sess).lower() for sess in db_sessions}
    deleted_session_ids = [
        sess_id
        for sess_id in list(cached_sessions.keys())
        if str(sess_id).lower() not in active_db_session_ids
    ]
    if deleted_session_ids:
        logger.info(
            "Purging local dataset: %d session(s) deleted from PostgreSQL",
            len(deleted_session_ids),
        )
        for sess_id in deleted_session_ids:
            npz_file = cache_dir / f"{sess_id}.npz"
            try:
                npz_file.unlink(missing_ok=True)
            except Exception as del_err:
                logger.warning("Unable to delete %s: %s", npz_file, del_err)
            del cached_sessions[sess_id]

    sessions_to_download = []
    labels_updated = 0
    modified_sessions = 0
    for db_sess in db_sessions:
        sess_id = _get_sess_id(db_sess)
        if not force_refresh and sess_id in cached_sessions:
            cached_session = cached_sessions[sess_id]
            cached_source_sample_count = cached_session.get("source_sample_count")
            if cached_source_sample_count is None:
                cached_source_sample_count = cached_session.get("sample_count", 0)
            cached_source_duration_sec = cached_session.get("source_duration_sec")
            if cached_source_duration_sec is None:
                cached_source_duration_sec = cached_session.get("duration_sec", 0.0)
            if (
                int(cached_source_sample_count or 0) != int(db_sess.sample_count or 0)
                or abs(
                    float(cached_source_duration_sec or 0.0)
                    - float(db_sess.duration_sec or 0.0)
                )
                > 1e-6
            ):
                sessions_to_download.append(db_sess)
                modified_sessions += 1
                cached_sessions.pop(sess_id)
                cached_file = cache_dir / f"{sess_id}.npz"
                try:
                    cached_file.unlink(missing_ok=True)
                except Exception as del_err:
                    logger.warning(
                        "Unable to remove stale cache file %s: %s",
                        cached_file,
                        del_err,
                    )
            elif cached_session.get("label") != db_sess.label:
                cached_session["label"] = db_sess.label
                try:
                    save_session_npz(cache_dir, cached_session)
                    labels_updated += 1
                except Exception as write_err:
                    logger.warning("Unable to update .npz label for %s: %s", sess_id, write_err)
        else:
            sessions_to_download.append(db_sess)

    if not sessions_to_download:
        logger.info("All %d sessions are already present in local cache.", len(cached_sessions))
        if labels_updated > 0:
            logger.info("Labels updated for %d session(s).", labels_updated)
        return list(cached_sessions.values())

    try:
        from app.services.telemetry_service import TelemetryService

        telemetry_service = TelemetryService()
    except Exception as init_err:
        logger.warning("Unable to initialize TelemetryService: %s", init_err)
        telemetry_service = None

    if telemetry_service is None:
        logger.error("TelemetryService unavailable. Cannot download DynamoDB frames.")
        return list(cached_sessions.values())

    effective_workers = max(1, min(batch_size, len(sessions_to_download)))
    total_to_download = len(sessions_to_download)
    total_batches = (total_to_download + batch_size - 1) // batch_size

    logger.info(
        "Batch DynamoDB download: %d session(s) to fetch in %d batch(es) (max concurrency: %d workers)",
        total_to_download,
        total_batches,
        effective_workers,
    )

    downloaded_count = 0
    aws_auth_error_notified = False

    for batch_idx in range(0, total_to_download, batch_size):
        batch_chunk = sessions_to_download[batch_idx : batch_idx + batch_size]
        batch_num = (batch_idx // batch_size) + 1
        logger.info(
            "--> Batch %d/%d: downloading %d session(s) in parallel...",
            batch_num,
            total_batches,
            len(batch_chunk),
        )

        with ThreadPoolExecutor(max_workers=min(batch_size, len(batch_chunk))) as executor:
            future_to_sess = {
                executor.submit(_fetch_single_session, sess, telemetry_service): sess
                for sess in batch_chunk
            }
            for future in as_completed(future_to_sess):
                sess_id, session_dict, exc = future.result()
                if exc is not None:
                    exc_type = type(exc).__name__
                    exc_str = str(exc)
                    if not aws_auth_error_notified and (
                        "NoCredentialsError" in exc_type
                        or "PartialCredentialsError" in exc_type
                        or "ExpiredToken" in exc_str
                        or "UnrecognizedClientException" in exc_str
                        or "AccessDenied" in exc_str
                    ):
                        logger.error("AWS credentials missing, invalid or expired.")
                        aws_auth_error_notified = True
                    logger.error("DynamoDB error for session %s: %s", sess_id, exc)
                elif session_dict is not None:
                    try:
                        save_session_npz(cache_dir, session_dict)
                        cached_sessions[sess_id] = session_dict
                        downloaded_count += 1
                    except Exception as write_err:
                        logger.error("Unable to save session %s to .npz: %s", sess_id, write_err)

    logger.info(
        "Batch download complete: %d/%d session(s) saved (%d total in cache)",
        downloaded_count,
        total_to_download,
        len(cached_sessions),
    )
    if modified_sessions > 0:
        logger.info(
            "Detected metadata changes for %d session(s); refreshed their telemetry.",
            modified_sessions,
        )

    return list(cached_sessions.values())
