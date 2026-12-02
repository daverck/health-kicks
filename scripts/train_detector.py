"""Local ML training script for Edge activity classifier (HealthKicks).

This script connects to project databases (Aurora PostgreSQL and DynamoDB) to
retrieve validated Studio recording sessions, maintains an incremental local
cache to minimize network calls, extracts biomechanical and temporal features
from the IMU across sliding windows (duration: --window-size, default 3.0s;
step/overlap: --window-step, default 0.5s), benchmarks several Edge-adapted
classifiers via cross-validation (Stratified 5-Fold), and serializes the
champion model as a joblib artifact.

Windowing parameters:
    - window-size: duration of raw signal accumulation for feature extraction (3.0s).
    - window-step: temporal advance / stride between successive sliding windows (0.5s).

By default, candidate models are strictly constrained to m2cgen-compatible
estimators (RandomForest, ExtraTrees, LogisticRegression) with depths tailored
for ESP32-S3 Flash memory footprint.

Prerequisites:
    1. Data science dependencies are isolated in the optional 'ml' group:
       $ uv sync --group ml

    2. AWS CLI authentication for access to real DynamoDB telemetry data:
       $ aws sso login    # (or 'aws login' / 'aws configure')
       Note: '--synthetic' flag allows skipping AWS for offline training.

Usage examples:
    # Standard training with m2cgen-compatible models by default:
    $ uv run python -m scripts.train_detector

    # Include non-C transpilable models (e.g., HistGradientBoosting) for research:
    $ uv run python -m scripts.train_detector --include-unsupported-c

    # Batch download with custom concurrency (e.g., 12 workers):
    $ uv run python -m scripts.train_detector --batch-size 12

    # Force complete resynchronization from PostgreSQL & DynamoDB:
    $ uv run python -m scripts.train_detector --force-refresh

    # Development / offline demo mode with synthetic dataset (no AWS access needed):
    $ uv run python -m scripts.train_detector --synthetic
"""
import argparse
import logging
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.dataset_cache import (
    _SIGNAL_COLS,
    _fetch_single_session,
    _get_sess_id,
    load_session_npz,
    migrate_json_to_npz,
    save_session_npz,
    sync_sessions_cache,
)
from app.ml.features import compute_window_features
from app.ml.windowing import (
    DEFAULT_EXCLUDED_LABELS,
    PUNCTUAL_EVENT_LABELS,
    build_dataset_from_sessions,
    is_benign_activity,
    is_fall_activity,
    is_punctual_event,
    locate_dynamic_event_peak,
)

__all__ = [
    "DEFAULT_EXCLUDED_LABELS",
    "PUNCTUAL_EVENT_LABELS",
    "_SIGNAL_COLS",
    "_fetch_single_session",
    "_get_sess_id",
    "build_dataset_from_sessions",
    "compute_window_features",
    "generate_synthetic_sessions",
    "is_benign_activity",
    "is_fall_activity",
    "is_punctual_event",
    "load_project_env",
    "load_session_npz",
    "locate_dynamic_event_peak",
    "main",
    "migrate_json_to_npz",
    "parse_args",
    "save_session_npz",
    "sync_sessions_cache",
    "train_and_benchmark",
]

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("train_detector")


def load_project_env() -> None:
    """Loads project .env file without overriding already defined variables."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


# -----------------------------------------------------------------------------
# 3. SYNTHETIC SESSION GENERATOR (Tests & Demo)
# -----------------------------------------------------------------------------
def generate_synthetic_sessions(n_per_class: int = 25) -> list[dict[str, Any]]:
    """Generates a synthetic IMU biomechanical dataset."""
    np.random.seed(42)
    sessions: list[dict[str, Any]] = []
    sampling_freq = 50.0
    duration = 5.0
    n_points = int(duration * sampling_freq)
    t = np.linspace(0, duration, n_points)

    classes = ["walk", "idle", "fall_forward", "stairs_up", "stairs_down", "fall_recovery"]

    for label in classes:
        for idx in range(n_per_class):
            sess_id = f"synth_{label}_{idx:03d}"
            base_time = 1720000000_000_000 + idx * 10_000_000

            if label == "walk":
                ax = 0.8 * np.sin(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.2, n_points)
                ay = 9.8 + 2.0 * np.cos(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.3, n_points)
                az = 0.5 * np.sin(2 * np.pi * 1.8 * t + 0.5) + np.random.normal(0, 0.2, n_points)
                gx = 0.3 * np.cos(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.05, n_points)
                gy = 0.2 * np.sin(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.05, n_points)
                gz = 0.4 * np.cos(2 * np.pi * 1.8 * t) + np.random.normal(0, 0.05, n_points)

            elif label == "idle":
                ax = np.random.normal(0, 0.04, n_points)
                ay = 9.8 + np.random.normal(0, 0.04, n_points)
                az = np.random.normal(0, 0.04, n_points)
                gx = np.random.normal(0, 0.01, n_points)
                gy = np.random.normal(0, 0.01, n_points)
                gz = np.random.normal(0, 0.01, n_points)

            elif label == "fall_forward":
                fall_start = int(2.2 * sampling_freq)
                impact_idx = int(2.6 * sampling_freq)
                rest_idx = int(3.0 * sampling_freq)

                ax = np.random.normal(0, 0.2, n_points)
                ay = np.random.normal(9.8, 0.3, n_points)
                az = np.random.normal(0, 0.2, n_points)
                gx = np.random.normal(0, 0.1, n_points)
                gy = np.random.normal(0, 0.1, n_points)
                gz = np.random.normal(0, 0.1, n_points)

                ay[fall_start:impact_idx] *= 0.1
                ax[fall_start:impact_idx] *= 0.1
                az[fall_start:impact_idx] *= 0.1

                ay[impact_idx : impact_idx + 4] = 28.0 + np.random.normal(0, 2.0, 4)
                ax[impact_idx : impact_idx + 4] = 15.0 + np.random.normal(0, 1.5, 4)
                gx[impact_idx - 5 : impact_idx + 5] = 7.5 + np.random.normal(0, 0.5, 10)

                ay[rest_idx:] = 0.2 + np.random.normal(0, 0.05, n_points - rest_idx)
                az[rest_idx:] = 9.7 + np.random.normal(0, 0.05, n_points - rest_idx)
                gx[rest_idx:] = np.random.normal(0, 0.02, n_points - rest_idx)

            elif label == "stairs_up":
                ax = 1.2 * np.sin(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.3, n_points)
                ay = 9.8 + 4.2 * np.sin(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.4, n_points)
                az = 1.1 * np.cos(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.3, n_points)
                gx = 0.7 * np.cos(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.1, n_points)
                gy = 0.4 * np.sin(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.1, n_points)
                gz = 0.5 * np.cos(2 * np.pi * 1.3 * t) + np.random.normal(0, 0.1, n_points)

            elif label == "stairs_down":
                ax = 1.0 * np.sin(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.3, n_points)
                ay = 9.8 + 3.0 * np.sin(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.4, n_points)
                az = 0.9 * np.cos(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.3, n_points)
                gx = 0.5 * np.cos(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.1, n_points)
                gy = 0.3 * np.sin(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.1, n_points)
                gz = 0.6 * np.cos(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.1, n_points)

            elif label == "fall_recovery":
                # Fall impact at 1.0s, brief stillness on floor, then stand-up motion from 2.5s to 4.2s
                ax = np.random.normal(0, 0.1, n_points)
                ay = np.random.normal(9.8, 0.2, n_points)
                az = np.random.normal(0, 0.1, n_points)
                gx = np.random.normal(0, 0.05, n_points)
                gy = np.random.normal(0, 0.05, n_points)
                gz = np.random.normal(0, 0.05, n_points)

                impact_idx = int(1.0 * sampling_freq)
                standup_idx = int(2.5 * sampling_freq)
                ay[impact_idx:standup_idx] = 0.5 + np.random.normal(0, 0.05, standup_idx - impact_idx)
                az[impact_idx:standup_idx] = 9.6 + np.random.normal(0, 0.05, standup_idx - impact_idx)

                rec_len = int(1.5 * sampling_freq)
                t_rec = np.linspace(0, 1, rec_len)
                ay[standup_idx : standup_idx + rec_len] = (0.5 + 9.3 * t_rec) + 1.5 * np.sin(np.pi * t_rec)
                az[standup_idx : standup_idx + rec_len] = 9.6 * (1.0 - t_rec)
                gx[standup_idx : standup_idx + rec_len] = 2.0 * np.sin(np.pi * t_rec) + np.random.normal(0, 0.1, rec_len)

            readings = [
                {
                    "timestamp": int(base_time + i * (1_000_000 / sampling_freq)),
                    "ax": float(ax[i]),
                    "ay": float(ay[i]),
                    "az": float(az[i]),
                    "gx": float(gx[i]),
                    "gy": float(gy[i]),
                    "gz": float(gz[i]),
                }
                for i in range(n_points)
            ]

            sessions.append(
                {
                    "session_id": sess_id,
                    "device_id": f"dev_synth_{idx%5:02d}",
                    "label": label,
                    "duration_sec": duration,
                    "sample_count": len(readings),
                    "readings": readings,
                }
            )

    return sessions


# -----------------------------------------------------------------------------
# 4. MULTI-MODEL BENCHMARK & FINAL TRAINING
# -----------------------------------------------------------------------------
def train_and_benchmark(
    X: pd.DataFrame,
    y: np.ndarray,
    output_model_path: str = "scripts/models/activity_classifier.joblib",
    window_size_sec: float = 3.0,
    include_unsupported_c: bool = False,
    model_version: str | None = None,
    selection_criteria: dict[str, Any] | None = None,
    dataset_summary: dict[str, Any] | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Compares candidate classifiers using 5-Fold Stratified CV.

    By default, only m2cgen-compatible models configured for ESP32 constraints
    are evaluated. If include_unsupported_c is True, HistGradientBoosting is added.
    """
    if len(X) == 0 or len(y) == 0:
        raise ValueError("Window dataset is empty. Cannot start training.")

    print("\n" + "=" * 68)
    print("DATASET READY: TEMPORAL WINDOW EXTRACTION")
    print("=" * 68)
    print(f"Total extracted windows : {len(X)}")
    print(f"Matrix X dimensions     : {X.shape[0]} rows x {X.shape[1]} features")
    print(f"Target profile          : {'RESEARCH (All Models)' if include_unsupported_c else 'EDGE EMBEDDED (m2cgen C compatible)'}")
    print("Class distribution :")
    for lbl, count in pd.Series(y).value_counts().items():
        pct = (count / len(y)) * 100
        cat_tag = "CRITICAL FALL" if is_fall_activity(lbl) else "BENIGN"
        print(f"  * {lbl:<18} : {count:4d} windows ({pct:5.1f} %) [{cat_tag}]")
    print("=" * 68 + "\n")

    # Base candidate models: 100% compatible m2cgen & optimized for ESP32 flash memory
    models: dict[str, Any] = {
        "RandomForest_Standard": RandomForestClassifier(
            n_estimators=40, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "RandomForest_Light": RandomForestClassifier(
            n_estimators=30, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "ExtraTrees_Standard": ExtraTreesClassifier(
            n_estimators=40, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    # Include non-transpilable / experimental models only when explicitly requested
    if include_unsupported_c:
        models["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=100, max_depth=5, random_state=42
        )
        models["LogisticRegression"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )

    min_class_samples = pd.Series(y).value_counts().min()
    n_splits = max(min(5, min_class_samples), 2)

    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print(f"[BENCHMARK] Cross validation ({n_splits} stratified folds):")
    header = f"{'Model':<24} | {'Accuracy':<10} | {'Precision':<12} | {'Recall':<10} | {'F1-Macro':<10}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    scores_summary: dict[str, dict[str, Any]] = {}
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    for name, clf in models.items():
        try:
            cv_res = cross_validate(clf, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            mean_acc = float(np.mean(cv_res["test_accuracy"]))
            mean_prec = float(np.mean(cv_res["test_precision_macro"]))
            mean_rec = float(np.mean(cv_res["test_recall_macro"]))
            mean_f1 = float(np.mean(cv_res["test_f1_macro"]))

            scores_summary[name] = {
                "accuracy": mean_acc,
                "precision_macro": mean_prec,
                "recall_macro": mean_rec,
                "f1_macro": mean_f1,
                "estimator": clf,
            }

            print(
                f"{name:<24} | {mean_acc*100:8.2f} % | {mean_prec*100:10.2f} % | {mean_rec*100:8.2f} % | {mean_f1*100:8.2f} %"
            )
        except Exception as cv_err:
            logger.warning("CV evaluation failed for %s: %s", name, cv_err)

    if not scores_summary:
        raise RuntimeError("No model could be successfully evaluated in cross-validation.")

    print("-" * len(header))

    best_name = max(scores_summary, key=lambda k: scores_summary[k]["f1_macro"])
    best_info = scores_summary[best_name]
    best_clf = best_info["estimator"]

    # Compute cross-validated predictions and per-class metrics for champion
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import cross_val_predict
    y_pred_cv = cross_val_predict(best_clf, X, y, cv=cv, n_jobs=-1)
    report_dict = classification_report(y, y_pred_cv, output_dict=True, zero_division=0)
    class_metrics: dict[str, dict[str, Any]] = {}
    unique_labels = [str(c) for c in np.unique(y)]
    for cls in np.unique(y):
        cls_str = str(cls)
        if cls_str in report_dict:
            class_metrics[cls_str] = {
                "precision": float(report_dict[cls_str]["precision"]),
                "recall": float(report_dict[cls_str]["recall"]),
                "f1_score": float(report_dict[cls_str]["f1-score"]),
                "support_windows": int(report_dict[cls_str]["support"]),
            }

    # Normalized confusion matrix (0.0 to 1.0 per true class)
    cm_normalized = confusion_matrix(y, y_pred_cv, labels=unique_labels, normalize="true")
    matrix_list = [[round(float(v), 4) for v in row] for row in cm_normalized]
    confusion_matrix_payload = {
        "labels": unique_labels,
        "matrix": matrix_list,
    }

    print(f"\n[CHAMPION] Selected model: {best_name}")
    print(f"   F1 Score (macro)     : {best_info['f1_macro']*100:.2f} %")
    print(f"   Precision (macro)    : {best_info['precision_macro']*100:.2f} %")
    print(f"   Recall (macro)       : {best_info['recall_macro']*100:.2f} %")
    print(f"   Global Accuracy      : {best_info['accuracy']*100:.2f} %")

    print("\n[TRAINING] Retraining champion model on 100% of dataset...")
    best_clf.fit(X, y)

    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    unique_classes = [str(c) for c in np.unique(y)]
    fall_classes = [c for c in unique_classes if is_fall_activity(c)]
    benign_classes = [c for c in unique_classes if is_benign_activity(c)]

    package = {
        "model_version": model_version or "v1.0.0",
        "model_name": best_name,
        "estimator": best_clf,
        "feature_names": list(X.columns),
        "classes": unique_classes,
        "fall_classes": fall_classes,
        "benign_classes": benign_classes,
        "window_size_sec": float(window_size_sec),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "selection_criteria": selection_criteria or {},
        "dataset_summary": dataset_summary or {},
        "is_m2cgen_compatible": (best_name != "HistGradientBoosting"),
        "metrics": {
            "f1_macro": best_info["f1_macro"],
            "accuracy": best_info["accuracy"],
            "precision_macro": best_info["precision_macro"],
            "recall_macro": best_info["recall_macro"],
            "class_metrics": class_metrics,
            "confusion_matrix": confusion_matrix_payload,
        },
    }

    joblib.dump(package, out_path)
    file_size_kb = out_path.stat().st_size / 1024.0
    print(f"[OK] Artifact exported successfully: {out_path} ({file_size_kb:.1f} KB)")
    print("=" * 68 + "\n")

    return package


# -----------------------------------------------------------------------------
# 5. CLI ENTRYPOINT
# -----------------------------------------------------------------------------
def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(
        description="Trains the Edge fall detection model from Studio sessions."
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignores local cache and re-downloads all frames from DynamoDB.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="scripts/data/sessions",
        help="Per-session .npz cache directory (default: scripts/data/sessions).",
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default="scripts/models/activity_classifier.joblib",
        help="Output path for serialized model artifact (default: scripts/models/activity_classifier.joblib).",
    )
    parser.add_argument(
        "--window-size",
        type=float,
        default=3.0,
        help="Duration of raw signal accumulation in seconds used to extract temporal & biomechanical features (default: 3.0s).",
    )
    parser.add_argument(
        "--window-step",
        type=float,
        default=0.5,
        help="Sliding step / temporal shift between successive extracted windows in seconds, defining the overlap (default: 0.5s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of concurrent DynamoDB downloads in thread pool (default: 8).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generates an example synthetic dataset (useful without active AWS or DB).",
    )
    parser.add_argument(
        "--include-unsupported-c",
        action="store_true",
        help="Include non-m2cgen models (HistGradientBoosting) in CV benchmark.",
    )
    parser.add_argument(
        "--min-sessions-per-class",
        type=int,
        default=20,
        help="Minimum number of recording sessions required to include a class in training (default: 20).",
    )
    parser.add_argument(
        "--max-sessions-per-class",
        type=int,
        default=None,
        help="Maximum number of most recent recording sessions to keep per class (default: None, keep all).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use local .npz session cache without querying remote PostgreSQL / DynamoDB.",
    )
    parser.add_argument(
        "--min-date",
        "--since-date",
        type=str,
        default=None,
        help="Filter sessions recorded on or after this date (format: YYYY-MM-DD).",
    )
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> int:
    """Main entrypoint for the training script."""
    load_project_env()
    args = parse_args(argv)
    cache_file = Path(args.cache_dir)
    min_sessions = 0 if args.synthetic else args.min_sessions_per_class

    print("=" * 68)
    print("HEALTHKICKS EDGE ML - ACTIVITY CLASSIFIER TRAINING PIPELINE")
    print("=" * 68)
    print(f"* .npz Cache dir       : {cache_file}")
    print(f"* Output model         : {args.output_model}")
    print(f"* Window size          : {args.window_size:.1f} s (step: {args.window_step:.1f} s)")
    print(f"* Batch concurrency    : {args.batch_size} concurrent sessions")
    print(f"* Force refresh        : {'YES' if args.force_refresh else 'NO'}")
    print(f"* Offline cache only   : {'YES' if args.offline else 'NO'}")
    print(f"* Synthetic data       : {'YES' if args.synthetic else 'NO'}")
    print(f"* Min sessions / class : {min_sessions}")
    print(f"* Max sessions / class : {args.max_sessions_per_class if args.max_sessions_per_class else 'ALL (unlimited)'}")
    print(f"* Min date filter      : {args.min_date if args.min_date else 'ALL (no date cutoff)'}")
    print(f"* Only m2cgen models   : {'NO (all models)' if args.include_unsupported_c else 'YES (default)'}")
    print("=" * 68 + "\n")

    # 1. Incremental cache synchronization
    sessions_data = sync_sessions_cache(
        cache_dir=cache_file,
        force_refresh=args.force_refresh,
        synthetic=args.synthetic,
        batch_size=args.batch_size,
        offline=args.offline,
    )

    if not sessions_data:
        logger.error("No session data available for training. Exiting.")
        return 1

    # 2. Featurization and windowing
    logger.info("Extracting features and sliding windows (min_sessions=%d)...", min_sessions)
    X, y = build_dataset_from_sessions(
        sessions_data=sessions_data,
        window_size_sec=args.window_size,
        step_sec=args.window_step,
        min_sessions_per_class=min_sessions,
        max_sessions_per_class=args.max_sessions_per_class,
        min_date=args.min_date,
    )

    if len(X) == 0:
        logger.error("No time windows could be extracted from sessions. Exiting.")
        return 1

    # 3. Benchmark and export champion model
    try:
        train_and_benchmark(
            X=X,
            y=y,
            output_model_path=args.output_model,
            window_size_sec=args.window_size,
            include_unsupported_c=args.include_unsupported_c,
        )
    except Exception as exc:
        logger.error("Error during training and benchmark: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
