"""Studio dataset statistics, per-class ML performance analytics, and author listing."""

from __future__ import annotations

from typing import Any

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.core.edge_ai import edge_ai_labels_sorted
from app.core.pseudonymization import get_subject_pseudonym
from app.db.models import StudioSession, User, UserRole
from app.schemas.studio import StudioAuthorSummary
from app.schemas.telemetry import (
    StudioClassDailyCount,
    StudioClassDetailStatsResponse,
    StudioClassDurationStats,
    StudioClassesSummaryResponse,
    StudioClassMlMetrics,
    StudioClassSummaryItem,
    StudioConfusionMatrix,
    StudioDatasetStatsResponse,
)


def compute_studio_stats(
    db: Session,
    user: User,
    device_id: str | None = None,
) -> StudioDatasetStatsResponse:
    """Compute studio dataset metrics from PostgreSQL (Aurora).

    - Non-admins only see aggregate stats for their own sessions.
    - Admins see global aggregates or device aggregates across all users.
    """
    query = db.query(StudioSession)

    if not user.is_admin:
        query = query.filter(StudioSession.user_id == user.id)

    if device_id is not None:
        query = query.filter(StudioSession.device_id == device_id)

    label_rows = (
        query.with_entities(
            StudioSession.label,
            func.count(StudioSession.uuid).label("total"),
            func.coalesce(
                func.sum(case((StudioSession.is_validated.is_(True), 1), else_=0)), 0
            ).label("validated"),
            func.coalesce(
                func.sum(case((StudioSession.is_validated.is_(False), 1), else_=0)), 0
            ).label("pending"),
            func.coalesce(func.sum(StudioSession.duration_sec), 0.0).label("duration_sum"),
            func.coalesce(func.sum(StudioSession.sample_count), 0).label("sample_sum"),
        )
        .group_by(StudioSession.label)
        .all()
    )
    total_sessions = sum(int(tot) for _lbl, tot, _val, _pend, _dur, _smp in label_rows)
    total_duration = sum(float(dur or 0.0) for _lbl, _tot, _val, _pend, dur, _smp in label_rows)
    total_samples = sum(int(smp or 0) for _lbl, _tot, _val, _pend, _dur, smp in label_rows)

    by_label = {str(lbl): int(total) for lbl, total, _val, _pend, _dur, _smp in label_rows}
    by_label_validated = {str(lbl): int(val) for lbl, _tot, val, _pend, _dur, _smp in label_rows}
    by_label_pending = {str(lbl): int(pend) for lbl, _tot, _val, pend, _dur, _smp in label_rows}

    return StudioDatasetStatsResponse(
        device_id=device_id,
        total_sessions=total_sessions,
        total_duration_sec=round(float(total_duration), 2),
        total_samples=int(total_samples),
        by_label=by_label,
        by_label_validated=by_label_validated,
        by_label_pending=by_label_pending,
    )


def compute_class_detail_stats(
    db: Session,
    user: User,
    label: str,
) -> StudioClassDetailStatsResponse:
    """Compute detailed per-class duration metrics, daily counts, and ML scores."""
    clean_label = str(label).strip()
    query = db.query(
        StudioSession.label,
        StudioSession.is_validated,
        StudioSession.duration_sec,
        StudioSession.created_at,
    ).filter(StudioSession.label == clean_label)

    if not user.is_admin:
        query = query.filter(StudioSession.user_id == user.id)

    sessions = query.order_by(StudioSession.created_at.asc()).all()

    total_sessions = len(sessions)
    validated_sessions = sum(1 for s in sessions if bool(s.is_validated))
    pending_sessions = total_sessions - validated_sessions

    durations = [
        float(s.duration_sec) for s in sessions if s.duration_sec is not None and s.duration_sec > 0
    ]
    if durations:
        import numpy as np

        median_sec = float(np.median(durations))
        mean_sec = float(np.mean(durations))
        std_sec = float(np.std(durations))
        min_sec = float(np.min(durations))
        max_sec = float(np.max(durations))
    else:
        median_sec = mean_sec = std_sec = min_sec = max_sec = 0.0

    duration_metrics = StudioClassDurationStats(
        median_sec=round(median_sec, 2),
        mean_sec=round(mean_sec, 2),
        std_sec=round(std_sec, 2),
        min_sec=round(min_sec, 2),
        max_sec=round(max_sec, 2),
    )

    daily_map: dict[str, dict[str, int]] = {}
    for s in sessions:
        if s.created_at:
            d_str = s.created_at.strftime("%Y-%m-%d")
        else:
            d_str = "unknown"
        if d_str not in daily_map:
            daily_map[d_str] = {"total": 0, "validated": 0, "pending": 0}
        daily_map[d_str]["total"] += 1
        if bool(s.is_validated):
            daily_map[d_str]["validated"] += 1
        else:
            daily_map[d_str]["pending"] += 1

    daily_counts = [
        StudioClassDailyCount(
            date=d_key,
            count=d_val["total"],
            validated_count=d_val["validated"],
            pending_count=d_val["pending"],
        )
        for d_key, d_val in sorted(daily_map.items())
    ]

    ml_metrics = StudioClassMlMetrics()
    try:
        from app.core.model_metrics import load_champion_model_metrics

        metrics_pkg = load_champion_model_metrics()
        class_metrics = metrics_pkg.get("class_metrics", {})
        if clean_label in class_metrics:
            cm = class_metrics[clean_label]
            ml_metrics = StudioClassMlMetrics(
                precision=round(float(cm.get("precision", 0.0)), 4),
                recall=round(float(cm.get("recall", 0.0)), 4),
                f1_score=round(float(cm.get("f1_score", 0.0)), 4),
                support_windows=int(cm.get("support_windows", 0)),
            )
    except Exception:
        pass

    sorted_days = [d.date for d in daily_counts if d.date != "unknown"]
    first_session_date = sorted_days[0] if sorted_days else None
    latest_session_date = sorted_days[-1] if sorted_days else None

    return StudioClassDetailStatsResponse(
        label=clean_label,
        total_sessions=total_sessions,
        validated_sessions=validated_sessions,
        pending_sessions=pending_sessions,
        first_session_date=first_session_date,
        latest_session_date=latest_session_date,
        duration_metrics=duration_metrics,
        ml_metrics=ml_metrics,
        daily_counts=daily_counts,
    )


def compute_classes_summary(
    db: Session,
    user: User,
) -> StudioClassesSummaryResponse:
    """Compute consolidated cross-class overview including confusion matrix and macro metrics."""
    import numpy as np

    query = db.query(
        StudioSession.label,
        StudioSession.is_validated,
        StudioSession.duration_sec,
        StudioSession.created_at,
    )
    if not user.is_admin:
        query = query.filter(StudioSession.user_id == user.id)

    sessions = query.order_by(StudioSession.created_at.asc()).all()

    class_metrics_map: dict[str, dict[str, Any]] = {}
    macro_metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    confusion_matrix_obj = None
    try:
        from app.core.model_metrics import load_champion_model_metrics

        metrics_dict = load_champion_model_metrics()
        class_metrics_map = metrics_dict.get("class_metrics", {})
        macro_metrics["precision"] = float(
            metrics_dict.get("precision_macro", metrics_dict.get("macro_precision", 0.0))
        )
        macro_metrics["recall"] = float(
            metrics_dict.get("recall_macro", metrics_dict.get("macro_recall", 0.0))
        )
        macro_metrics["f1"] = float(metrics_dict.get("f1_macro", metrics_dict.get("macro_f1", 0.0)))
        raw_cm = metrics_dict.get("confusion_matrix")
        if raw_cm and isinstance(raw_cm, dict) and "labels" in raw_cm and "matrix" in raw_cm:
            confusion_matrix_obj = StudioConfusionMatrix(
                labels=[str(lbl) for lbl in raw_cm["labels"]],
                matrix=[[float(cell) for cell in row] for row in raw_cm["matrix"]],
            )
    except Exception:
        pass

    sessions_by_label: dict[str, list[Any]] = {}
    daily_map: dict[str, dict[str, int]] = {}
    for s in sessions:
        lbl = (s.label or "unknown").strip()
        if lbl not in sessions_by_label:
            sessions_by_label[lbl] = []
        sessions_by_label[lbl].append(s)

        d_str = s.created_at.strftime("%Y-%m-%d") if s.created_at else "unknown"
        if d_str not in daily_map:
            daily_map[d_str] = {"total": 0, "validated": 0, "pending": 0}
        daily_map[d_str]["total"] += 1
        if bool(s.is_validated):
            daily_map[d_str]["validated"] += 1
        else:
            daily_map[d_str]["pending"] += 1

    daily_counts = [
        StudioClassDailyCount(
            date=d_key,
            count=d_val["total"],
            validated_count=d_val["validated"],
            pending_count=d_val["pending"],
        )
        for d_key, d_val in sorted(daily_map.items())
    ]

    all_labels = (
        set(edge_ai_labels_sorted()) | set(sessions_by_label.keys()) | set(class_metrics_map.keys())
    )
    sorted_labels = sorted(all_labels)

    items: list[StudioClassSummaryItem] = []
    total_duration_sec = 0.0
    total_sessions_count = len(sessions)
    validated_sessions_count = sum(1 for s in sessions if bool(s.is_validated))
    pending_sessions_count = total_sessions_count - validated_sessions_count

    for lbl in sorted_labels:
        sess_list = sessions_by_label.get(lbl, [])
        c_total = len(sess_list)
        c_validated = sum(1 for s in sess_list if bool(s.is_validated))
        c_pending = c_total - c_validated

        c_durations = [
            float(s.duration_sec)
            for s in sess_list
            if s.duration_sec is not None and s.duration_sec > 0
        ]
        c_tot_dur = round(sum(c_durations), 2)
        total_duration_sec += c_tot_dur
        c_median_dur = round(float(np.median(c_durations)), 2) if c_durations else 0.0

        first_date: str | None = None
        latest_date: str | None = None
        dates = [s.created_at.strftime("%Y-%m-%d") for s in sess_list if s.created_at]
        if dates:
            s_dates = sorted(dates)
            first_date = s_dates[0]
            latest_date = s_dates[-1]

        cm = class_metrics_map.get(lbl, {})
        precision = round(float(cm.get("precision", 0.0)), 4)
        recall = round(float(cm.get("recall", 0.0)), 4)
        f1_score = round(float(cm.get("f1_score", 0.0)), 4)
        support_windows = int(cm.get("support_windows", 0))

        items.append(
            StudioClassSummaryItem(
                label=lbl,
                total_sessions=c_total,
                validated_sessions=c_validated,
                pending_sessions=c_pending,
                total_duration_sec=c_tot_dur,
                median_duration_sec=c_median_dur,
                first_session_date=first_date,
                latest_session_date=latest_date,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                support_windows=support_windows,
            )
        )

    return StudioClassesSummaryResponse(
        total_classes=len(items),
        total_sessions=total_sessions_count,
        validated_sessions=validated_sessions_count,
        pending_sessions=pending_sessions_count,
        total_duration_sec=round(total_duration_sec, 2),
        macro_precision=round(macro_metrics["precision"], 4),
        macro_recall=round(macro_metrics["recall"], 4),
        macro_f1=round(macro_metrics["f1"], 4),
        daily_counts=daily_counts,
        classes=items,
        confusion_matrix=confusion_matrix_obj,
    )


def query_studio_authors(db: Session, user: User) -> list[StudioAuthorSummary]:
    """List authors who have recorded studio sessions with GDPR pseudonymization for third-party authors."""
    if user.role == UserRole.admin:
        users = (
            db.query(User.id, User.email, User.name, User.uuid, User.pseudonym)
            .join(StudioSession, StudioSession.user_id == User.id)
            .distinct()
            .order_by(User.id)
            .all()
        )
        authors: list[StudioAuthorSummary] = []
        for u in users:
            is_own = u.id == user.id
            pseudo = u.pseudonym or get_subject_pseudonym(str(u.uuid) if u.uuid else u.id)
            if is_own:
                authors.append(
                    StudioAuthorSummary(
                        author_uuid=u.uuid,
                        author_pseudonym=pseudo,
                        email=u.email,
                        name=u.name,
                        subject_pseudonym=pseudo,
                        is_pseudonymized=False,
                    )
                )
            else:
                authors.append(
                    StudioAuthorSummary(
                        author_uuid=u.uuid,
                        author_pseudonym=pseudo,
                        email=f"{pseudo.lower()}@pseudonym.healthkicks.local",
                        name=f"Patient {pseudo}",
                        subject_pseudonym=pseudo,
                        is_pseudonymized=True,
                    )
                )
        # Include distinct anonymized cohorts where user_id is None
        anon_sessions = (
            db.query(StudioSession.author_uuid)
            .filter(StudioSession.user_id.is_(None), StudioSession.author_uuid.isnot(None))
            .distinct()
            .all()
        )
        for (a_uuid,) in anon_sessions:
            if a_uuid:
                short_cohort = str(a_uuid)[:8].upper()
                authors.append(
                    StudioAuthorSummary(
                        author_uuid=a_uuid,
                        author_pseudonym=f"SUBJ-{short_cohort}",
                        email=f"subj-{short_cohort.lower()}@pseudonym.healthkicks.local",
                        name=f"Contributeur #{short_cohort}",
                        subject_pseudonym=f"SUBJ-{short_cohort}",
                        is_pseudonymized=True,
                    )
                )

        return authors

    own_pseudo = user.pseudonym or get_subject_pseudonym(str(user.uuid) if user.uuid else user.id)
    return [
        StudioAuthorSummary(
            author_uuid=user.uuid,
            author_pseudonym=own_pseudo,
            email=user.email,
            name=user.name,
            subject_pseudonym=own_pseudo,
            is_pseudonymized=False,
        )
    ]
