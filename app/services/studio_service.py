"""Studio session CRUD, authorization, and cursor pagination service."""

import base64
import logging
from datetime import datetime
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException, status
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session, joinedload

from app.core.edge_ai import EDGE_AI_LABELS
from app.core.pseudonymization import get_subject_pseudonym
from app.db.models import StudioSession, User, UserRole
from app.schemas.studio import (
    PaginatedSessionsResponse,
    StudioSessionSummary,
    StudioSessionTrimPayload,
    StudioSessionUpdatePayload,
)
from app.services.ml_model_registry_service import get_model_detail, query_models_history
from app.services.studio_analytics_service import (
    compute_class_detail_stats,
    compute_classes_summary,
    compute_studio_stats,
    query_studio_authors,
)
from app.services.telemetry_service import TelemetryService, compute_session_epoch_bounds

__all__ = [
    "compute_class_detail_stats",
    "compute_classes_summary",
    "compute_studio_stats",
    "decode_cursor",
    "delete_studio_session",
    "encode_cursor",
    "get_authorized_session",
    "get_model_detail",
    "parse_session_uuid",
    "query_models_history",
    "query_studio_authors",
    "query_studio_sessions",
    "to_session_summary",
    "trim_studio_session",
    "update_studio_session",
]

logger = logging.getLogger(__name__)


def parse_session_uuid(session_id: str | UUID) -> UUID:
    """Safely parse a studio session UUID or raise 404."""
    if isinstance(session_id, UUID):
        return session_id
    try:
        return UUID(str(session_id))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Studio session '{session_id}' not found",
        )


def encode_cursor(created_at: datetime, session_id: UUID) -> str:
    """Encode created_at timestamp and session UUID into an opaque URL-safe base64 cursor."""
    raw = f"{created_at.isoformat()}|{str(session_id)}"
    return base64.urlsafe_b64encode(raw.encode("ascii")).decode("ascii")


def decode_cursor(cursor_str: str) -> tuple[datetime, UUID] | None:
    """Safely decode an opaque cursor into (created_at, session_id) or return None."""
    try:
        raw = base64.urlsafe_b64decode(cursor_str.encode("ascii")).decode("ascii")
        ts_part, id_part = raw.split("|", 1)
        return datetime.fromisoformat(ts_part), UUID(id_part)
    except Exception:
        return None


def query_studio_sessions(
    db: Session,
    user: User,
    *,
    page: int = 1,
    size: int = 20,
    cursor: str | None = None,
    label: str | None = None,
    device_id: str | None = None,
    pseudonym: str | None = None,
    is_validated: bool | None = None,
    is_hitl: bool | None = None,
    classification: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    sample_count_min: int | None = None,
    sample_count_max: int | None = None,
    duration_sec_min: float | None = None,
    duration_sec_max: float | None = None,
) -> PaginatedSessionsResponse:
    """List studio sessions with RBAC, cursor keyset pagination, and multi-value filters."""
    if (
        sample_count_min is not None
        and sample_count_max is not None
        and sample_count_min > sample_count_max
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sample_count_min must be less than or equal to sample_count_max",
        )
    if (
        duration_sec_min is not None
        and duration_sec_max is not None
        and duration_sec_min > duration_sec_max
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="duration_sec_min must be less than or equal to duration_sec_max",
        )

    query = db.query(StudioSession)

    if user.role != UserRole.admin:
        query = query.filter(StudioSession.user_id == user.id)
    elif pseudonym is not None:
        val = pseudonym.strip()
        if val and val.lower() != "all":
            query = query.join(User, StudioSession.user_id == User.id).filter(
                User.pseudonym.ilike(f"%{val}%")
            )

    if label is not None:
        target_labels = [lbl.strip() for lbl in label.split(",") if lbl.strip()]
        if target_labels and not any(lbl.lower() == "all" for lbl in target_labels):
            query = query.filter(StudioSession.label.in_(target_labels))

    if device_id is not None:
        target_devs = [d.strip() for d in device_id.split(",") if d.strip()]
        if target_devs and not any(d.lower() == "all" for d in target_devs):
            query = query.filter(StudioSession.device_id.in_(target_devs))

    if is_validated is not None and isinstance(is_validated, bool):
        query = query.filter(StudioSession.is_validated == is_validated)

    if is_hitl is not None and isinstance(is_hitl, bool):
        query = query.filter(StudioSession.is_hitl == is_hitl)

    if classification is not None and classification.strip().lower() != "all":
        edge_ai_labels = EDGE_AI_LABELS
        if classification.strip().lower() == "edge_ai":
            query = query.filter(StudioSession.label.in_(edge_ai_labels))
        elif classification.strip().lower() == "research":
            query = query.filter(~StudioSession.label.in_(edge_ai_labels))

    if start_date is not None:
        query = query.filter(StudioSession.created_at >= start_date)

    if end_date is not None:
        query = query.filter(StudioSession.created_at <= end_date)

    if sample_count_min is not None:
        query = query.filter(StudioSession.sample_count >= sample_count_min)
    if sample_count_max is not None:
        query = query.filter(StudioSession.sample_count <= sample_count_max)
    if duration_sec_min is not None:
        query = query.filter(StudioSession.duration_sec >= duration_sec_min)
    if duration_sec_max is not None:
        query = query.filter(StudioSession.duration_sec <= duration_sec_max)

    next_cursor: str | None = None

    if cursor is not None:
        decoded = decode_cursor(cursor)
        if decoded is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid pagination cursor format",
            )
        cursor_dt, cursor_id = decoded
        query = query.filter(
            or_(
                StudioSession.created_at < cursor_dt,
                and_(
                    StudioSession.created_at == cursor_dt,
                    StudioSession.uuid < cursor_id,
                ),
            )
        )
        total = None
    else:
        total = query.with_entities(func.count(StudioSession.uuid)).scalar() or 0

    ordered_query = query.options(joinedload(StudioSession.user)).order_by(
        StudioSession.created_at.desc(), StudioSession.uuid.desc()
    )
    if cursor is None and page > 1:
        ordered_query = ordered_query.offset((page - 1) * size)

    sessions_plus_one = ordered_query.limit(size + 1).all()
    if len(sessions_plus_one) > size:
        sessions = sessions_plus_one[:size]
        next_cursor = encode_cursor(sessions[-1].created_at, sessions[-1].uuid)
    else:
        sessions = sessions_plus_one
        next_cursor = None

    items = [
        to_session_summary(s, is_admin=user.is_admin, current_user_id=user.id) for s in sessions
    ]
    return PaginatedSessionsResponse(
        items=items,
        total=total,
        page=page if cursor is None else None,
        size=size,
        next_cursor=next_cursor,
    )


def get_authorized_session(
    db: Session,
    session_id: str | UUID,
    user: User,
) -> StudioSession:
    """Retrieve a studio session ensuring role-based access control.

    - Requires trainer or admin role.
    - Trainers can only access their own sessions.
    - Admins can access all sessions.
    """
    if not user.is_trainer_or_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: access to studio sessions requires trainer or admin privileges",
        )

    sess_uuid = parse_session_uuid(session_id)
    session = (
        db.query(StudioSession)
        .options(joinedload(StudioSession.user))
        .filter(StudioSession.uuid == sess_uuid)
        .one_or_none()
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Studio session '{session_id}' not found",
        )

    if not user.is_admin and session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: cannot access or modify another user's studio session",
        )

    return session


def to_session_summary(
    session: StudioSession,
    is_admin: bool = False,
    current_user_id: int | None = None,
) -> StudioSessionSummary:
    """Serialize a StudioSession ORM model into a StudioSessionSummary schema with GDPR pseudonymization.

    - If the session belongs to the current user (current_user_id == session.user_id):
      PII is preserved, is_pseudonymized is False.
    - If the session belongs to another user (viewed by admin or trainer):
      PII (user_email, author_name) is stripped/pseudonymized, is_pseudonymized is True,
      and subject_pseudonym is deterministically generated (SUBJ-XXXXXXXX).
    - If session.user_id is None (account was deleted):
      The author is blinded and attributed to an anonymized contributor cohort (SUBJ-XXXXXXXX).
    """
    author_name: str | None
    if session.user_id is None:
        short_cohort = str(session.author_uuid)[:8].upper() if session.author_uuid else "ANON"
        author_name = f"Contributeur #{short_cohort}"
        author_pseudonym = f"SUBJ-{short_cohort}"
        subject_pseudonym = f"SUBJ-{short_cohort}"
        author_uuid = session.author_uuid
        user_email = None
        is_pseudo = True
    else:
        is_own = current_user_id is not None and session.user_id == current_user_id
        pseudo = (
            session.user.pseudonym
            if session.user and session.user.pseudonym
            else get_subject_pseudonym(session.user_id)
        )

        if is_own:
            user_email = session.user.email if (is_admin and session.user) else None
            author_name = session.user.name if session.user else None
            is_pseudo = False
        else:
            # Third-party session viewed by trainer or admin: strictly pseudonymize PII
            user_email = None
            author_name = f"Patient {pseudo}"
            is_pseudo = True

        author_uuid = session.author_uuid or (session.user.uuid if session.user else None)
        author_pseudonym = pseudo
        subject_pseudonym = pseudo

    return StudioSessionSummary(
        uuid=session.uuid,
        device_id=session.device_id,
        user_id=session.user_id,
        user_email=user_email,
        author_name=author_name,
        subject_pseudonym=subject_pseudonym,
        author_uuid=author_uuid,
        author_pseudonym=author_pseudonym,
        is_pseudonymized=is_pseudo,
        label=session.label,
        sample_count=session.sample_count or 0,
        duration_sec=session.duration_sec or 5.0,
        is_validated=bool(session.is_validated),
        is_hitl=bool(getattr(session, "is_hitl", False)),
        created_at=session.created_at,
    )


def trim_studio_session(
    db: Session,
    session: StudioSession,
    payload: StudioSessionTrimPayload,
    telemetry_service: TelemetryService,
) -> StudioSession:
    """Trim an unvalidated studio session to a selected time interval in PostgreSQL and DynamoDB."""
    if session.is_validated is True:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Impossible d'écourter une session déjà confirmée/validée",
        )
    end_offset_sec = payload.end_offset_sec or payload.new_duration_sec
    if end_offset_sec is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="An end offset is required",
        )
    if end_offset_sec > session.duration_sec:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Le point de fin doit être inférieur ou égal à la durée actuelle",
        )
    if payload.start_offset_sec == 0 and end_offset_sec >= session.duration_sec:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="L'intervalle sélectionné doit être plus court que la session actuelle",
        )

    start_us, end_us = compute_session_epoch_bounds(session)
    try:
        retained_count = telemetry_service.trim_session_readings(
            device_id=session.device_id,
            session_id=str(session.uuid),
            start_offset_sec=payload.start_offset_sec,
            end_offset_sec=end_offset_sec,
            start_epoch_us=start_us,
            end_epoch_us=end_us,
        )
    except (BotoCoreError, ClientError) as error:
        logger.error(
            "Could not trim readings from DynamoDB for session %s: %s",
            session.uuid,
            error,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to trim studio session readings from telemetry store",
        )

    session.duration_sec = end_offset_sec - payload.start_offset_sec
    session.sample_count = retained_count
    db.commit()
    db.refresh(session)
    return session


def update_studio_session(
    db: Session,
    session: StudioSession,
    payload: StudioSessionUpdatePayload,
    telemetry_service: TelemetryService,
) -> StudioSession:
    """Update session activity label and validation status, propagating label change to DynamoDB."""
    if payload.label is not None:
        start_us, end_us = compute_session_epoch_bounds(session)
        try:
            telemetry_service.update_session_label(
                device_id=session.device_id,
                session_id=str(session.uuid),
                new_label=payload.label,
                start_epoch_us=start_us,
                end_epoch_us=end_us,
            )
        except (BotoCoreError, ClientError) as error:
            logger.error(
                "Could not propagate label update to DynamoDB for session %s: %s",
                session.uuid,
                error,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to propagate studio session label update to telemetry store",
            )
        session.label = payload.label
    if payload.is_validated is not None:
        session.is_validated = payload.is_validated

    db.commit()
    db.refresh(session)
    return session


def delete_studio_session(
    db: Session,
    session: StudioSession,
    telemetry_service: TelemetryService,
) -> None:
    """Purge a studio session from PostgreSQL and delete all raw IMU frames in DynamoDB."""
    start_us, end_us = compute_session_epoch_bounds(session)
    try:
        telemetry_service.delete_session_readings(
            device_id=session.device_id,
            session_id=str(session.uuid),
            start_epoch_us=start_us,
            end_epoch_us=end_us,
        )
    except (BotoCoreError, ClientError) as error:
        logger.error(
            "Could not purge readings from DynamoDB for session %s: %s",
            session.uuid,
            error,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to purge studio session readings from telemetry store",
        )

    db.delete(session)
    db.commit()
