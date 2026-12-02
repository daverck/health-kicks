"""Business logic and state machine for fall alerting, emergency contacts, SMTP email, and mobile SMS escalation."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException, status
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session, joinedload, selectinload

from app.api.v1.utils import (
    decode_cursor,
    encode_cursor,
    validate_and_normalize_date_range,
)
from app.core.config import Settings, get_settings
from app.db.models import (
    FallAlert,
    FallAlertAction,
    FallAlertCancelReason,
    FallAlertDelivery,
    FallAlertNotification,
    FallAlertNotificationStatus,
    FallAlertState,
    User,
    UserRole,
)
from app.schemas.fall_alert import (
    FallAlertIngestPayload,
    FallAlertIngestResponse,
    FallAlertSmsStatusRequest,
    PaginatedFallAlertsResponse,
)
from app.services.aws_iot_service import AWSIoTPublishService
from app.services.email_service import SmtpEmailChannel
from app.services.fall_alert_contacts import (
    create_alert_contact,
    delete_alert_contact,
    get_user_contact,
    list_alert_contacts,
    reorder_alert_contacts,
    send_test_email_to_contact,
    update_alert_contact,
)
from app.services.fall_alert_resolution import (
    _apply_location_to_alert,
    _publish_status_safe,
    build_downlink_status_payload,
    resolve_user_for_ingest,
)
from app.services.fall_alert_serializers import (
    to_fall_alert_ack_info,
    to_fall_alert_ack_result,
    to_fall_alert_detail,
    to_fall_alert_summary,
)
from app.services.fall_alert_tokens import (
    ACK_TOKEN_SALT,
    AckTokenError,
    _ensure_utc,
    build_ack_url,
    generate_ack_token,
    verify_ack_token,
)
from app.services.fall_alert_workflow import (
    ACTIVE_ALERT_STATES,
    acknowledge_fall_alert,
    get_alert_and_notification_for_token,
    process_due_fall_alerts,
    start_or_advance_escalation,
)

__all__ = [
    "ACK_TOKEN_SALT",
    "ACTIVE_ALERT_STATES",
    "AckTokenError",
    "acknowledge_fall_alert",
    "build_ack_url",
    "build_downlink_status_payload",
    "create_alert_contact",
    "delete_alert_contact",
    "generate_ack_token",
    "get_alert_and_notification_for_token",
    "get_user_contact",
    "ingest_fall_alert_event",
    "list_alert_contacts",
    "process_due_fall_alerts",
    "reorder_alert_contacts",
    "resolve_user_for_ingest",
    "send_test_email_to_contact",
    "to_fall_alert_ack_info",
    "to_fall_alert_ack_result",
    "to_fall_alert_detail",
    "to_fall_alert_summary",
    "update_alert_contact",
    "update_sms_notification_status",
    "verify_ack_token",
]

logger = logging.getLogger("healthkicks.fall_alert")


def _handle_detected_action(
    db: Session,
    user: User,
    payload: FallAlertIngestPayload,
    *,
    cfg: Settings,
    now: datetime,
    iot_publisher: AWSIoTPublishService | None,
) -> FallAlertIngestResponse:
    """Handle an incoming DETECTED fall alert with idempotency and replay suppression."""
    existing_by_event = (
        db.query(FallAlert).filter(FallAlert.event_id == payload.event_id).one_or_none()
    )
    if existing_by_event is not None:
        return FallAlertIngestResponse(
            status="ok",
            alert_id=existing_by_event.id,
            event_id=existing_by_event.event_id,
            state=existing_by_event.state,
            duplicate=True,
        )

    active_alert = (
        db.query(FallAlert)
        .filter(
            FallAlert.user_id == user.id,
            FallAlert.state.in_(ACTIVE_ALERT_STATES),
        )
        .order_by(FallAlert.id.desc())
        .first()
    )
    if active_alert is not None:
        if payload.location is not None and active_alert.lat is None:
            _apply_location_to_alert(active_alert, payload.location)
            active_alert.updated_at_utc = now
            db.commit()
            db.refresh(active_alert)
        return FallAlertIngestResponse(
            status="ok",
            alert_id=active_alert.id,
            event_id=active_alert.event_id,
            state=active_alert.state,
            duplicate=True,
        )

    assert payload.detected_at is not None
    assert payload.device_id is not None
    assert payload.event_type is not None
    assert payload.confidence is not None
    assert payload.delivery is not None

    detected_dt = datetime.fromtimestamp(payload.detected_at / 1000.0, tz=UTC)
    delay_sec = (now - detected_dt).total_seconds()
    is_suppressed = (
        payload.delivery == FallAlertDelivery.replayed
        or delay_sec > cfg.fall_alert_replay_threshold_sec
    )

    alert = FallAlert(
        event_id=payload.event_id,
        user_id=user.id,
        device_id=payload.device_id,
        event_type=payload.event_type,
        confidence_score=payload.confidence,
        delivery=payload.delivery.value,
        state=(
            FallAlertState.SUPPRESSED.value if is_suppressed else FallAlertState.PENDING.value
        ),
        detected_at_utc=detected_dt,
        next_action_at_utc=(
            None if is_suppressed else now + timedelta(seconds=cfg.fall_alert_cancel_window_sec)
        ),
        closed_at_utc=now if is_suppressed else None,
        created_at_utc=now,
        updated_at_utc=now,
    )
    _apply_location_to_alert(alert, payload.location)
    db.add(alert)
    db.commit()
    db.refresh(alert)
    if not is_suppressed:
        _publish_status_safe(db, alert, iot_publisher)
    return FallAlertIngestResponse(
        status="ok",
        alert_id=alert.id,
        event_id=alert.event_id,
        state=alert.state,
        duplicate=False,
    )


def _handle_confirm_action(
    db: Session,
    user: User,
    payload: FallAlertIngestPayload,
    *,
    cfg: Settings,
    now: datetime,
    channel: SmtpEmailChannel,
    iot_publisher: AWSIoTPublishService | None,
) -> FallAlertIngestResponse:
    """Handle an immediate CONFIRM action by advancing a PENDING alert into escalation."""
    alert = (
        db.query(FallAlert)
        .filter(FallAlert.user_id == user.id, FallAlert.event_id == payload.event_id)
        .one_or_none()
    )
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fall alert '{payload.event_id}' not found",
        )
    if payload.location is not None:
        _apply_location_to_alert(alert, payload.location)
        alert.updated_at_utc = now
        db.flush()

    if alert.state == FallAlertState.PENDING.value:
        start_or_advance_escalation(
            db=db,
            alert=alert,
            now_utc=now,
            email_channel=channel,
            iot_publisher=iot_publisher,
            cfg=cfg,
        )
        return FallAlertIngestResponse(
            status="ok",
            alert_id=alert.id,
            event_id=alert.event_id,
            state=alert.state,
            duplicate=False,
        )

    db.commit()
    return FallAlertIngestResponse(
        status="ok",
        alert_id=alert.id,
        event_id=alert.event_id,
        state=alert.state,
        duplicate=True,
    )


def _handle_sms_status_action(
    db: Session,
    user: User,
    payload: FallAlertIngestPayload,
    *,
    now: datetime,
    iot_publisher: AWSIoTPublishService | None,
) -> FallAlertIngestResponse:
    """Handle an SMS_STATUS delivery report from the mobile GSM relay."""
    assert payload.notification_id is not None
    assert payload.sms_status is not None
    notif_query = (
        db.query(FallAlertNotification)
        .join(FallAlert, FallAlertNotification.alert_id == FallAlert.id)
        .filter(FallAlertNotification.id == payload.notification_id)
    )
    if payload.event_id:
        notif = notif_query.filter(
            (FallAlert.user_id == user.id) | (FallAlert.event_id == payload.event_id)
        ).first()
    else:
        notif = notif_query.filter(FallAlert.user_id == user.id).first()

    if notif is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fall alert notification '{payload.notification_id}' not found",
        )
    alert = notif.alert
    if notif.status != FallAlertNotificationStatus.ACKNOWLEDGED.value:
        notif.status = payload.sms_status
        notif.error_message = payload.error_message
        if payload.sent_at:
            try:
                notif.sent_at_utc = datetime.fromtimestamp(payload.sent_at / 1000.0, tz=UTC)
            except Exception:
                notif.sent_at_utc = now
        else:
            notif.sent_at_utc = now
        alert.updated_at_utc = now
        db.commit()
        db.refresh(alert)
        if iot_publisher is not None:
            _publish_status_safe(db, alert, iot_publisher)
    return FallAlertIngestResponse(
        status="ok",
        alert_id=alert.id,
        event_id=alert.event_id,
        state=alert.state,
        duplicate=False,
    )


def _handle_cancel_action(
    db: Session,
    user: User,
    payload: FallAlertIngestPayload,
    *,
    now: datetime,
    iot_publisher: AWSIoTPublishService | None,
) -> FallAlertIngestResponse:
    """Handle a CANCEL action triggered by the user or automatic fall recovery."""
    alert = (
        db.query(FallAlert)
        .filter(FallAlert.user_id == user.id, FallAlert.event_id == payload.event_id)
        .one_or_none()
    )
    if alert is None:
        return FallAlertIngestResponse(
            status="ok",
            alert_id=None,
            event_id=payload.event_id,
            state=FallAlertState.CANCELLED.value,
            duplicate=False,
        )

    if alert.state in ACTIVE_ALERT_STATES:
        reason = (
            payload.cancel_reason.value
            if payload.cancel_reason is not None
            else FallAlertCancelReason.user_cancel.value
        )
        alert.state = FallAlertState.CANCELLED.value
        alert.cancel_reason = reason
        alert.closed_at_utc = now
        alert.next_action_at_utc = None
        alert.updated_at_utc = now
        db.commit()
        db.refresh(alert)
        _publish_status_safe(db, alert, iot_publisher)
        return FallAlertIngestResponse(
            status="ok",
            alert_id=alert.id,
            event_id=alert.event_id,
            state=alert.state,
            duplicate=False,
        )

    return FallAlertIngestResponse(
        status="ok",
        alert_id=alert.id,
        event_id=alert.event_id,
        state=alert.state,
        duplicate=True,
    )


def ingest_fall_alert_event(
    db: Session,
    payload: FallAlertIngestPayload,
    *,
    email_channel: SmtpEmailChannel | None = None,
    iot_publisher: AWSIoTPublishService | None = None,
    config: Settings | None = None,
    now_utc: datetime | None = None,
) -> FallAlertIngestResponse:
    """Process an incoming DETECTED, CONFIRM, CANCEL, or SMS_STATUS fall alert event."""
    cfg = config or get_settings()
    now = _ensure_utc(now_utc) or datetime.now(UTC)
    channel = email_channel or SmtpEmailChannel(config=cfg)
    user = resolve_user_for_ingest(db, payload.user_id)

    if payload.action == FallAlertAction.DETECTED:
        return _handle_detected_action(
            db, user, payload, cfg=cfg, now=now, iot_publisher=iot_publisher
        )
    if payload.action == FallAlertAction.CONFIRM:
        return _handle_confirm_action(
            db, user, payload, cfg=cfg, now=now, channel=channel, iot_publisher=iot_publisher
        )
    if payload.action == FallAlertAction.SMS_STATUS:
        return _handle_sms_status_action(db, user, payload, now=now, iot_publisher=iot_publisher)
    return _handle_cancel_action(db, user, payload, now=now, iot_publisher=iot_publisher)


# --- Serialization & GDPR Pseudonymization ---


def update_sms_notification_status(
    db: Session,
    user_id: int,
    payload: FallAlertSmsStatusRequest,
    *,
    now_utc: datetime | None = None,
    iot_publisher: AWSIoTPublishService | None = None,
) -> FallAlertIngestResponse:
    """Update status of a fall alert notification from authenticated mobile user."""
    now = _ensure_utc(now_utc) or datetime.now(UTC)
    notif = (
        db.query(FallAlertNotification)
        .join(FallAlert, FallAlertNotification.alert_id == FallAlert.id)
        .filter(
            FallAlertNotification.id == payload.notification_id,
            FallAlert.user_id == user_id,
        )
        .one_or_none()
    )
    if notif is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fall alert notification '{payload.notification_id}' not found",
        )
    alert = notif.alert
    if notif.status != FallAlertNotificationStatus.ACKNOWLEDGED.value:
        notif.status = payload.sms_status
        notif.error_message = payload.error_message
        if payload.sent_at:
            try:
                notif.sent_at_utc = datetime.fromtimestamp(payload.sent_at / 1000.0, tz=UTC)
            except Exception:
                notif.sent_at_utc = now
        else:
            notif.sent_at_utc = now
        alert.updated_at_utc = now
        db.commit()
        db.refresh(alert)
        if iot_publisher is not None:
            _publish_status_safe(db, alert, iot_publisher)
    return FallAlertIngestResponse(
        status="ok",
        alert_id=alert.id,
        event_id=alert.event_id,
        state=alert.state,
        duplicate=False,
    )


def query_fall_alerts(
    db: Session,
    user: User,
    page: int = 1,
    page_size: int = 20,
    cursor: str | None = None,
    state: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    raw_end: str | None = None,
    user_id: str | None = None,
    pseudonym: str | None = None,
) -> PaginatedFallAlertsResponse:
    """List fall alerts with pagination, state/date filtering, RBAC isolation, and GDPR pseudonymization."""
    norm_start, norm_end = validate_and_normalize_date_range(start_date, end_date, raw_end)

    query = db.query(FallAlert)

    if user.role != UserRole.admin:
        query = query.filter(FallAlert.user_id == user.id)
    else:
        filter_pseudonym = pseudonym or (user_id if user_id and not user_id.strip().isdigit() else None)
        if filter_pseudonym is not None:
            val = filter_pseudonym.strip()
            if val:
                query = query.join(User, FallAlert.user_id == User.id).filter(
                    User.pseudonym.ilike(f"%{val}%")
                )
        elif user_id is not None:
            val = user_id.strip()
            if val and val.isdigit():
                query = query.filter(FallAlert.user_id == int(val))

    if state is not None and isinstance(state, str):
        raw_states = [s.strip().upper() for s in state.split(",") if s.strip()]
        if raw_states and not any(s == "ALL" for s in raw_states):
            query = query.filter(FallAlert.state.in_(raw_states))

    if norm_start is not None:
        query = query.filter(FallAlert.detected_at_utc >= norm_start)
    if norm_end is not None:
        query = query.filter(FallAlert.detected_at_utc <= norm_end)

    next_cursor: str | None = None
    if cursor is not None:
        decoded = decode_cursor(cursor)
        if decoded is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid pagination cursor format",
            )
        cur_ts, cur_id_str = decoded
        try:
            cur_id = int(cur_id_str)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid pagination cursor format",
            )
        query = query.filter(
            or_(
                FallAlert.detected_at_utc < cur_ts,
                and_(
                    FallAlert.detected_at_utc == cur_ts,
                    FallAlert.id < cur_id,
                ),
            )
        )
        total = None
    else:
        total = query.count()

    ordered_query = (
        query.options(
            selectinload(FallAlert.notifications),
            joinedload(FallAlert.user),
        )
        .order_by(FallAlert.detected_at_utc.desc(), FallAlert.id.desc())
    )

    if cursor is None and page > 1:
        ordered_query = ordered_query.offset((page - 1) * page_size)

    alerts_plus_one = ordered_query.limit(page_size + 1).all()
    if len(alerts_plus_one) > page_size:
        alerts = alerts_plus_one[:page_size]
        next_cursor = encode_cursor(alerts[-1].detected_at_utc, alerts[-1].id)
    else:
        alerts = alerts_plus_one
        next_cursor = None

    items = [to_fall_alert_summary(a, user) for a in alerts]
    return PaginatedFallAlertsResponse(
        items=items,
        total=total,
        page=page if cursor is None else None,
        page_size=page_size,
        next_cursor=next_cursor,
    )

