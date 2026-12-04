"""Pydantic response serializers and GDPR pseudonymization helpers for fall alerts."""

from __future__ import annotations

from app.api.v1.utils import build_google_maps_url
from app.core.pseudonymization import get_subject_pseudonym, mask_email
from app.db.models import FallAlert, FallAlertNotification, FallAlertNotificationStatus, User
from app.schemas.fall_alert import (
    FallAlertAckInfoResponse,
    FallAlertAcknowledgedBy,
    FallAlertAckResultResponse,
    FallAlertDetail,
    FallAlertLocationResponse,
    FallAlertNotificationResponse,
    FallAlertSummary,
)
from app.services.email_service import FALL_TYPE_LABELS_FR, format_paris_datetime
from app.services.fall_alert_tokens import _mask_last_name, _mask_phone


def to_fall_alert_summary(alert: FallAlert, current_user: User) -> FallAlertSummary:
    """Serialize a FallAlert ORM instance to FallAlertSummary with GDPR pseudonymization for third-party records."""
    is_own = alert.user_id == current_user.id
    pseudo = (
        getattr(alert.user, "pseudonym", None)
        if alert.user and getattr(alert.user, "pseudonym", None)
        else get_subject_pseudonym(alert.user_id)
    )
    user_display_name = f"Patient {pseudo}"
    is_pseudo = not is_own
    user_uuid = getattr(alert.user, "uuid", None) if alert.user else None
    alert_uuid = getattr(alert, "uuid", None)

    notifications = alert.notifications or []

    ack_by: FallAlertAcknowledgedBy | None = None
    if alert.acknowledged_by_first_name:
        ack_last = (
            (alert.acknowledged_by_last_name or "")
            if is_own
            else _mask_last_name(alert.acknowledged_by_last_name)
        )
        ack_rank: int | None = None
        for n in notifications:
            if n.status == FallAlertNotificationStatus.ACKNOWLEDGED.value:
                ack_rank = n.rank
                break
        if ack_rank is None and alert.acknowledged_by_contact_id:
            for n in notifications:
                if n.contact_id == alert.acknowledged_by_contact_id:
                    ack_rank = n.rank
                    break
        ack_by = FallAlertAcknowledgedBy(
            first_name=alert.acknowledged_by_first_name,
            last_name=ack_last,
            rank=ack_rank,
        )
    notified_count = len(
        {
            n.rank
            for n in notifications
            if n.status
            in (
                FallAlertNotificationStatus.SENT.value,
                FallAlertNotificationStatus.PENDING_SMS.value,
                FallAlertNotificationStatus.ACKNOWLEDGED.value,
            )
        }
    )

    loc: FallAlertLocationResponse | None = None
    if alert.lat is not None and alert.lon is not None:
        loc = FallAlertLocationResponse(
            lat=alert.lat,
            lon=alert.lon,
            accuracy_m=alert.accuracy_m,
            captured_at=alert.location_captured_at_utc,
        )

    return FallAlertSummary(
        id=alert.id,
        uuid=alert_uuid,
        event_id=alert.event_id,
        user_id=alert.user_id,
        user_uuid=user_uuid,
        user_pseudonym=pseudo,
        user_display_name=user_display_name,
        subject_pseudonym=str(pseudo or ""),
        is_pseudonymized=is_pseudo,
        device_id=alert.device_id,
        event_type=alert.event_type,
        confidence=alert.confidence_score,
        state=alert.state,
        cancel_reason=alert.cancel_reason,
        delivery=alert.delivery,
        has_location=(alert.lat is not None and alert.lon is not None),
        location=loc,
        detected_at=alert.detected_at_utc,
        escalation_started_at=alert.escalation_started_at_utc,
        closed_at=alert.closed_at_utc,
        acknowledged_by=ack_by,
        notified_contacts_count=notified_count,
    )


def to_fall_alert_detail(alert: FallAlert, current_user: User) -> FallAlertDetail:
    """Serialize a FallAlert ORM instance to FallAlertDetail with notifications and GPS coordinates."""
    summary = to_fall_alert_summary(alert, current_user)
    is_own = alert.user_id == current_user.id

    notif_items: list[FallAlertNotificationResponse] = []
    for n in alert.notifications or []:
        if is_own:
            c_last = n.contact_last_name
            c_email = n.contact_email
            c_phone = n.contact_phone
        else:
            c_last = _mask_last_name(n.contact_last_name)
            c_email = mask_email(n.contact_email) or "***"
            c_phone = _mask_phone(n.contact_phone)

        channel_val = "sms" if getattr(n, "channel", "email") == "sms" else "email"
        notif_items.append(
            FallAlertNotificationResponse(
                id=n.id,
                rank=n.rank,
                channel=channel_val,  # type: ignore[arg-type]
                contact_first_name=n.contact_first_name,
                contact_last_name=c_last,
                contact_email=c_email,
                contact_phone=c_phone,
                status=n.status,
                sent_at=n.sent_at_utc,
                acknowledged_at=n.acknowledged_at_utc,
                error_message=n.error_message,
            )
        )

    return FallAlertDetail(
        **summary.model_dump(),
        notifications=notif_items,
    )


def to_fall_alert_ack_info(
    alert: FallAlert, notif: FallAlertNotification
) -> FallAlertAckInfoResponse:
    """Format safe read-only acknowledgment payload for web UI."""
    patient_name = (
        (alert.user.name if alert.user and alert.user.name else None)
        or (alert.user.email if alert.user else None)
        or f"Patient #{alert.user_id}"
    )
    contact_name = f"{notif.contact_first_name} {notif.contact_last_name}".strip()
    paris_dt = format_paris_datetime(alert.detected_at_utc)
    fall_label = FALL_TYPE_LABELS_FR.get(alert.event_type, alert.event_type)
    confidence_pct = int(round(alert.confidence_score * 100))
    maps_url = build_google_maps_url(alert.lat, alert.lon)
    ack_person = (
        f"{alert.acknowledged_by_first_name or ''} {alert.acknowledged_by_last_name or ''}".strip()
        if (alert.acknowledged_by_first_name or alert.acknowledged_by_last_name)
        else None
    )
    return FallAlertAckInfoResponse(
        alert_id=alert.id,
        patient_name=patient_name,
        contact_name=contact_name,
        detected_at=alert.detected_at_utc,
        detected_at_paris=paris_dt,
        event_type=alert.event_type,
        event_type_label=fall_label,
        confidence_pct=confidence_pct,
        state=alert.state,
        lat=alert.lat,
        lon=alert.lon,
        accuracy_m=alert.accuracy_m,
        maps_url=maps_url,
        already_acknowledged_by=ack_person,
        cancel_reason=alert.cancel_reason,
    )


def to_fall_alert_ack_result(
    alert: FallAlert, notif: FallAlertNotification
) -> FallAlertAckResultResponse:
    """Format JSON response confirming acknowledgment of a fall alert."""
    ack_name = (
        f"{alert.acknowledged_by_first_name or notif.contact_first_name or ''} "
        f"{alert.acknowledged_by_last_name or notif.contact_last_name or ''}"
    ).strip()
    return FallAlertAckResultResponse(
        status="ok",
        state=alert.state,
        alert_id=alert.id,
        acknowledged_by=ack_name,
        message=f"Prise en charge enregistrée avec succès par {ack_name}.",
    )
