"""REST endpoints for emergency contacts CRUD, fall alert history, and public acknowledgment."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session, joinedload, selectinload

from app.api.deps import CurrentUser
from app.core.rate_limit import rate_limit, rate_limiter
from app.db.database import get_db
from app.db.models import FallAlert, User, UserRole
from app.schemas.audit import AuditAction, AuditResource
from app.schemas.fall_alert import (
    AlertContactCreate,
    AlertContactResponse,
    AlertContactsOrderPayload,
    AlertContactTestEmailResponse,
    AlertContactUpdate,
    FallAlertAckInfoResponse,
    FallAlertAckPayload,
    FallAlertAckResultResponse,
    FallAlertDetail,
    FallAlertIngestResponse,
    FallAlertSmsStatusRequest,
    PaginatedFallAlertsResponse,
)
from app.services import audit_service
from app.services.aws_iot_service import AWSIoTPublishService
from app.services.email_service import SmtpEmailChannel
from app.services.fall_alert_service import (
    AckTokenError,
    acknowledge_fall_alert,
    create_alert_contact,
    delete_alert_contact,
    get_alert_and_notification_for_token,
    list_alert_contacts,
    query_fall_alerts,
    reorder_alert_contacts,
    send_test_email_to_contact,
    to_fall_alert_ack_info,
    to_fall_alert_ack_result,
    to_fall_alert_detail,
    update_alert_contact,
    update_sms_notification_status,
)

logger = logging.getLogger("healthkicks.api.fall_alerts")


def create_fall_alerts_router(
    publisher: AWSIoTPublishService | None = None,
    email_channel: SmtpEmailChannel | None = None,
) -> APIRouter:
    """Create the router for emergency contacts CRUD, fall alert history, and public ACK pages."""
    router = APIRouter(prefix="/api/v1", tags=["Fall Alerts"])

    # ------------------------------------------------------------------
    # B. Emergency Contacts CRUD (/api/v1/users/me/alert-contacts)
    # ------------------------------------------------------------------

    @router.get(
        "/users/me/alert-contacts",
        response_model=list[AlertContactResponse],
    )
    def get_my_alert_contacts(
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> list[AlertContactResponse]:
        """List emergency contacts for the authenticated user ordered by priority."""
        return list_alert_contacts(db=db, user_id=user.id)

    @router.post(
        "/users/me/alert-contacts",
        response_model=AlertContactResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def add_my_alert_contact(
        payload: AlertContactCreate,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> AlertContactResponse:
        """Add a new emergency contact at the lowest priority slot (max 5)."""
        return create_alert_contact(db=db, user_id=user.id, payload=payload)

    @router.put(
        "/users/me/alert-contacts/order",
        response_model=list[AlertContactResponse],
    )
    def reorder_my_alert_contacts(
        payload: AlertContactsOrderPayload,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> list[AlertContactResponse]:
        """Reorder emergency contacts priorities (1..N)."""
        return reorder_alert_contacts(db=db, user_id=user.id, payload=payload)

    @router.patch(
        "/users/me/alert-contacts/{contact_identifier}",
        response_model=AlertContactResponse,
    )
    def patch_my_alert_contact(
        contact_identifier: str,
        payload: AlertContactUpdate,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> AlertContactResponse:
        """Update first_name, last_name, email, or phone of an emergency contact (by int ID or UUID)."""
        return update_alert_contact(
            db=db,
            user_id=user.id,
            contact_id=contact_identifier,
            payload=payload,
        )

    @router.delete(
        "/users/me/alert-contacts/{contact_identifier}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def remove_my_alert_contact(
        contact_identifier: str,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> Response:
        """Delete an emergency contact and re-compact remaining priorities (by int ID or UUID)."""
        delete_alert_contact(db=db, user_id=user.id, contact_id=contact_identifier)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post(
        "/users/me/alert-contacts/{contact_identifier}/test-email",
        response_model=AlertContactTestEmailResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def send_my_alert_contact_test_email(
        contact_identifier: str,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> AlertContactTestEmailResponse:
        """Send a verification email (and optional test SMS) to an emergency contact (by int ID or UUID)."""
        rl_key = f"alert_contact_test_email:user:{user.id}"
        allowed, retry_after = rate_limiter.is_allowed(
            rl_key, max_requests=3, window_seconds=3600.0
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Maximum of 3 test emails per hour reached. Please retry after {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        return send_test_email_to_contact(
            db=db,
            user=user,
            contact_id=contact_identifier,
            email_channel=email_channel,
            iot_publisher=publisher,
        )

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # D. Public Acknowledgment Endpoints (/api/v1/fall-alerts/ack)
    # Must be registered BEFORE /fall-alerts/{alert_id}
    # ------------------------------------------------------------------

    @router.get(
        "/fall-alerts/ack/info",
        response_model=FallAlertAckInfoResponse,
        dependencies=[Depends(rate_limit("fall_alert_ack_info", max_requests=30, window_seconds=60.0))],
    )
    def get_fall_alert_ack_info(
        token: str = Query(default=""),
        db: Session = Depends(get_db),
    ) -> FallAlertAckInfoResponse:
        """Safe read-only information endpoint consumed by the frontend acknowledgment page."""
        try:
            alert, notif = get_alert_and_notification_for_token(db, token)
        except AckTokenError as err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=err.message,
            )

        return to_fall_alert_ack_info(alert, notif)

    @router.post(
        "/fall-alerts/ack",
        response_model=FallAlertAckResultResponse,
        dependencies=[Depends(rate_limit("fall_alert_ack_confirm", max_requests=15, window_seconds=60.0))],
    )
    def confirm_fall_alert_ack(
        payload: FallAlertAckPayload,
        db: Session = Depends(get_db),
    ) -> FallAlertAckResultResponse:
        """Confirm acknowledgment of a fall alert via JSON payload."""
        try:
            alert, notif, _transitioned = acknowledge_fall_alert(
                db=db,
                token=payload.token,
                iot_publisher=publisher,
            )
        except AckTokenError as err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=err.message,
            )

        return to_fall_alert_ack_result(alert, notif)

    # C. Fall Alert History (/api/v1/fall-alerts)
    # ------------------------------------------------------------------

    @router.post(
        "/fall-alerts/sms-status",
        response_model=FallAlertIngestResponse,
        summary="Report native SMS delivery status from mobile gateway",
    )
    def report_sms_status(
        payload: FallAlertSmsStatusRequest,
        user: CurrentUser,
        db: Session = Depends(get_db),
    ) -> FallAlertIngestResponse:
        """Report execution status of SMS relay directly from authenticated mobile client."""
        return update_sms_notification_status(
            db=db,
            user_id=user.id,
            payload=payload,
            iot_publisher=publisher,
        )

    @router.get(
        "/fall-alerts",
        response_model=PaginatedFallAlertsResponse,
    )
    def list_fall_alerts(
        user: CurrentUser,
        page: int = Query(
            default=1,
            ge=1,
            deprecated=True,
            description="Page number (deprecated in favor of keyset cursor)",
        ),
        page_size: int = Query(default=20, ge=1, le=100),
        cursor: str | None = Query(
            default=None,
            description="Opaque cursor (detected_at_utc|id) for keyset pagination",
        ),
        state: str | None = Query(
            default=None,
            description="Single state, comma-separated states (e.g. ACKNOWLEDGED,EXHAUSTED), or 'all'",
        ),
        start_date: datetime | None = Query(default=None),
        end_date: datetime | None = Query(default=None),
        user_id: str | None = Query(
            default=None,
            description="Filter by numeric user_id or subject pseudonym (deprecated in favor of pseudonym)",
            deprecated=True,
        ),
        pseudonym: str | None = Query(
            default=None,
            description="Filter by subject pseudonym SUBJ-XXXXXXXX (admin only)",
        ),
        db: Session = Depends(get_db),
        request: Request = None,  # type: ignore[assignment]
        response: Response = None,  # type: ignore[assignment]
    ) -> PaginatedFallAlertsResponse:
        """List fall alerts with pagination, state/date filtering, RBAC isolation, and GDPR pseudonymization."""
        raw_end = request.query_params.get("end_date") if request is not None else None
        res = query_fall_alerts(
            db=db,
            user=user,
            page=page,
            page_size=page_size,
            cursor=cursor,
            state=state,
            start_date=start_date,
            end_date=end_date,
            raw_end=raw_end,
            user_id=user_id,
            pseudonym=pseudonym,
        )
        if response is not None and res.next_cursor:
            response.headers["X-Next-Cursor"] = res.next_cursor
        if user.role == UserRole.admin and pseudonym:
            # Audit admin querying specific patient fall alert history
            patient = db.query(User).filter(User.pseudonym == pseudonym).first()
            if patient:
                audit_service.record_access_log(
                    db=db,
                    actor=user,
                    patient=patient,
                    action=AuditAction.READ,
                    resource=AuditResource.fall_alerts,
                    request=request,
                )
        return res

    @router.get(
        "/fall-alerts/{alert_identifier}",
        response_model=FallAlertDetail,
    )
    def get_fall_alert_detail(
        alert_identifier: str,
        user: CurrentUser,
        request: Request,
        db: Session = Depends(get_db),
    ) -> FallAlertDetail:
        """Retrieve full details and notification log for a single fall alert (by int ID or UUID)."""
        alert: FallAlert | None = None
        raw = alert_identifier.strip()
        try:
            parsed_uuid = uuid.UUID(raw)
            alert = (
                db.query(FallAlert)
                .options(
                    selectinload(FallAlert.notifications),
                    joinedload(FallAlert.user),
                )
                .filter(FallAlert.uuid == parsed_uuid)
                .one_or_none()
            )
        except ValueError:
            pass

        if alert is None and raw.isdigit():
            alert = (
                db.query(FallAlert)
                .options(
                    selectinload(FallAlert.notifications),
                    joinedload(FallAlert.user),
                )
                .filter(FallAlert.id == int(raw))
                .one_or_none()
            )

        if alert is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Fall alert not found",
            )
        if user.role != UserRole.admin and alert.user_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Fall alert not found",
            )

        if user.id != alert.user_id:
            patient = db.query(User).filter(User.id == alert.user_id).first()
            if patient:
                audit_service.record_access_log(
                    db=db,
                    actor=user,
                    patient=patient,
                    action=AuditAction.READ,
                    resource=AuditResource.fall_alerts,
                    resource_id=str(alert.uuid),
                    request=request,
                )

        return to_fall_alert_detail(alert, user)

    return router
