"""Application configuration loaded from YAML and environment overrides."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

if os.getenv("HEALTHKICKS_DISABLE_DOTENV", "").lower() not in {"1", "true", "yes"}:
    load_dotenv()

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings for the Cloud API."""

    aws_iot_endpoint: str = ""
    aws_iot_haptic_command_topic: str = "healthkicks/v1/{device_id}/commands/haptic"
    aws_iot_studio_start_topic: str = "healthkicks/v1/{device_id}/commands/studio/start"
    aws_iot_role_arn: str = ""
    aws_sts_session_duration: int = 3600
    database_url: str = "postgresql+psycopg2://healthkicks:healthkicks@localhost:5432/healthkicks"
    auto_create_tables: bool = True
    aws_region: str = "eu-west-1"
    ingest_token: str = ""
    environment: str = "development"
    # RDS IAM authentication (token regenerated per connection, 15 min expiry)
    use_rds_iam: bool = False
    database_sslmode: str = "require"
    # Google SSO / JWT (Step 1)
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = "http://localhost:4200/auth/google/callback"
    google_mobile_redirect_uri: str = "https://api.healthkicks.eu/api/v1/auth/google/callback"
    jwt_secret: str = "dev-only-insecure-secret-key-32-chars-min!"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    refresh_token_expire_days: int = 7
    public_origins: list[str] | None = None
    device_inactivity_days: int = 30
    migrate_on_start: bool = True
    # Microsoft Entra ID (Azure AD) SSO
    azure_client_id: str = ""
    azure_client_secret: str = ""
    azure_tenant_id: str = "common"
    azure_redirect_uri: str = ""
    azure_mobile_redirect_uri: str = "https://api.healthkicks.eu/api/v1/auth/azure/callback"
    # Frontend application URL for OAuth redirects
    frontend_url: str = "https://app.healthkicks.eu"
    # DynamoDB Telemetry & Distributed State (Studio mode, OAuth tickets, Rate limiting, Idempotency)
    dynamodb_telemetry_table: str = "healthkicks_telemetry"
    dynamodb_telemetry_session_gsi: str = "gsi_session_timestamp"
    dynamodb_oauth_tickets_table: str = "healthkicks_oauth_tickets"
    dynamodb_rate_limits_table: str = "healthkicks_rate_limits"
    dynamodb_idempotency_table: str = "healthkicks_rate_limits"
    idempotency_ttl_seconds: int = 86400
    dynamodb_endpoint_url: str | None = None
    sts_endpoint_url: str | None = None
    # Database pool resilience & configuration
    database_pool_size: int = 5
    database_max_overflow: int = 10
    database_pool_recycle: int = 300
    database_pool_pre_ping: bool = True
    # Logging
    log_level: str = "INFO"
    log_format: str = "auto"
    log_file: str = ""
    log_max_bytes: int = 20_971_520
    log_backup_count: int = 5
    # S3 Firmware distribution
    s3_firmware_bucket: str = "healthkicks-firmware-releases-eu-west-1"
    s3_firmware_key: str = "firmware/esp32s3/latest/firmware.bin"
    s3_presigned_url_expire_seconds: int = 900
    # GDPR Pseudonymization
    pseudonymization_pepper: str = "dev-pseudonymization-pepper-secret-32b"
    # Fall Alerting & SMTP Escalation
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from_name: str = "HealthKicks Alertes"
    public_base_url: str = "https://api.healthkicks.eu"
    fall_alert_ack_secret: str = "dev-fall-alert-ack-secret-32bytes"
    fall_alert_cancel_window_sec: int = 60
    fall_alert_escalation_step_sec: int = 180
    fall_alert_ack_token_ttl_sec: int = 7200
    fall_alert_replay_threshold_sec: int = 120
    fall_alert_max_contacts: int = 5
    fall_alert_worker_interval_sec: int = 5
    # Sentry Error Tracking & Performance Monitoring
    sentry_dsn: str = ""
    sentry_traces_sample_rate: float = 0.2


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, returning an empty mapping when the file is absent."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as config_file:
        values = yaml.safe_load(config_file) or {}
    if not isinstance(values, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return values


def _nested_value(values: dict[str, Any], section: str, key: str, default: Any) -> Any:
    """Read one value from a nested YAML section."""
    section_values = values.get(section, {})
    if not isinstance(section_values, dict):
        raise ValueError(f"Configuration section '{section}' must be a mapping")
    return section_values.get(key, default)


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load YAML settings and apply environment variables as final overrides."""
    path = Path(
        config_path
        or os.getenv("HEALTHKICKS_CONFIG_FILE")
        or DEFAULT_CONFIG_PATH
    ).expanduser().resolve()
    yaml_values = _read_yaml(path)
    defaults = Settings()

    values: dict[str, Any] = {
        "aws_iot_endpoint": _nested_value(
            yaml_values, "aws_iot", "endpoint", defaults.aws_iot_endpoint
        ),
        "aws_iot_haptic_command_topic": _nested_value(
            yaml_values,
            "aws_iot",
            "haptic_command_topic",
            defaults.aws_iot_haptic_command_topic,
        ),
        "aws_iot_studio_start_topic": _nested_value(
            yaml_values,
            "aws_iot",
            "studio_start_topic",
            defaults.aws_iot_studio_start_topic,
        ),
        "aws_iot_role_arn": _nested_value(
            yaml_values, "aws_iot", "role_arn", defaults.aws_iot_role_arn
        ),
        "aws_sts_session_duration": int(
            _nested_value(
                yaml_values, "aws_iot", "session_duration", defaults.aws_sts_session_duration
            )
        ),
        "database_url": yaml_values.get("database_url", defaults.database_url),
        "auto_create_tables": yaml_values.get("auto_create_tables", defaults.auto_create_tables),
        "aws_region": yaml_values.get("aws_region", defaults.aws_region),
        "ingest_token": yaml_values.get("ingest_token", defaults.ingest_token),
        "environment": yaml_values.get("environment", defaults.environment),
        "use_rds_iam": yaml_values.get("use_rds_iam", defaults.use_rds_iam),
        "database_sslmode": yaml_values.get("database_sslmode", defaults.database_sslmode),
        # Google SSO / JWT (Step 1); support flat keys and a nested [auth] section.
        "google_client_id": _nested_value(yaml_values, "auth", "google_client_id", defaults.google_client_id),
        "google_client_secret": _nested_value(yaml_values, "auth", "google_client_secret", defaults.google_client_secret),
        "google_redirect_uri": _nested_value(yaml_values, "auth", "google_redirect_uri", defaults.google_redirect_uri),
        "google_mobile_redirect_uri": _nested_value(yaml_values, "auth", "google_mobile_redirect_uri", defaults.google_mobile_redirect_uri),
        "jwt_secret": _nested_value(yaml_values, "auth", "jwt_secret", defaults.jwt_secret),
        "jwt_algorithm": _nested_value(yaml_values, "auth", "jwt_algorithm", defaults.jwt_algorithm),
        "access_token_expire_minutes": int(
            _nested_value(yaml_values, "auth", "access_token_expire_minutes", defaults.access_token_expire_minutes)
        ),
        "refresh_token_expire_days": int(
            _nested_value(yaml_values, "auth", "refresh_token_expire_days", defaults.refresh_token_expire_days)
        ),
        "public_origins": yaml_values.get("public_origins", defaults.public_origins),
        "device_inactivity_days": int(
            yaml_values.get("device_inactivity_days", defaults.device_inactivity_days)
        ),
        "migrate_on_start": bool(
            yaml_values.get("migrate_on_start", defaults.migrate_on_start)
        ),
        # Microsoft Entra ID (Azure AD) SSO
        "azure_client_id": _nested_value(yaml_values, "auth", "azure_client_id", defaults.azure_client_id),
        "azure_client_secret": _nested_value(yaml_values, "auth", "azure_client_secret", defaults.azure_client_secret),
        "azure_tenant_id": _nested_value(yaml_values, "auth", "azure_tenant_id", defaults.azure_tenant_id),
        "azure_redirect_uri": _nested_value(yaml_values, "auth", "azure_redirect_uri", defaults.azure_redirect_uri),
        "azure_mobile_redirect_uri": _nested_value(yaml_values, "auth", "azure_mobile_redirect_uri", defaults.azure_mobile_redirect_uri),
        "frontend_url": yaml_values.get(
            "frontend_url",
            _nested_value(yaml_values, "auth", "frontend_url", defaults.frontend_url),
        ),
        # DynamoDB Telemetry & Distributed State (Studio mode, OAuth tickets, Rate limiting)
        "dynamodb_telemetry_table": yaml_values.get(
            "dynamodb_telemetry_table",
            _nested_value(yaml_values, "aws", "telemetry_table", defaults.dynamodb_telemetry_table),
        ),
        "dynamodb_oauth_tickets_table": yaml_values.get(
            "dynamodb_oauth_tickets_table",
            _nested_value(yaml_values, "aws", "oauth_tickets_table", defaults.dynamodb_oauth_tickets_table),
        ),
        "dynamodb_rate_limits_table": yaml_values.get(
            "dynamodb_rate_limits_table",
            _nested_value(yaml_values, "aws", "rate_limits_table", defaults.dynamodb_rate_limits_table),
        ),
        "dynamodb_idempotency_table": yaml_values.get(
            "dynamodb_idempotency_table",
            _nested_value(yaml_values, "aws", "idempotency_table", defaults.dynamodb_idempotency_table),
        ),
        "idempotency_ttl_seconds": int(
            yaml_values.get(
                "idempotency_ttl_seconds",
                _nested_value(yaml_values, "idempotency", "ttl_seconds", defaults.idempotency_ttl_seconds),
            )
        ),
        "dynamodb_endpoint_url": yaml_values.get(
            "dynamodb_endpoint_url",
            _nested_value(yaml_values, "aws", "dynamodb_endpoint_url", defaults.dynamodb_endpoint_url),
        ),
        "sts_endpoint_url": yaml_values.get(
            "sts_endpoint_url",
            _nested_value(yaml_values, "aws", "sts_endpoint_url", defaults.sts_endpoint_url),
        ),
        # Database pool resilience
        "database_pool_size": int(
            _nested_value(yaml_values, "database", "pool_size", defaults.database_pool_size)
        ),
        "database_max_overflow": int(
            _nested_value(yaml_values, "database", "max_overflow", defaults.database_max_overflow)
        ),
        "database_pool_recycle": int(
            _nested_value(yaml_values, "database", "pool_recycle", defaults.database_pool_recycle)
        ),
        "database_pool_pre_ping": bool(
            _nested_value(yaml_values, "database", "pool_pre_ping", defaults.database_pool_pre_ping)
        ),
        # Logging
        "log_level": yaml_values.get(
            "log_level",
            _nested_value(yaml_values, "logging", "level", defaults.log_level),
        ),
        "log_format": yaml_values.get(
            "log_format",
            _nested_value(yaml_values, "logging", "format", defaults.log_format),
        ),
        "log_file": yaml_values.get(
            "log_file",
            _nested_value(yaml_values, "logging", "file", defaults.log_file),
        ),
        "log_max_bytes": int(
            yaml_values.get(
                "log_max_bytes",
                _nested_value(yaml_values, "logging", "max_bytes", defaults.log_max_bytes),
            )
        ),
        "log_backup_count": int(
            yaml_values.get(
                "log_backup_count",
                _nested_value(yaml_values, "logging", "backup_count", defaults.log_backup_count),
            )
        ),
        # S3 Firmware distribution
        "s3_firmware_bucket": yaml_values.get(
            "s3_firmware_bucket",
            _nested_value(yaml_values, "s3", "firmware_bucket", defaults.s3_firmware_bucket),
        ),
        "s3_firmware_key": yaml_values.get(
            "s3_firmware_key",
            _nested_value(yaml_values, "s3", "firmware_key", defaults.s3_firmware_key),
        ),
        "s3_presigned_url_expire_seconds": int(
            yaml_values.get(
                "s3_presigned_url_expire_seconds",
                _nested_value(
                    yaml_values, "s3", "presigned_url_expire_seconds", defaults.s3_presigned_url_expire_seconds
                ),
            )
        ),
        # Fall Alerting & SMTP Escalation
        "smtp_host": yaml_values.get(
            "smtp_host",
            _nested_value(yaml_values, "smtp", "host", defaults.smtp_host),
        ),
        "smtp_port": int(
            yaml_values.get(
                "smtp_port",
                _nested_value(yaml_values, "smtp", "port", defaults.smtp_port),
            )
        ),
        "smtp_user": yaml_values.get(
            "smtp_user",
            _nested_value(yaml_values, "smtp", "user", defaults.smtp_user),
        ),
        "smtp_password": yaml_values.get(
            "smtp_password",
            _nested_value(yaml_values, "smtp", "password", defaults.smtp_password),
        ),
        "smtp_from_name": yaml_values.get(
            "smtp_from_name",
            _nested_value(yaml_values, "smtp", "from_name", defaults.smtp_from_name),
        ),
        "public_base_url": yaml_values.get(
            "public_base_url",
            _nested_value(yaml_values, "fall_alert", "public_base_url", defaults.public_base_url),
        ),
        "fall_alert_ack_secret": yaml_values.get(
            "fall_alert_ack_secret",
            _nested_value(yaml_values, "fall_alert", "ack_secret", defaults.fall_alert_ack_secret),
        ),
        "fall_alert_cancel_window_sec": int(
            yaml_values.get(
                "fall_alert_cancel_window_sec",
                _nested_value(yaml_values, "fall_alert", "cancel_window_sec", defaults.fall_alert_cancel_window_sec),
            )
        ),
        "fall_alert_escalation_step_sec": int(
            yaml_values.get(
                "fall_alert_escalation_step_sec",
                _nested_value(yaml_values, "fall_alert", "escalation_step_sec", defaults.fall_alert_escalation_step_sec),
            )
        ),
        "fall_alert_ack_token_ttl_sec": int(
            yaml_values.get(
                "fall_alert_ack_token_ttl_sec",
                _nested_value(yaml_values, "fall_alert", "ack_token_ttl_sec", defaults.fall_alert_ack_token_ttl_sec),
            )
        ),
        "fall_alert_replay_threshold_sec": int(
            yaml_values.get(
                "fall_alert_replay_threshold_sec",
                _nested_value(yaml_values, "fall_alert", "replay_threshold_sec", defaults.fall_alert_replay_threshold_sec),
            )
        ),
        "fall_alert_max_contacts": int(
            yaml_values.get(
                "fall_alert_max_contacts",
                _nested_value(yaml_values, "fall_alert", "max_contacts", defaults.fall_alert_max_contacts),
            )
        ),
        "fall_alert_worker_interval_sec": int(
            yaml_values.get(
                "fall_alert_worker_interval_sec",
                _nested_value(yaml_values, "fall_alert", "worker_interval_sec", defaults.fall_alert_worker_interval_sec),
            )
        ),
        # Sentry
        "sentry_dsn": yaml_values.get(
            "sentry_dsn",
            _nested_value(yaml_values, "sentry", "dsn", defaults.sentry_dsn),
        ),
        "sentry_traces_sample_rate": float(
            yaml_values.get(
                "sentry_traces_sample_rate",
                _nested_value(yaml_values, "sentry", "traces_sample_rate", defaults.sentry_traces_sample_rate),
            )
        ),
    }

    environment_overrides: dict[str, tuple[tuple[str, ...], Callable[[str], Any]]] = {
        "aws_iot_endpoint": (("HEALTHKICKS_AWS_IOT_ENDPOINT", "AWS_IOT_ENDPOINT"), str),
        "aws_iot_haptic_command_topic": (("HEALTHKICKS_AWS_IOT_HAPTIC_COMMAND_TOPIC", "AWS_IOT_HAPTIC_COMMAND_TOPIC"), str),
        "aws_iot_studio_start_topic": (
            (
                "HEALTHKICKS_AWS_IOT_STUDIO_START_TOPIC",
                "AWS_IOT_STUDIO_START_TOPIC",
            ),
            str,
        ),
        "aws_iot_role_arn": (("HEALTHKICKS_AWS_IOT_ROLE_ARN", "AWS_IOT_ROLE_ARN"), str),
        "aws_sts_session_duration": (("HEALTHKICKS_AWS_STS_SESSION_DURATION", "AWS_STS_SESSION_DURATION"), int),
        "database_url": (("DATABASE_URL", "HEALTHKICKS_DATABASE_URL"), str),
        "auto_create_tables": (("HEALTHKICKS_AUTO_CREATE_TABLES",), lambda value: value.lower() in {"1", "true", "yes"}),
        "aws_region": (("AWS_REGION", "AWS_DEFAULT_REGION"), str),
        "ingest_token": (("HEALTHKICKS_INGEST_TOKEN",), str),
        "environment": (("HEALTHKICKS_ENVIRONMENT",), str),
        "use_rds_iam": (("USE_RDS_IAM", "HEALTHKICKS_USE_RDS_IAM"), lambda value: value.lower() in {"1", "true", "yes"}),
        "database_sslmode": (("DATABASE_SSLMODE", "HEALTHKICKS_DATABASE_SSLMODE"), str),
        # Google SSO / JWT (Step 1)
        "google_client_id": (("HEALTHKICKS_GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_ID"), str),
        "google_client_secret": (("HEALTHKICKS_GOOGLE_CLIENT_SECRET", "GOOGLE_CLIENT_SECRET"), str),
        "google_redirect_uri": (
            (
                "HEALTHKICKS_GOOGLE_REDIRECT_URI",
                "GOOGLE_REDIRECT_URI",
            ),
            str,
        ),
        "google_mobile_redirect_uri": (
            (
                "HEALTHKICKS_GOOGLE_MOBILE_REDIRECT_URI",
                "GOOGLE_MOBILE_REDIRECT_URI",
            ),
            str,
        ),
        "jwt_secret": (("HEALTHKICKS_JWT_SECRET", "JWT_SECRET"), str),
        "jwt_algorithm": (("HEALTHKICKS_JWT_ALGORITHM",), str),
        "access_token_expire_minutes": (("HEALTHKICKS_ACCESS_TOKEN_EXPIRE_MINUTES",), int),
        "refresh_token_expire_days": (("HEALTHKICKS_REFRESH_TOKEN_EXPIRE_DAYS", "REFRESH_TOKEN_EXPIRE_DAYS"), int),
        "public_origins": (("HEALTHKICKS_PUBLIC_ORIGINS",), lambda value: [origin.strip() for origin in value.split(",") if origin.strip()]),
        "device_inactivity_days": (("HEALTHKICKS_DEVICE_INACTIVITY_DAYS", "DEVICE_INACTIVITY_DAYS"), int),
        "migrate_on_start": (("MIGRATE_ON_START", "HEALTHKICKS_MIGRATE_ON_START"), lambda value: value.lower() in {"1", "true", "yes"}),
        # Microsoft Entra ID (Azure AD) SSO
        "azure_client_id": (("HEALTHKICKS_AZURE_CLIENT_ID", "AZURE_CLIENT_ID"), str),
        "azure_client_secret": (("HEALTHKICKS_AZURE_CLIENT_SECRET", "AZURE_CLIENT_SECRET"), str),
        "azure_tenant_id": (("HEALTHKICKS_AZURE_TENANT_ID", "AZURE_TENANT_ID"), str),
        "azure_redirect_uri": (("HEALTHKICKS_AZURE_REDIRECT_URI", "AZURE_REDIRECT_URI"), str),
        "azure_mobile_redirect_uri": (
            (
                "HEALTHKICKS_AZURE_MOBILE_REDIRECT_URI",
                "AZURE_MOBILE_REDIRECT_URI",
            ),
            str,
        ),
        "frontend_url": (("HEALTHKICKS_FRONTEND_URL", "FRONTEND_URL"), str),
        # DynamoDB Telemetry & Distributed State (Studio mode, OAuth tickets, Rate limiting)
        "dynamodb_telemetry_table": (
            ("HEALTHKICKS_DYNAMODB_TELEMETRY_TABLE", "DYNAMODB_TELEMETRY_TABLE"),
            str,
        ),
        "dynamodb_telemetry_session_gsi": (
            ("HEALTHKICKS_DYNAMODB_TELEMETRY_SESSION_GSI", "DYNAMODB_TELEMETRY_SESSION_GSI"),
            str,
        ),
        "dynamodb_oauth_tickets_table": (
            ("HEALTHKICKS_DYNAMODB_OAUTH_TICKETS_TABLE", "DYNAMODB_OAUTH_TICKETS_TABLE"),
            str,
        ),
        "dynamodb_rate_limits_table": (
            ("HEALTHKICKS_DYNAMODB_RATE_LIMITS_TABLE", "DYNAMODB_RATE_LIMITS_TABLE"),
            str,
        ),
        "dynamodb_idempotency_table": (
            ("HEALTHKICKS_DYNAMODB_IDEMPOTENCY_TABLE", "DYNAMODB_IDEMPOTENCY_TABLE"),
            str,
        ),
        "idempotency_ttl_seconds": (
            ("HEALTHKICKS_IDEMPOTENCY_TTL_SECONDS", "IDEMPOTENCY_TTL_SECONDS"),
            int,
        ),
        "dynamodb_endpoint_url": (
            ("HEALTHKICKS_DYNAMODB_ENDPOINT_URL", "DYNAMODB_ENDPOINT_URL"),
            str,
        ),
        "sts_endpoint_url": (
            ("HEALTHKICKS_STS_ENDPOINT_URL", "STS_ENDPOINT_URL"),
            str,
        ),
        # Database pool resilience
        "database_pool_size": (("HEALTHKICKS_DATABASE_POOL_SIZE", "DATABASE_POOL_SIZE"), int),
        "database_max_overflow": (("HEALTHKICKS_DATABASE_MAX_OVERFLOW", "DATABASE_MAX_OVERFLOW"), int),
        "database_pool_recycle": (("HEALTHKICKS_DATABASE_POOL_RECYCLE", "DATABASE_POOL_RECYCLE"), int),
        "database_pool_pre_ping": (
            ("HEALTHKICKS_DATABASE_POOL_PRE_PING", "DATABASE_POOL_PRE_PING"),
            lambda value: value.lower() in {"1", "true", "yes"},
        ),
        # Logging
        "log_level": (("HEALTHKICKS_LOG_LEVEL", "LOG_LEVEL"), str),
        "log_format": (("HEALTHKICKS_LOG_FORMAT", "LOG_FORMAT"), str),
        "log_file": (("HEALTHKICKS_LOG_FILE", "LOG_FILE"), str),
        "log_max_bytes": (("HEALTHKICKS_LOG_MAX_BYTES", "LOG_MAX_BYTES"), int),
        "log_backup_count": (("HEALTHKICKS_LOG_BACKUP_COUNT", "LOG_BACKUP_COUNT"), int),
        # S3 Firmware distribution
        "s3_firmware_bucket": (("HEALTHKICKS_S3_FIRMWARE_BUCKET", "S3_FIRMWARE_BUCKET"), str),
        "s3_firmware_key": (("HEALTHKICKS_S3_FIRMWARE_KEY", "S3_FIRMWARE_KEY"), str),
        "s3_presigned_url_expire_seconds": (
            ("HEALTHKICKS_S3_PRESIGNED_URL_EXPIRE_SECONDS", "S3_PRESIGNED_URL_EXPIRE_SECONDS"),
            int,
        ),
        # GDPR Pseudonymization
        "pseudonymization_pepper": (
            ("HEALTHKICKS_PSEUDONYMIZATION_PEPPER", "PSEUDONYMIZATION_PEPPER"),
            str,
        ),
        # Fall Alerting & SMTP Escalation
        "smtp_host": (("HEALTHKICKS_SMTP_HOST", "SMTP_HOST"), str),
        "smtp_port": (("HEALTHKICKS_SMTP_PORT", "SMTP_PORT"), int),
        "smtp_user": (("HEALTHKICKS_SMTP_USER", "SMTP_USER"), str),
        "smtp_password": (("HEALTHKICKS_SMTP_PASSWORD", "SMTP_PASSWORD"), str),
        "smtp_from_name": (("HEALTHKICKS_SMTP_FROM_NAME", "SMTP_FROM_NAME"), str),
        "public_base_url": (("HEALTHKICKS_PUBLIC_BASE_URL", "PUBLIC_BASE_URL"), str),
        "fall_alert_ack_secret": (("HEALTHKICKS_FALL_ALERT_ACK_SECRET", "FALL_ALERT_ACK_SECRET"), str),
        "fall_alert_cancel_window_sec": (
            ("HEALTHKICKS_FALL_ALERT_CANCEL_WINDOW_SEC", "FALL_ALERT_CANCEL_WINDOW_SEC"),
            int,
        ),
        "fall_alert_escalation_step_sec": (
            ("HEALTHKICKS_FALL_ALERT_ESCALATION_STEP_SEC", "FALL_ALERT_ESCALATION_STEP_SEC"),
            int,
        ),
        "fall_alert_ack_token_ttl_sec": (
            ("HEALTHKICKS_FALL_ALERT_ACK_TOKEN_TTL_SEC", "FALL_ALERT_ACK_TOKEN_TTL_SEC"),
            int,
        ),
        "fall_alert_replay_threshold_sec": (
            ("HEALTHKICKS_FALL_ALERT_REPLAY_THRESHOLD_SEC", "FALL_ALERT_REPLAY_THRESHOLD_SEC"),
            int,
        ),
        "fall_alert_max_contacts": (
            ("HEALTHKICKS_FALL_ALERT_MAX_CONTACTS", "FALL_ALERT_MAX_CONTACTS"),
            int,
        ),
        "fall_alert_worker_interval_sec": (
            ("HEALTHKICKS_FALL_ALERT_WORKER_INTERVAL_SEC", "FALL_ALERT_WORKER_INTERVAL_SEC"),
            int,
        ),
        # Sentry Error Tracking & Observability
        "sentry_dsn": (("SENTRY_DSN", "HEALTHKICKS_SENTRY_DSN"), str),
        "sentry_traces_sample_rate": (
            ("SENTRY_TRACES_SAMPLE_RATE", "HEALTHKICKS_SENTRY_TRACES_SAMPLE_RATE"),
            float,
        ),
    }
    for field_name, (environment_names, converter) in environment_overrides.items():
        for environment_name in environment_names:
            if environment_value := os.getenv(environment_name):
                values[field_name] = converter(environment_value)
                break

    if values.get("fall_alert_ack_secret") == defaults.fall_alert_ack_secret:
        jwt_sec_val = str(values.get("jwt_secret", ""))
        if jwt_sec_val and jwt_sec_val != defaults.jwt_secret:
            values["fall_alert_ack_secret"] = jwt_sec_val

    if str(values.get("environment", "")).lower() in ("prod", "production"):
        jwt_sec = str(values.get("jwt_secret", ""))
        if jwt_sec in ("dev-only-insecure-secret", defaults.jwt_secret) or len(jwt_sec) < 32:
            raise ValueError("Insecure JWT secret configured for production environment")

        origins = values.get("public_origins")
        if not origins or any(str(o).strip() == "*" for o in origins):
            raise ValueError("CORS public_origins must be explicitly configured and cannot be '*' in production")

        pepper = str(values.get("pseudonymization_pepper", ""))
        if pepper == "dev-pseudonymization-pepper-secret-32b" or len(pepper) < 32:
            raise ValueError("Insecure pseudonymization pepper configured for production environment")

    return Settings(**values)


settings = load_settings()


def get_settings() -> Settings:
    """Return the current application settings instance."""
    return settings
