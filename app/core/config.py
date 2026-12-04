"""Application configuration loaded from YAML and environment overrides via pydantic-settings."""

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any

import yaml
from dotenv import load_dotenv
from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

if os.getenv("HEALTHKICKS_DISABLE_DOTENV", "").lower() not in {"1", "true", "yes"}:
    load_dotenv()

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
DEFAULT_JWT_SECRET = "dev-only-insecure-secret-key-32-chars-min!"
DEFAULT_PSEUDONYMIZATION_PEPPER = "dev-pseudonymization-pepper-secret-32b"
DEFAULT_FALL_ALERT_ACK_SECRET = "dev-fall-alert-ack-secret-32bytes"

# Active YAML path used by _YamlConfigSettingsSource during load_settings().
# None disables YAML reading when Settings(...) is constructed directly in unit tests.
_ACTIVE_YAML_PATH: ContextVar[Path | None] = ContextVar("_ACTIVE_YAML_PATH", default=None)

# Maps canonical Settings field names to their optional nested (section, key) location in config.yaml.
_YAML_NESTED_PATHS: dict[str, tuple[str, str]] = {
    "aws_iot_endpoint": ("aws_iot", "endpoint"),
    "aws_iot_haptic_command_topic": ("aws_iot", "haptic_command_topic"),
    "aws_iot_studio_start_topic": ("aws_iot", "studio_start_topic"),
    "aws_iot_role_arn": ("aws_iot", "role_arn"),
    "aws_sts_session_duration": ("aws_iot", "session_duration"),
    "google_client_id": ("auth", "google_client_id"),
    "google_client_secret": ("auth", "google_client_secret"),
    "google_redirect_uri": ("auth", "google_redirect_uri"),
    "google_mobile_redirect_uri": ("auth", "google_mobile_redirect_uri"),
    "jwt_secret": ("auth", "jwt_secret"),
    "jwt_algorithm": ("auth", "jwt_algorithm"),
    "access_token_expire_minutes": ("auth", "access_token_expire_minutes"),
    "refresh_token_expire_days": ("auth", "refresh_token_expire_days"),
    "azure_client_id": ("auth", "azure_client_id"),
    "azure_client_secret": ("auth", "azure_client_secret"),
    "azure_tenant_id": ("auth", "azure_tenant_id"),
    "azure_redirect_uri": ("auth", "azure_redirect_uri"),
    "azure_mobile_redirect_uri": ("auth", "azure_mobile_redirect_uri"),
    "frontend_url": ("auth", "frontend_url"),
    "dynamodb_telemetry_table": ("aws", "telemetry_table"),
    "dynamodb_telemetry_session_gsi": ("aws", "telemetry_session_gsi"),
    "dynamodb_oauth_tickets_table": ("aws", "oauth_tickets_table"),
    "dynamodb_rate_limits_table": ("aws", "rate_limits_table"),
    "dynamodb_idempotency_table": ("aws", "idempotency_table"),
    "dynamodb_endpoint_url": ("aws", "dynamodb_endpoint_url"),
    "sts_endpoint_url": ("aws", "sts_endpoint_url"),
    "idempotency_ttl_seconds": ("idempotency", "ttl_seconds"),
    "database_pool_size": ("database", "pool_size"),
    "database_max_overflow": ("database", "max_overflow"),
    "database_pool_recycle": ("database", "pool_recycle"),
    "database_pool_pre_ping": ("database", "pool_pre_ping"),
    "log_level": ("logging", "level"),
    "log_format": ("logging", "format"),
    "log_file": ("logging", "file"),
    "log_max_bytes": ("logging", "max_bytes"),
    "log_backup_count": ("logging", "backup_count"),
    "s3_firmware_bucket": ("s3", "firmware_bucket"),
    "s3_firmware_key": ("s3", "firmware_key"),
    "s3_presigned_url_expire_seconds": ("s3", "presigned_url_expire_seconds"),
    "smtp_host": ("smtp", "host"),
    "smtp_port": ("smtp", "port"),
    "smtp_user": ("smtp", "user"),
    "smtp_password": ("smtp", "password"),
    "smtp_from_name": ("smtp", "from_name"),
    "public_base_url": ("fall_alert", "public_base_url"),
    "fall_alert_ack_secret": ("fall_alert", "ack_secret"),
    "fall_alert_cancel_window_sec": ("fall_alert", "cancel_window_sec"),
    "fall_alert_escalation_step_sec": ("fall_alert", "escalation_step_sec"),
    "fall_alert_ack_token_ttl_sec": ("fall_alert", "ack_token_ttl_sec"),
    "fall_alert_replay_threshold_sec": ("fall_alert", "replay_threshold_sec"),
    "fall_alert_max_contacts": ("fall_alert", "max_contacts"),
    "fall_alert_worker_interval_sec": ("fall_alert", "worker_interval_sec"),
    "sentry_dsn": ("sentry", "dsn"),
    "sentry_traces_sample_rate": ("sentry", "traces_sample_rate"),
}


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, returning an empty mapping when the file is absent."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as config_file:
        values = yaml.safe_load(config_file) or {}
    if not isinstance(values, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return values


class _YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Pydantic settings source loading flat and nested keys from config.yaml."""

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        yaml_path = _ACTIVE_YAML_PATH.get()
        self._yaml_values = _read_yaml(yaml_path) if yaml_path is not None else {}

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        if field_name in self._yaml_values:
            return self._yaml_values[field_name], field_name, False
        nested = _YAML_NESTED_PATHS.get(field_name)
        if nested is not None:
            section, key = nested
            section_values = self._yaml_values.get(section, {})
            if not isinstance(section_values, dict):
                raise ValueError(f"Configuration section '{section}' must be a mapping")
            if key in section_values:
                return section_values[key], field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field_name, field in self.settings_cls.model_fields.items():
            value, _, _ = self.get_field_value(field, field_name)
            if value is not None:
                result[field_name] = value
        return result


def _env(*names: str) -> Any:
    """Create a Field validation_alias matching the given environment variable names in priority order."""
    return AliasChoices(*names)


class Settings(BaseSettings):
    """Runtime settings for the Cloud API."""

    model_config = SettingsConfigDict(
        frozen=True,
        extra="ignore",
        env_ignore_empty=True,
        populate_by_name=True,
    )

    # AWS IoT Core
    aws_iot_endpoint: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_AWS_IOT_ENDPOINT", "AWS_IOT_ENDPOINT"),
    )
    aws_iot_haptic_command_topic: str = Field(
        default="healthkicks/v1/{device_id}/commands/haptic",
        validation_alias=_env(
            "HEALTHKICKS_AWS_IOT_HAPTIC_COMMAND_TOPIC", "AWS_IOT_HAPTIC_COMMAND_TOPIC"
        ),
    )
    aws_iot_studio_start_topic: str = Field(
        default="healthkicks/v1/{device_id}/commands/studio/start",
        validation_alias=_env(
            "HEALTHKICKS_AWS_IOT_STUDIO_START_TOPIC", "AWS_IOT_STUDIO_START_TOPIC"
        ),
    )
    aws_iot_role_arn: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_AWS_IOT_ROLE_ARN", "AWS_IOT_ROLE_ARN"),
    )
    aws_sts_session_duration: int = Field(
        default=3600,
        validation_alias=_env("HEALTHKICKS_AWS_STS_SESSION_DURATION", "AWS_STS_SESSION_DURATION"),
    )

    # Core runtime & PostgreSQL
    database_url: str = Field(
        default="postgresql+psycopg2://healthkicks:healthkicks@localhost:5432/healthkicks",
        validation_alias=_env("DATABASE_URL", "HEALTHKICKS_DATABASE_URL"),
    )
    auto_create_tables: bool = Field(
        default=True,
        validation_alias=_env("HEALTHKICKS_AUTO_CREATE_TABLES"),
    )
    aws_region: str = Field(
        default="eu-west-1",
        validation_alias=_env("AWS_REGION", "AWS_DEFAULT_REGION"),
    )
    ingest_token: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_INGEST_TOKEN"),
    )
    environment: str = Field(
        default="development",
        validation_alias=_env("HEALTHKICKS_ENVIRONMENT"),
    )
    use_rds_iam: bool = Field(
        default=False,
        validation_alias=_env("USE_RDS_IAM", "HEALTHKICKS_USE_RDS_IAM"),
    )
    database_sslmode: str = Field(
        default="require",
        validation_alias=_env("DATABASE_SSLMODE", "HEALTHKICKS_DATABASE_SSLMODE"),
    )

    # Google SSO & JWT
    google_client_id: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_ID"),
    )
    google_client_secret: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_GOOGLE_CLIENT_SECRET", "GOOGLE_CLIENT_SECRET"),
    )
    google_redirect_uri: str = Field(
        default="http://localhost:4200/auth/google/callback",
        validation_alias=_env("HEALTHKICKS_GOOGLE_REDIRECT_URI", "GOOGLE_REDIRECT_URI"),
    )
    google_mobile_redirect_uri: str = Field(
        default="https://api.healthkicks.eu/api/v1/auth/google/callback",
        validation_alias=_env(
            "HEALTHKICKS_GOOGLE_MOBILE_REDIRECT_URI", "GOOGLE_MOBILE_REDIRECT_URI"
        ),
    )
    jwt_secret: str = Field(
        default=DEFAULT_JWT_SECRET,
        validation_alias=_env("HEALTHKICKS_JWT_SECRET", "JWT_SECRET"),
    )
    jwt_algorithm: str = Field(
        default="HS256",
        validation_alias=_env("HEALTHKICKS_JWT_ALGORITHM"),
    )
    access_token_expire_minutes: int = Field(
        default=60,
        validation_alias=_env("HEALTHKICKS_ACCESS_TOKEN_EXPIRE_MINUTES"),
    )
    refresh_token_expire_days: int = Field(
        default=7,
        validation_alias=_env("HEALTHKICKS_REFRESH_TOKEN_EXPIRE_DAYS", "REFRESH_TOKEN_EXPIRE_DAYS"),
    )
    public_origins: Annotated[list[str] | None, NoDecode] = Field(
        default=None,
        validation_alias=_env("HEALTHKICKS_PUBLIC_ORIGINS"),
    )
    device_inactivity_days: int = Field(
        default=30,
        validation_alias=_env("HEALTHKICKS_DEVICE_INACTIVITY_DAYS", "DEVICE_INACTIVITY_DAYS"),
    )
    migrate_on_start: bool = Field(
        default=True,
        validation_alias=_env("MIGRATE_ON_START", "HEALTHKICKS_MIGRATE_ON_START"),
    )

    # Microsoft Entra ID (Azure AD) SSO
    azure_client_id: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_AZURE_CLIENT_ID", "AZURE_CLIENT_ID"),
    )
    azure_client_secret: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_AZURE_CLIENT_SECRET", "AZURE_CLIENT_SECRET"),
    )
    azure_tenant_id: str = Field(
        default="common",
        validation_alias=_env("HEALTHKICKS_AZURE_TENANT_ID", "AZURE_TENANT_ID"),
    )
    azure_redirect_uri: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_AZURE_REDIRECT_URI", "AZURE_REDIRECT_URI"),
    )
    azure_mobile_redirect_uri: str = Field(
        default="https://api.healthkicks.eu/api/v1/auth/azure/callback",
        validation_alias=_env(
            "HEALTHKICKS_AZURE_MOBILE_REDIRECT_URI", "AZURE_MOBILE_REDIRECT_URI"
        ),
    )
    frontend_url: str = Field(
        default="https://app.healthkicks.eu",
        validation_alias=_env("HEALTHKICKS_FRONTEND_URL", "FRONTEND_URL"),
    )

    # DynamoDB Telemetry & Distributed State
    dynamodb_telemetry_table: str = Field(
        default="healthkicks_telemetry",
        validation_alias=_env("HEALTHKICKS_DYNAMODB_TELEMETRY_TABLE", "DYNAMODB_TELEMETRY_TABLE"),
    )
    dynamodb_telemetry_session_gsi: str = Field(
        default="gsi_session_timestamp",
        validation_alias=_env(
            "HEALTHKICKS_DYNAMODB_TELEMETRY_SESSION_GSI", "DYNAMODB_TELEMETRY_SESSION_GSI"
        ),
    )
    dynamodb_oauth_tickets_table: str = Field(
        default="healthkicks_oauth_tickets",
        validation_alias=_env(
            "HEALTHKICKS_DYNAMODB_OAUTH_TICKETS_TABLE", "DYNAMODB_OAUTH_TICKETS_TABLE"
        ),
    )
    dynamodb_rate_limits_table: str = Field(
        default="healthkicks_rate_limits",
        validation_alias=_env(
            "HEALTHKICKS_DYNAMODB_RATE_LIMITS_TABLE", "DYNAMODB_RATE_LIMITS_TABLE"
        ),
    )
    dynamodb_idempotency_table: str = Field(
        default="healthkicks_rate_limits",
        validation_alias=_env(
            "HEALTHKICKS_DYNAMODB_IDEMPOTENCY_TABLE", "DYNAMODB_IDEMPOTENCY_TABLE"
        ),
    )
    idempotency_ttl_seconds: int = Field(
        default=86400,
        validation_alias=_env("HEALTHKICKS_IDEMPOTENCY_TTL_SECONDS", "IDEMPOTENCY_TTL_SECONDS"),
    )
    dynamodb_endpoint_url: str | None = Field(
        default=None,
        validation_alias=_env("HEALTHKICKS_DYNAMODB_ENDPOINT_URL", "DYNAMODB_ENDPOINT_URL"),
    )
    sts_endpoint_url: str | None = Field(
        default=None,
        validation_alias=_env("HEALTHKICKS_STS_ENDPOINT_URL", "STS_ENDPOINT_URL"),
    )

    # Database pool resilience
    database_pool_size: int = Field(
        default=5,
        validation_alias=_env("HEALTHKICKS_DATABASE_POOL_SIZE", "DATABASE_POOL_SIZE"),
    )
    database_max_overflow: int = Field(
        default=10,
        validation_alias=_env("HEALTHKICKS_DATABASE_MAX_OVERFLOW", "DATABASE_MAX_OVERFLOW"),
    )
    database_pool_recycle: int = Field(
        default=300,
        validation_alias=_env("HEALTHKICKS_DATABASE_POOL_RECYCLE", "DATABASE_POOL_RECYCLE"),
    )
    database_pool_pre_ping: bool = Field(
        default=True,
        validation_alias=_env("HEALTHKICKS_DATABASE_POOL_PRE_PING", "DATABASE_POOL_PRE_PING"),
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        validation_alias=_env("HEALTHKICKS_LOG_LEVEL", "LOG_LEVEL"),
    )
    log_format: str = Field(
        default="auto",
        validation_alias=_env("HEALTHKICKS_LOG_FORMAT", "LOG_FORMAT"),
    )
    log_file: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_LOG_FILE", "LOG_FILE"),
    )
    log_max_bytes: int = Field(
        default=20_971_520,
        validation_alias=_env("HEALTHKICKS_LOG_MAX_BYTES", "LOG_MAX_BYTES"),
    )
    log_backup_count: int = Field(
        default=5,
        validation_alias=_env("HEALTHKICKS_LOG_BACKUP_COUNT", "LOG_BACKUP_COUNT"),
    )

    # S3 Firmware distribution
    s3_firmware_bucket: str = Field(
        default="healthkicks-firmware-releases-eu-west-1",
        validation_alias=_env("HEALTHKICKS_S3_FIRMWARE_BUCKET", "S3_FIRMWARE_BUCKET"),
    )
    s3_firmware_key: str = Field(
        default="firmware/esp32s3/latest/firmware.bin",
        validation_alias=_env("HEALTHKICKS_S3_FIRMWARE_KEY", "S3_FIRMWARE_KEY"),
    )
    s3_presigned_url_expire_seconds: int = Field(
        default=900,
        validation_alias=_env(
            "HEALTHKICKS_S3_PRESIGNED_URL_EXPIRE_SECONDS", "S3_PRESIGNED_URL_EXPIRE_SECONDS"
        ),
    )

    # GDPR Pseudonymization
    pseudonymization_pepper: str = Field(
        default=DEFAULT_PSEUDONYMIZATION_PEPPER,
        validation_alias=_env("HEALTHKICKS_PSEUDONYMIZATION_PEPPER", "PSEUDONYMIZATION_PEPPER"),
    )

    # Fall Alerting & SMTP Escalation
    smtp_host: str = Field(
        default="smtp.gmail.com",
        validation_alias=_env("HEALTHKICKS_SMTP_HOST", "SMTP_HOST"),
    )
    smtp_port: int = Field(
        default=587,
        validation_alias=_env("HEALTHKICKS_SMTP_PORT", "SMTP_PORT"),
    )
    smtp_user: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_SMTP_USER", "SMTP_USER"),
    )
    smtp_password: str = Field(
        default="",
        validation_alias=_env("HEALTHKICKS_SMTP_PASSWORD", "SMTP_PASSWORD"),
    )
    smtp_from_name: str = Field(
        default="HealthKicks Alertes",
        validation_alias=_env("HEALTHKICKS_SMTP_FROM_NAME", "SMTP_FROM_NAME"),
    )
    public_base_url: str = Field(
        default="https://api.healthkicks.eu",
        validation_alias=_env("HEALTHKICKS_PUBLIC_BASE_URL", "PUBLIC_BASE_URL"),
    )
    fall_alert_ack_secret: str = Field(
        default=DEFAULT_FALL_ALERT_ACK_SECRET,
        validation_alias=_env("HEALTHKICKS_FALL_ALERT_ACK_SECRET", "FALL_ALERT_ACK_SECRET"),
    )
    fall_alert_cancel_window_sec: int = Field(
        default=60,
        validation_alias=_env(
            "HEALTHKICKS_FALL_ALERT_CANCEL_WINDOW_SEC", "FALL_ALERT_CANCEL_WINDOW_SEC"
        ),
    )
    fall_alert_escalation_step_sec: int = Field(
        default=180,
        validation_alias=_env(
            "HEALTHKICKS_FALL_ALERT_ESCALATION_STEP_SEC", "FALL_ALERT_ESCALATION_STEP_SEC"
        ),
    )
    fall_alert_ack_token_ttl_sec: int = Field(
        default=7200,
        validation_alias=_env(
            "HEALTHKICKS_FALL_ALERT_ACK_TOKEN_TTL_SEC", "FALL_ALERT_ACK_TOKEN_TTL_SEC"
        ),
    )
    fall_alert_replay_threshold_sec: int = Field(
        default=120,
        validation_alias=_env(
            "HEALTHKICKS_FALL_ALERT_REPLAY_THRESHOLD_SEC", "FALL_ALERT_REPLAY_THRESHOLD_SEC"
        ),
    )
    fall_alert_max_contacts: int = Field(
        default=5,
        validation_alias=_env("HEALTHKICKS_FALL_ALERT_MAX_CONTACTS", "FALL_ALERT_MAX_CONTACTS"),
    )
    fall_alert_worker_interval_sec: int = Field(
        default=5,
        validation_alias=_env(
            "HEALTHKICKS_FALL_ALERT_WORKER_INTERVAL_SEC", "FALL_ALERT_WORKER_INTERVAL_SEC"
        ),
    )

    # Sentry Error Tracking & Performance Monitoring
    sentry_dsn: str = Field(
        default="",
        validation_alias=_env("SENTRY_DSN", "HEALTHKICKS_SENTRY_DSN"),
    )
    sentry_traces_sample_rate: float = Field(
        default=0.2,
        validation_alias=_env("SENTRY_TRACES_SAMPLE_RATE", "HEALTHKICKS_SENTRY_TRACES_SAMPLE_RATE"),
    )

    @field_validator("public_origins", mode="before")
    @classmethod
    def _parse_public_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def _derive_fall_alert_ack_secret(self) -> "Settings":
        if (
            self.fall_alert_ack_secret == DEFAULT_FALL_ALERT_ACK_SECRET
            and self.jwt_secret
            and self.jwt_secret != DEFAULT_JWT_SECRET
        ):
            object.__setattr__(self, "fall_alert_ack_secret", self.jwt_secret)
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # When called via load_settings(), apply precedence: init kwargs > env vars > config.yaml > defaults.
        if _ACTIVE_YAML_PATH.get() is not None:
            return (init_settings, env_settings, _YamlConfigSettingsSource(settings_cls))
        # Direct Settings(...) construction (e.g. unit tests) uses explicit kwargs and defaults only.
        return (init_settings,)


def _validate_production_security(cfg: Settings) -> None:
    """Enforce mandatory secret strength and CORS hardening in production environments."""
    if cfg.environment.lower() not in ("prod", "production"):
        return

    if cfg.jwt_secret in ("dev-only-insecure-secret", DEFAULT_JWT_SECRET) or len(cfg.jwt_secret) < 32:
        raise ValueError("Insecure JWT secret configured for production environment")

    if not cfg.public_origins or any(str(origin).strip() == "*" for origin in cfg.public_origins):
        raise ValueError(
            "CORS public_origins must be explicitly configured and cannot be '*' in production"
        )

    if (
        cfg.pseudonymization_pepper == DEFAULT_PSEUDONYMIZATION_PEPPER
        or len(cfg.pseudonymization_pepper) < 32
    ):
        raise ValueError("Insecure pseudonymization pepper configured for production environment")


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load YAML settings and apply environment variables as final overrides."""
    path = Path(
        config_path
        or os.getenv("HEALTHKICKS_CONFIG_FILE")
        or DEFAULT_CONFIG_PATH
    ).expanduser().resolve()

    token = _ACTIVE_YAML_PATH.set(path)
    try:
        loaded = Settings()
    finally:
        _ACTIVE_YAML_PATH.reset(token)

    _validate_production_security(loaded)
    return loaded


settings = load_settings()


def get_settings() -> Settings:
    """Return the current application settings instance."""
    return settings
