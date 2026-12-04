"""Tests for Cloud configuration defaults and environment overrides."""

import os
from pathlib import Path

import pytest

from app.core.config import load_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate configuration tests from local .env variables."""
    for key in list(os.environ.keys()):
        if (
            key.startswith("HEALTHKICKS_")
            or key.startswith("AZURE_")
            or key.startswith("GOOGLE_")
            or key in {
                "DATABASE_URL",
                "MIGRATE_ON_START",
                "USE_RDS_IAM",
                "DATABASE_SSLMODE",
                "JWT_SECRET",
                "REFRESH_TOKEN_EXPIRE_DAYS",
                "DYNAMODB_TELEMETRY_TABLE",
                "AWS_IOT_ENDPOINT",
                "AWS_IOT_HAPTIC_COMMAND_TOPIC",
                "AWS_IOT_STUDIO_START_TOPIC",
                "DATABASE_POOL_SIZE",
                "DATABASE_MAX_OVERFLOW",
                "DATABASE_POOL_RECYCLE",
                "DATABASE_POOL_PRE_PING",
                "LOG_LEVEL",
            }
        ):
            monkeypatch.delenv(key, raising=False)


def test_database_defaults_to_postgresql(tmp_path: Path) -> None:
    assert load_settings(tmp_path / "missing.yaml").database_url.startswith("postgresql+psycopg2://")


def test_environment_overrides_database_and_ingest_token(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("HEALTHKICKS_INGEST_TOKEN", "secret")
    monkeypatch.setenv("MIGRATE_ON_START", "false")
    monkeypatch.setenv("HEALTHKICKS_DEVICE_INACTIVITY_DAYS", "45")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.database_url == "sqlite:///:memory:"
    assert settings.ingest_token == "secret"
    assert settings.migrate_on_start is False
    assert settings.device_inactivity_days == 45


def test_settings_defaults(tmp_path: Path) -> None:
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.migrate_on_start is True
    assert settings.device_inactivity_days == 30
    assert settings.azure_client_id == ""
    assert settings.azure_client_secret == ""
    assert settings.azure_tenant_id == "common"
    assert settings.azure_redirect_uri == ""
    assert settings.azure_mobile_redirect_uri == "https://api.healthkicks.eu/api/v1/auth/azure/callback"
    assert settings.google_redirect_uri == "http://localhost:4200/auth/google/callback"
    assert settings.google_mobile_redirect_uri == "https://api.healthkicks.eu/api/v1/auth/google/callback"
    assert settings.refresh_token_expire_days == 7
    assert settings.dynamodb_telemetry_table == "healthkicks_telemetry"
    assert settings.dynamodb_telemetry_session_gsi == "gsi_session_timestamp"
    assert settings.aws_iot_studio_start_topic == "healthkicks/v1/{device_id}/commands/studio/start"
    assert settings.database_pool_size == 5
    assert settings.database_max_overflow == 10
    assert settings.database_pool_recycle == 300
    assert settings.database_pool_pre_ping is True
    assert settings.log_level == "INFO"


def test_azure_environment_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("AZURE_TENANT_ID", "test-tenant-id")
    monkeypatch.setenv("AZURE_REDIRECT_URI", "https://app.healthkicks.eu/auth/azure/callback")
    monkeypatch.setenv("AZURE_MOBILE_REDIRECT_URI", "https://custom.backend:8443/api/v1/auth/azure/callback")

    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.azure_client_id == "test-client-id"
    assert settings.azure_client_secret == "test-client-secret"
    assert settings.azure_tenant_id == "test-tenant-id"
    assert settings.azure_redirect_uri == "https://app.healthkicks.eu/auth/azure/callback"
    assert settings.azure_mobile_redirect_uri == "https://custom.backend:8443/api/v1/auth/azure/callback"


def test_google_environment_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "https://app.healthkicks.eu/auth/google/callback")
    monkeypatch.setenv("GOOGLE_MOBILE_REDIRECT_URI", "https://custom.backend:8443/api/v1/auth/google/callback")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.google_redirect_uri == "https://app.healthkicks.eu/auth/google/callback"
    assert settings.google_mobile_redirect_uri == "https://custom.backend:8443/api/v1/auth/google/callback"


def test_refresh_token_expire_days_environment_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REFRESH_TOKEN_EXPIRE_DAYS", "14")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.refresh_token_expire_days == 14


def test_dynamodb_telemetry_table_environment_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DYNAMODB_TELEMETRY_TABLE", "custom_telemetry_table")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.dynamodb_telemetry_table == "custom_telemetry_table"


def test_aws_iot_studio_start_topic_environment_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AWS_IOT_STUDIO_START_TOPIC", "custom/studio/{device_id}/start")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.aws_iot_studio_start_topic == "custom/studio/{device_id}/start"


def test_database_pool_and_log_environment_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_POOL_SIZE", "15")
    monkeypatch.setenv("DATABASE_MAX_OVERFLOW", "25")
    monkeypatch.setenv("DATABASE_POOL_RECYCLE", "600")
    monkeypatch.setenv("DATABASE_POOL_PRE_PING", "false")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.database_pool_size == 15
    assert settings.database_max_overflow == 25
    assert settings.database_pool_recycle == 600
    assert settings.database_pool_pre_ping is False
    assert settings.log_level == "DEBUG"


def test_production_rejects_default_or_short_jwt_secret(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HEALTHKICKS_ENVIRONMENT", "production")
    with pytest.raises(ValueError, match="Insecure JWT secret"):
        load_settings(tmp_path / "missing.yaml")

    monkeypatch.setenv("HEALTHKICKS_JWT_SECRET", "too-short")
    with pytest.raises(ValueError, match="Insecure JWT secret"):
        load_settings(tmp_path / "missing.yaml")

    monkeypatch.setenv("HEALTHKICKS_JWT_SECRET", "s" * 32)
    monkeypatch.setenv("HEALTHKICKS_PUBLIC_ORIGINS", "https://app.healthkicks.com")
    monkeypatch.setenv("HEALTHKICKS_PSEUDONYMIZATION_PEPPER", "p" * 32)
    prod_settings = load_settings(tmp_path / "missing.yaml")
    assert prod_settings.jwt_secret == "s" * 32
    assert prod_settings.public_origins == ["https://app.healthkicks.com"]
    assert prod_settings.pseudonymization_pepper == "p" * 32


def test_production_rejects_missing_or_wildcard_cors_origins(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HEALTHKICKS_ENVIRONMENT", "production")
    monkeypatch.setenv("HEALTHKICKS_JWT_SECRET", "s" * 32)
    monkeypatch.setenv("HEALTHKICKS_PSEUDONYMIZATION_PEPPER", "p" * 32)

    # Missing origins
    with pytest.raises(ValueError, match="CORS public_origins must be explicitly configured"):
        load_settings(tmp_path / "missing.yaml")

    # Wildcard origin
    monkeypatch.setenv("HEALTHKICKS_PUBLIC_ORIGINS", "*")
    with pytest.raises(ValueError, match=r"cannot be '\*' in production"):
        load_settings(tmp_path / "missing.yaml")

    # Valid origin list
    monkeypatch.setenv("HEALTHKICKS_PUBLIC_ORIGINS", "https://app.healthkicks.com, https://admin.healthkicks.com")
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.public_origins == ["https://app.healthkicks.com", "https://admin.healthkicks.com"]


def test_yaml_nested_flat_and_env_precedence(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "environment: staging",
                "pseudonymization_pepper: " + "y" * 32,
                "aws_iot:",
                "  endpoint: nested.iot.example.com",
                "  session_duration: 1800",
                "aws:",
                "  telemetry_session_gsi: gsi_from_yaml",
                "auth:",
                "  jwt_secret: " + "j" * 32,
                "logging:",
                "  level: WARNING",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    settings = load_settings(cfg_file)

    assert settings.environment == "staging"
    assert settings.pseudonymization_pepper == "y" * 32
    assert settings.aws_iot_endpoint == "nested.iot.example.com"
    assert settings.aws_sts_session_duration == 1800
    assert settings.dynamodb_telemetry_session_gsi == "gsi_from_yaml"
    assert settings.jwt_secret == "j" * 32
    # fall_alert_ack_secret automatically derives from non-default jwt_secret
    assert settings.fall_alert_ack_secret == "j" * 32
    # Environment variable takes precedence over YAML
    assert settings.log_level == "ERROR"

