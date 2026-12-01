"""Pytest configuration for local and AWS integration test execution."""

import os

import pytest

# Isolate test execution from local developer .env files and shell overrides
# BEFORE any test module imports app.core.config or app.main.
os.environ.setdefault("HEALTHKICKS_DISABLE_DOTENV", "1")
os.environ["HEALTHKICKS_ENVIRONMENT"] = "development"
os.environ.pop("HEALTHKICKS_PUBLIC_ORIGINS", None)
os.environ.pop("SENTRY_DSN", None)
os.environ.pop("HEALTHKICKS_SENTRY_DSN", None)
os.environ["MIGRATE_ON_START"] = "false"


@pytest.fixture(autouse=True)
def mock_lifespan_migrations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent TestClient(app) from triggering real migrations on live databases during tests."""
    monkeypatch.setattr("app.main.run_migrations", lambda: None)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add an explicit switch for tests requiring external AWS services."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run tests that require a real AWS IoT Core connection.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip external integration tests unless explicitly requested."""
    if config.getoption("--run-integration"):
        return
    skip_integration = pytest.mark.skip(
        reason="Use --run-integration to run real AWS integration tests"
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
