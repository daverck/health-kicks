"""Golden-vector parity tests for the 28 biomechanical IMU features.

Ensures Python training feature extraction (scripts/train_detector.py) matches the
shared contract fixture verified against the ESP32-S3 C++ ImuFeatureExtractor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")

from scripts.train_detector import compute_window_features

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "imu_features_golden_vectors.json"
CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "imu_features_golden_vectors.json"


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_synced_with_ecosystem_contract() -> None:
    """When running inside the monorepo, verify the local fixture matches contracts/."""
    if not CONTRACT_PATH.exists():
        pytest.skip("Standalone submodule checkout (no parent contracts/ directory)")
    assert json.loads(FIXTURE_PATH.read_text(encoding="utf-8")) == json.loads(
        CONTRACT_PATH.read_text(encoding="utf-8")
    )


def test_imu_features_match_golden_vectors() -> None:
    """Verify Python compute_window_features produces all 28 golden values within tolerance."""
    fixture = _load_fixture()
    expected_names: list[str] = fixture["feature_names"]
    window_samples: int = fixture["window_samples"]
    tolerance: float = float(fixture["tolerance"])

    assert len(expected_names) == 28
    assert window_samples == 57
    assert len(fixture["cases"]) >= 3

    for case in fixture["cases"]:
        samples = case["samples"]
        expected_values: list[float] = case["expected_features"]
        assert len(samples) == window_samples, f"{case['name']}: unexpected sample count"
        assert len(expected_values) == len(expected_names)

        df = pd.DataFrame(samples, columns=["ax", "ay", "az", "gx", "gy", "gz"])
        actual = compute_window_features(df)

        # Canonical feature order must match C++ featureVector[0..27]
        assert list(actual.keys()) == expected_names, (
            f"{case['name']}: feature key order diverged from contract"
        )

        for idx, name in enumerate(expected_names):
            diff = abs(actual[name] - expected_values[idx])
            assert diff <= tolerance, (
                f"{case['name']} feature[{idx}] '{name}': "
                f"actual={actual[name]:.8f}, expected={expected_values[idx]:.8f}, "
                f"diff={diff:.8f} > {tolerance}"
            )
