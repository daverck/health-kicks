"""Biomechanical 28-feature IMU extraction matching the ESP32-S3 C++ ImuFeatureExtractor."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_window_features(df_window: pd.DataFrame) -> dict[str, float]:
    """Computes statistical and physical metrics over an IMU window.

    Expected columns: ax, ay, az, gx, gy, gz.
    Accelerations in m/s² or g, angular velocities in rad/s or deg/s.
    """
    ax = df_window["ax"].to_numpy(dtype=float)
    ay = df_window["ay"].to_numpy(dtype=float)
    az = df_window["az"].to_numpy(dtype=float)
    gx = df_window["gx"].to_numpy(dtype=float)
    gy = df_window["gy"].to_numpy(dtype=float)
    gz = df_window["gz"].to_numpy(dtype=float)

    # Euclidean norms (invariant to spatial shoe orientation)
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    n_samples = max(len(acc_mag), 1)

    # 3D spatial orientation shift between start and end quarters of the window (in degrees)
    q_len = max(n_samples // 4, 1)
    v_start = np.array([np.mean(ax[:q_len]), np.mean(ay[:q_len]), np.mean(az[:q_len])])
    v_end = np.array([np.mean(ax[-q_len:]), np.mean(ay[-q_len:]), np.mean(az[-q_len:])])
    norm_s = float(np.linalg.norm(v_start))
    norm_e = float(np.linalg.norm(v_end))
    if norm_s > 1e-4 and norm_e > 1e-4:
        cos_theta = float(np.clip(np.dot(v_start, v_end) / (norm_s * norm_e), -1.0, 1.0))
        orientation_shift_deg = float(np.degrees(np.arccos(cos_theta)))
    else:
        orientation_shift_deg = 0.0

    # Airborne phase: consecutive samples below free-fall threshold (< 0.40 g or equivalent in m/s^2)
    is_m_s2 = float(np.median(acc_mag)) > 5.0
    free_fall_thresh = 0.40 * 9.81 if is_m_s2 else 0.40
    airborne_mask = acc_mag < free_fall_thresh
    max_airborne = 0
    cur_airborne = 0
    for is_air in airborne_mask:
        if is_air:
            cur_airborne += 1
            if cur_airborne > max_airborne:
                max_airborne = cur_airborne
        else:
            cur_airborne = 0

    features: dict[str, float] = {
        # Acceleration - Magnitude (Fall signature: weightlessness trough + impact peak)
        "acc_mag_max": float(np.max(acc_mag)),
        "acc_mag_min": float(np.min(acc_mag)),
        "acc_mag_mean": float(np.mean(acc_mag)),
        "acc_mag_std": float(np.std(acc_mag)),
        "acc_mag_peak_to_peak": float(np.max(acc_mag) - np.min(acc_mag)),
        # Gyroscope - Magnitude (Sudden limb segment rotation)
        "gyro_mag_max": float(np.max(gyro_mag)),
        "gyro_mag_mean": float(np.mean(gyro_mag)),
        "gyro_mag_std": float(np.std(gyro_mag)),
        # Individual axis standard deviations (tri-axial dispersion)
        "ax_std": float(np.std(ax)),
        "ay_std": float(np.std(ay)),
        "az_std": float(np.std(az)),
        "gx_std": float(np.std(gx)),
        "gy_std": float(np.std(gy)),
        "gz_std": float(np.std(gz)),
        # Vertical acceleration delta (end minus start) - separates fall recovery / rising from fall impact / lying down
        "az_delta_end_start": float(az[-1] - az[0]),
        # 3D spatial orientation shift angle between start and end quarters of the window (in degrees)
        "orientation_shift_deg": orientation_shift_deg,
        # Individual axis means (static posture discrimination: idle vs lying_supine vs lying_prone)
        "ax_mean": float(np.mean(ax)),
        "ay_mean": float(np.mean(ay)),
        "az_mean": float(np.mean(az)),
        # Temporal directionality features (breaks sit_down vs stand_up symmetry)
        # Vertical acceleration half-window difference: first half mean minus second half mean
        "az_half_diff": float(np.mean(az[: n_samples // 2]) - np.mean(az[n_samples // 2 :])),
        # Approximate kinetic / dynamic energy distribution ratio: first half vs second half
        "acc_energy_half_diff": float(
            (np.sum(acc_mag[: n_samples // 2] ** 2) - np.sum(acc_mag[n_samples // 2 :] ** 2)) / n_samples
        ),
        # Sagittal angular velocity peak-to-peak (foot swing in pitch plane during gait / jump)
        "gy_p2p": float(np.ptp(gy)) if n_samples > 1 else 0.0,
        # Multi-scale short tail features (second half: settles into stillness vs ongoing locomotion)
        "acc_mag_std_tail": float(np.std(acc_mag[n_samples // 2 :])) if n_samples > 1 else 0.0,
        "gyro_mag_mean_tail": float(np.mean(gyro_mag[n_samples // 2 :])) if n_samples > 0 else 0.0,
        # Ballistic / Flight phase: max consecutive airborne samples where acc_mag is near zero-g (< 0.40 g)
        "airborne_samples_count": float(max_airborne),
        "gyro_mag_max_to_mean": float(np.max(gyro_mag) / (np.mean(gyro_mag) + 1e-4)),
        # Temporal half-window asymmetry (breaks sit_down vs stand_up symmetry)
        "ay_p2p_first_half": float(np.ptp(ay[: n_samples // 2])) if n_samples > 1 else 0.0,
        "ay_p2p_second_half": float(np.ptp(ay[n_samples // 2 :])) if n_samples > 1 else 0.0,
    }
    return features
