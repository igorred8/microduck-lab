"""Momduck / Feetech STS3215 7.4 V BAM constants, shared with mjlab."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MICRODUCK_RL_DIR = Path(os.environ.get("MICRODUCK_RL_DIR", PROJECT_ROOT.parent / "microduck_rl"))
BAM_JSON_PATH = MICRODUCK_RL_DIR / "src/mjlab_microduck/robot/momduck/bam_sts3215_m1_v1.json"
_BAM_JSON = json.loads(BAM_JSON_PATH.read_text())

STS3215_KP_FW = float(_BAM_JSON["kp_fw"])
STS3215_ERROR_GAIN = float(_BAM_JSON["error_gain"])
STS3215_MAX_PWM = float(_BAM_JSON["max_pwm"])
STS3215_NOMINAL_VIN = float(_BAM_JSON["nominal_vin"])

MOMDUCK_VIN_RANGE = tuple(_BAM_JSON["vin_range"])
MOMDUCK_VIN_MIN = float(_BAM_JSON["vin_min"])
MOMDUCK_DELAY_MIN_LAG = 0
MOMDUCK_DELAY_MAX_LAG = 0
MOMDUCK_FRICTION_SCALE_RANGE = (0.9, 1.1)

STS3215_M1_PARAMS = {
    "kt": _BAM_JSON["kt"],
    "error_gain_ratio": _BAM_JSON["error_gain_ratio"],
    "R": _BAM_JSON["R"],
    "armature": _BAM_JSON["armature"],
    "max_velocity": _BAM_JSON["max_velocity"],
    "friction_base": _BAM_JSON["friction_base"],
    "friction_viscous": _BAM_JSON["friction_viscous"],
}

__all__ = [
    "BAM_JSON_PATH",
    "MOMDUCK_DELAY_MAX_LAG",
    "MOMDUCK_DELAY_MIN_LAG",
    "MOMDUCK_FRICTION_SCALE_RANGE",
    "MOMDUCK_VIN_MIN",
    "MOMDUCK_VIN_RANGE",
    "STS3215_ERROR_GAIN",
    "STS3215_KP_FW",
    "STS3215_M1_PARAMS",
    "STS3215_MAX_PWM",
    "STS3215_NOMINAL_VIN",
]
