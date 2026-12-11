#!/usr/bin/env python3
"""Canonical clinical defect specification dataclass and tooth-class helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _coarse_class_key(tooth_type_coarse: str) -> str:
    s = str(tooth_type_coarse or "").lower()
    if "anterior" in s or "incisor" in s or "canine" in s:
        return "anterior"
    if "premolar" in s:
        return "premolar"
    return "molar"


@dataclass
class BlindCutSpec:
    level: str          # "C1_occlusal", "C2_proximal", "C3_wear", "C4_extensive"
    tooth_class: str    # "anterior", "premolar", "molar"
    params: dict        # Explicit cut geometry parameters (allows bit-exact twin-phantom replay)
    rho_v: float        # Removed coronal volume ratio V(Omega_d) / V_crown (z >= 0)
    ferrule_arc_deg: float  # Surviving >=1.5 mm supracervical axial wall angular coverage (deg)
    inside_fn: Callable[[np.ndarray], np.ndarray]
