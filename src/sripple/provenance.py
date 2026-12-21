# SPDX-License-Identifier: GPL-3.0-or-later
"""Run provenance, distinct from physical parameter uncertainty."""

import platform
from datetime import datetime, timezone

import numpy as np
import scipy

from .control import current_control
from .version import __version__


def run_metadata(profile, operation, **settings):
    materials = []
    fallback = float(settings.get("damping", 0.0))

    # A reference frequency can lie outside the requested band. Record
    # the implied moduli there without treating it as an extra solver row.
    def reference_modulus(speed, loss, density):
        phase = np.arctan(2 * loss)
        return density * speed**2 * np.cos(phase / 2) ** 2 * np.exp(-1j * phase)

    for material in profile.layers + (profile.halfspace,):
        dp, ds = material.dp, material.ds
        if ds is None:
            dp = ds = fallback
        if profile.damping_model == "kjartansson":
            M = reference_modulus(material.vp, dp, material.density)
            mu = reference_modulus(material.vs, ds, material.density)
        else:
            M = material.density * material.vp**2 * (1 - 2j * dp)
            mu = material.density * material.vs**2 * (1 - 2j * ds)
        materials.append(
            {
                "dp": dp,
                "ds": ds,
                "damping_law": profile.damping_model,
                "M": complex(M),
                "mu": complex(mu),
            }
        )
    control = current_control()
    return {
        "package_version": __version__,
        "operation": operation,
        "units": "SI",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "settings": settings,
        "damping_model": profile.damping_model,
        "reference_frequency_hz": profile.reference_frequency_hz,
        "effective_materials_frequency_hz": profile.reference_frequency_hz
        if profile.frequency_dependent
        else None,
        "effective_materials": materials,
        "control": None if control is None else control.snapshot(),
    }
