"""Research deployment profiles for separating radio access from compute sites.

The legacy simulator used MEC objects as both radio access points and compute
servers.  This module introduces an explicit, immutable configuration boundary:
``ground_bs_count`` controls radio access density, while
``SERVER_CONFIG["MEC"]["num_datacenters"]`` continues to control MEC compute
capacity.  The default profile is intentionally legacy-compatible; a researcher
selects a denser profile explicitly for coverage experiments.

How to extend: add a named :class:`DeploymentProfile` to ``DEPLOYMENT_PROFILES``.
Keep physical values in SI units and describe any new placement or band assumption
in the profile name and experiment manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from config.scenarios import normalize_access_generation


@dataclass(frozen=True, slots=True)
class DeploymentProfile:
    """Immutable access-density profile used by the simulator composition root.

    ``ground_bs_count`` is a count of access-only ground radio nodes.  It is not a
    count of MEC compute sites.  ``ground_bs_height_m`` is the antenna height in
    metres; ``ground_bs_profile_id`` resolves to a physical radio link profile.
    """

    profile_id: str
    ground_bs_count: int
    ground_bs_profile_id: str = "nr-fr1-access"
    ground_bs_height_m: float = 25.0
    placement_strategy: str = "grid"
    access_generation: str = "5G"

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a non-empty string")
        if (
            isinstance(self.ground_bs_count, bool)
            or not isinstance(self.ground_bs_count, int)
            or self.ground_bs_count < 0
        ):
            raise ValueError("ground_bs_count must be a non-negative integer")
        if not isinstance(self.ground_bs_profile_id, str) or not self.ground_bs_profile_id.strip():
            raise ValueError("ground_bs_profile_id must be a non-empty string")
        if (
            isinstance(self.ground_bs_height_m, bool)
            or not isinstance(self.ground_bs_height_m, (int, float))
            or not isfinite(float(self.ground_bs_height_m))
            or float(self.ground_bs_height_m) < 0.0
        ):
            raise ValueError("ground_bs_height_m must be finite and non-negative")
        if self.placement_strategy != "grid":
            raise ValueError("the initial deployment builder supports only 'grid'")
        object.__setattr__(
            self,
            "access_generation",
            normalize_access_generation(self.access_generation),
        )


DEPLOYMENT_PROFILES: Mapping[str, DeploymentProfile] = MappingProxyType(
    {
        # Preserves the v1.1/v1.2 topology and is the safe regression default.
        "legacy_sparse": DeploymentProfile(
            profile_id="legacy_sparse",
            ground_bs_count=0,
        ),
        # Conservative ideal-grid starting point for the current FR1 link budget
        # over the 10 km x 10 km city.  It is a scenario, not a claim that every
        # production network requires exactly 81 sites.
        "fr1_city_coverage": DeploymentProfile(
            profile_id="fr1_city_coverage",
            ground_bs_count=81,
        ),
        # A smaller, intentionally partial-coverage profile useful for density
        # sensitivity studies without constructing the full city grid.
        "fr1_density_sweep_16": DeploymentProfile(
            profile_id="fr1_density_sweep_16",
            ground_bs_count=16,
        ),
        # SLA sensitivity profile only. It deliberately reuses the current FR1
        # physical link model, so it does not claim that a 6G PHY is implemented.
        "experimental_6g_sla_16": DeploymentProfile(
            profile_id="experimental_6g_sla_16",
            ground_bs_count=16,
            access_generation="6G",
        ),
    }
)

ACTIVE_DEPLOYMENT_PROFILE = "legacy_sparse"


def get_deployment_profile(name: str | None = None) -> DeploymentProfile:
    """Return a validated immutable deployment profile by name."""

    key = name or ACTIVE_DEPLOYMENT_PROFILE
    try:
        return DEPLOYMENT_PROFILES[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown deployment profile {key!r}; "
            f"valid profiles: {sorted(DEPLOYMENT_PROFILES)}"
        ) from exc
