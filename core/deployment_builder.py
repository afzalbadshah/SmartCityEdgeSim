"""Compose an explicit access layer on top of a declared physical topology.

The builder keeps the immutable base topology unchanged and returns a derived
mapping containing access-only ground BS nodes plus explicit wired/backhaul routes
to every processing destination.  This is the composition seam between deployment
configuration and the packet engine; it does not invent shortest paths at runtime.

How to extend: add another placement strategy in ``_positions`` and a matching
validated deployment profile.  Every new access point must receive a physical node,
one shared radio resource (created by the normal runtime registry), a compute
anchor, and routes to every action tier that the scheduler can select.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, sqrt
from typing import Mapping

from config.deployment import DeploymentProfile
from entities.access_point import AccessPoint
from network import PhysicalTopology, Position3D


def _thaw(value):
    """Convert the frozen configuration snapshot to mutable containers."""

    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    return value


def _positions(profile: DeploymentProfile, extent: Mapping[str, float]) -> tuple[tuple[float, float], ...]:
    """Return deterministic cell-centre positions in metres."""

    count = profile.ground_bs_count
    if count == 0:
        return ()
    x_min, x_max = float(extent["x_min"]), float(extent["x_max"])
    y_min, y_max = float(extent["y_min"]), float(extent["y_max"])
    columns = max(1, int(ceil(sqrt(count))))
    rows = max(1, int(ceil(count / columns)))
    x_step = (x_max - x_min) / columns
    y_step = (y_max - y_min) / rows
    return tuple(
        (
            x_min + (column + 0.5) * x_step,
            y_min + (row + 0.5) * y_step,
        )
        for row in range(rows)
        for column in range(columns)
        if row * columns + column < count
    )


def _node_map(raw: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    return {str(item["node_id"]): item for item in raw["nodes"]}


def _nearest_mec(x_m: float, y_m: float, nodes: Mapping[str, Mapping[str, object]]) -> str:
    candidates = {
        node_id: item
        for node_id, item in nodes.items()
        if str(item.get("node_kind", "")).lower() == "mec"
    }
    if not candidates:
        raise ValueError("an access deployment requires at least one MEC compute site")
    return min(
        candidates,
        key=lambda node_id: hypot(
            x_m - float(candidates[node_id]["x_m"]),
            y_m - float(candidates[node_id]["y_m"]),
        ),
    )


def _route_by_endpoints(raw: Mapping[str, object]) -> dict[tuple[str, str], Mapping[str, object]]:
    return {
        (str(item["source_node_id"]), str(item["destination_node_id"])): item
        for item in raw["routes"]
    }


def _provenance(raw: Mapping[str, object], profile_id: str) -> Mapping[str, object]:
    """Reuse a declared provenance record without inventing source claims."""

    for item in raw["links"]:
        if item.get("link_profile_id") == profile_id:
            return item["provenance"]
    for item in raw["nodes"]:
        if item.get("profile_id") == profile_id:
            return item["provenance"]
    # The base profile always contains at least one sourced record; this fallback
    # is only for a custom profile whose radio metadata is intentionally reused.
    return raw["nodes"][0]["provenance"]


@dataclass(frozen=True, slots=True)
class DeploymentTopology:
    """Derived topology and runtime access-point objects for one profile."""

    profile_id: str
    mapping: Mapping[str, object]
    access_points: tuple[AccessPoint, ...]


def build_deployed_topology(
    base_profile_id: str,
    base_mapping: Mapping[str, object],
    deployment: DeploymentProfile,
) -> DeploymentTopology:
    """Add access-only ground BSs and explicit routes to a base topology.

    MEC/Metro/Cloud/UAV compute nodes remain exactly those in ``base_mapping``.
    Each generated BS is connected by a declared fibre-backhaul hop to every MEC,
    and routes are composed through the corresponding existing MEC routes.  A
    reverse MEC-to-UAV backhaul hop is added where needed so a ground access point
    can legally reach a UAV compute action as well.
    """

    if not isinstance(deployment, DeploymentProfile):
        raise ValueError("deployment must be a DeploymentProfile")
    raw = _thaw(base_mapping)
    if not isinstance(raw, dict) or not raw.get("nodes") or not raw.get("links"):
        raise ValueError("base topology mapping must contain nodes and links")
    if deployment.ground_bs_count == 0:
        return DeploymentTopology(base_profile_id, raw, ())

    nodes = _node_map(raw)
    extent = raw["coordinate_frame"]["extent_m"]
    locations = _positions(deployment, extent)
    fibre_prov = _provenance(raw, "fibre-backhaul")
    air_prov = _provenance(raw, "nr-mmwave-backhaul")
    routes = _route_by_endpoints(raw)
    mec_ids = [node_id for node_id, item in nodes.items() if str(item.get("node_kind", "")).lower() == "mec"]
    metro_ids = [node_id for node_id, item in nodes.items() if str(item.get("node_kind", "")).lower() == "metro"]
    cloud_ids = [node_id for node_id, item in nodes.items() if str(item.get("node_kind", "")).lower() == "cloud_gateway"]
    uav_ids = [node_id for node_id, item in nodes.items() if str(item.get("node_kind", "")).lower() == "uav_bs"]
    if not mec_ids:
        raise ValueError("ground access deployment requires at least one MEC")

    links = raw["links"]
    route_items = raw["routes"]
    access_points: list[AccessPoint] = []

    def add_route(route_id: str, source: str, destination: str, hop_ids: list[str]) -> None:
        if (source, destination) in routes:
            return
        route_item = {
            "route_id": route_id,
            "source_node_id": source,
            "destination_node_id": destination,
            "hop_ids": hop_ids,
            "provenance": fibre_prov,
        }
        route_items.append(route_item)
        routes[(source, destination)] = route_item

    for index, (x_m, y_m) in enumerate(locations):
        access_id = f"BS_{index + 1}"
        anchor_id = _nearest_mec(x_m, y_m, nodes)
        nodes[access_id] = {
            "node_id": access_id,
            "node_kind": "access_tower",
            "x_m": x_m,
            "y_m": y_m,
            "z_m": float(deployment.ground_bs_height_m),
            "profile_id": deployment.ground_bs_profile_id,
            "provenance": _provenance(raw, deployment.ground_bs_profile_id),
        }
        access_points.append(
            AccessPoint(
                name=access_id,
                index=index,
                x=x_m,
                y=y_m,
                z=float(deployment.ground_bs_height_m),
                profile_id=deployment.ground_bs_profile_id,
                compute_anchor_id=anchor_id,
            )
        )

        mec_hops: dict[str, str] = {}
        for mec_id in mec_ids:
            link_id = f"{access_id}->{mec_id}"
            mec_hops[mec_id] = link_id
            mec_node = nodes[mec_id]
            links.append(
                {
                    "link_id": link_id,
                    "source_node_id": access_id,
                    "destination_node_id": mec_id,
                    "link_profile_id": "fibre-backhaul",
                    "route_distance_m": hypot(
                        x_m - float(mec_node["x_m"]),
                        y_m - float(mec_node["y_m"]),
                    ),
                    "medium": "wired",
                    "provenance": fibre_prov,
                }
            )
            add_route(f"r_{access_id.lower()}_{mec_id.lower()}", access_id, mec_id, [link_id])

        # Compose routes through the MEC's already-declared backbone paths.
        for mec_id in mec_ids:
            first_hop = mec_hops[mec_id]
            for destination_id in (*metro_ids, *cloud_ids):
                base_route = routes.get((mec_id, destination_id))
                if base_route is not None:
                    add_route(
                        f"r_{access_id.lower()}_{destination_id.lower()}",
                        access_id,
                        destination_id,
                        [first_hop, *list(base_route["hop_ids"])],
                    )

        # Ground access to an aerial compute endpoint uses an explicit reverse
        # backhaul hop; no hidden shortest path is introduced.
        for uav_id in uav_ids:
            mec_node = nodes[anchor_id]
            uav_node = nodes[uav_id]
            reverse_id = f"{anchor_id}->{uav_id}::reverse-backhaul"
            if not any(item.get("link_id") == reverse_id for item in links):
                links.append(
                    {
                        "link_id": reverse_id,
                        "source_node_id": anchor_id,
                        "destination_node_id": uav_id,
                        "link_profile_id": "nr-mmwave-backhaul",
                        "route_distance_m": Position3D(
                            float(mec_node["x_m"]), float(mec_node["y_m"]), float(mec_node["z_m"])
                        ).distance_to(
                            Position3D(float(uav_node["x_m"]), float(uav_node["y_m"]), float(uav_node["z_m"]))
                        ),
                        "medium": "radio",
                        "provenance": air_prov,
                    }
                )
            add_route(
                f"r_{access_id.lower()}_{uav_id.lower()}",
                access_id,
                uav_id,
                [mec_hops[anchor_id], reverse_id],
            )

    raw["nodes"] = list(nodes.values())
    raw["links"] = links
    raw["routes"] = route_items
    return DeploymentTopology(
        profile_id=f"{base_profile_id}+{deployment.profile_id}",
        mapping=raw,
        access_points=tuple(access_points),
    )
