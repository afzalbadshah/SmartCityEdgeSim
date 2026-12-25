"""Immutable packet/link templates for current and IMT-2030 experiments.

These are reproducible research defaults, not calibrated deployment claims.
Network/transport headers are IPv6 + UDP. The fixed NR link overhead is an
explicit approximation because real PDCP/RLC/MAC/PHY overhead depends on bearer,
segmentation and transport-block scheduling. Fibre serialization includes the
Ethernet header/FCS plus preamble and inter-frame-gap byte-time equivalents.
"""

from config._provenance import deep_freeze, provenance


_P_RADIO = provenance(
    "RFC 8200 + RFC 768 + configurable NR PDU overhead proxy",
    source_uri="https://www.rfc-editor.org/rfc/rfc8200",
    source_version="IPv6/UDP baseline; SmartCityEdgeSim fixed NR proxy v1",
    validity_notes=(
        "IPv6=40 B, UDP=8 B; 8 B radio header + 3 B trailer is an experimental "
        "fixed proxy, not a full bearer/transport-block model"
    ),
    maturity="experimental",
)
_P_ETHERNET = provenance(
    "IEEE 802.3 Ethernet framing + RFC 8200/RFC 768",
    source_uri="https://standards.ieee.org/ieee/802.3/7071/",
    source_version="802.3 Ethernet / IPv6 / UDP baseline",
    validity_notes=(
        "Jumbo IP MTU scenario; 38 B link occupancy counts 14 B MAC header, "
        "4 B FCS, 8 B preamble/SFD and 12 B inter-frame-gap equivalent"
    ),
    maturity="experimental",
)


def _radio(profile_id, band, generation, nominal_bit_rate_bps, technology="NR"):
    return {
        "profile_id": profile_id,
        "technology": technology,
        "generation": generation,
        "band": band,
        "network_mtu_bytes": 1_500,
        "nominal_bit_rate_bps": float(nominal_bit_rate_bps),
        "propagation_speed_m_s": 299_792_458.0,
        "shared_resource_id": f"template:{profile_id}",
        "channel_model_id": "sixg-v1",
        "queue_capacity_bytes": 0,
        "header_stack": {
            "network_header_bytes": 40,
            "transport_header_bytes": 8,
            "security_overhead_bytes": 0,
            "telemetry_overhead_bytes": 0,
            "link_header_bytes": 8,
            "link_trailer_bytes": 3,
        },
        "provenance": _P_RADIO,
    }


def _fibre(profile_id, nominal_bit_rate_bps):
    return {
        "profile_id": profile_id,
        "technology": "Ethernet over fibre",
        "generation": "reference",
        "band": "wired",
        "network_mtu_bytes": 9_000,
        "nominal_bit_rate_bps": float(nominal_bit_rate_bps),
        "propagation_speed_m_s": 200_000_000.0,
        "shared_resource_id": f"template:{profile_id}",
        "channel_model_id": "fixed-rate-wired-v1",
        "queue_capacity_bytes": 0,
        "header_stack": {
            "network_header_bytes": 40,
            "transport_header_bytes": 8,
            "security_overhead_bytes": 0,
            "telemetry_overhead_bytes": 0,
            "link_header_bytes": 22,
            "link_trailer_bytes": 16,
        },
        "provenance": _P_ETHERNET,
    }


_RAW_LINK_PROFILES = {
    "nr-fr1-access": _radio("nr-fr1-access", "FR1", "5G", 20.0e6),
    "nr-fr1-air": _radio("nr-fr1-air", "FR1", "5G/6G aerial", 20.0e6),
    "nr-fr3-access": _radio("nr-fr3-access", "FR3", "6G", 100.0e6),
    "nr-mmwave-access": _radio("nr-mmwave-access", "mmWave", "6G", 400.0e6),
    "nr-subthz-access": _radio("nr-subthz-access", "subTHz", "6G", 2.0e9),
    "nr-mmwave-backhaul": _radio(
        "nr-mmwave-backhaul",
        "mmWave",
        "5G/6G aerial backhaul",
        1.3e9,
        technology="directional NR backhaul",
    ),
    "fibre-backhaul": _fibre("fibre-backhaul", 10.0e9),
    "fibre-core": _fibre("fibre-core", 100.0e9),
}

LINK_PROFILES = deep_freeze(_RAW_LINK_PROFILES)


def get_link_profile(name):
    if name not in LINK_PROFILES:
        raise KeyError(f"Unknown link profile {name!r}. Valid: {sorted(LINK_PROFILES)}")
    return LINK_PROFILES[name]
