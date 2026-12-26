"""
Tariff profiles (Task 33 / R3 — config side, DATA only).

How to extend: to add or change a tariff, edit `TARIFF_PROFILES` (one place); keep
`(price_basis, applicability_scope)` unique and pick the right `accounting_perspective`.

STATUS: sourced configuration DATA; no runtime cost state, no formulas. Codex's
`metrics/cost.py` (R3) computes cost = measured_quantity * one applicable tariff,
applied EXACTLY ONCE (IMPLEMENTATION_CONTRACT.md §14). This file only declares the
immutable tariffs.

Ownership: Claude. Every tariff declares §14 fields: `currency_code`, `price_basis`
(the measured quantity), `price_per_unit`, `applicability_scope`, `effective_version`,
`effective_date`, `rounding_rule` (PRESENTATION ONLY), and `provenance`.

DOUBLE-COUNT GUARD (§14): no two tariffs may share the same `(price_basis,
applicability_scope)` — enforced at import. A consumer picks the single tariff
whose scope matches the measured resource; missing tariff -> INCOMPLETE cost, not
a physical zero. Ledgers keep full float precision; rounding_rule applies only at
the report boundary.

Maturity honesty (§11): only the grid electricity price is dataset-traceable
(EIA); transport/compute prices are pricing-direction estimates (`experimental`).
"""

from config._provenance import deep_freeze
from config._references import cite

CURRENCY = "USD"

# Accounting perspective — an operator's raw cost vs a consumer/service price. A
# cost total must sum within ONE perspective, never across, so electricity embedded
# in a consumer service price is not counted twice (Codex review).
ACCOUNTING_PERSPECTIVES = ("operator_cost", "consumer_price")

# Permitted measured-quantity bases (§14).
PRICE_BASES = (
    "joule",
    "kwh",
    "on_wire_byte",
    "useful_byte",
    "cpu_second",
    "capacity_second",
    "completed_object",
)

# Presentation-only rounding directive (never applied to stored/ledger values).
_ROUND_USD = "half_even_2dp_usd"

# Provenance cited by short id (config/_references.py); notes document each value.
_P_EIA = cite(
    "eia_2024", maturity="experimental", valid_from="2024-01",
    validity_notes=("US commercial average ~0.13 USD/kWh = 3.6e-8 USD/J; a traceable "
                    "price dataset, NOT an applicable technical standard, so experimental"))
_P_AWS_EGRESS = cite(
    "cloud_egress_pricing", maturity="experimental",
    validity_notes=("experimental internal transport-cost proxy on on_wire_byte "
                    "(~0.09 USD/GB = 9e-11 USD/byte); NOT equivalent to public-cloud "
                    "egress billing, which bills billed data volume, not on-wire bytes/retries"))
_P_TRANSPORT_EST = cite(
    "transport_estimate", maturity="experimental",
    validity_notes="access/backhaul per-byte transport; nominal, uncalibrated")
_P_COMPUTE_EST = cite(
    "compute_pricing", maturity="experimental",
    validity_notes="~1-2e-5 USD/CPU-second; cloud cheaper per unit (economies of scale)")


def _tariff(tariff_id, price_basis, price_per_unit, applicability_scope,
            accounting_perspective, effective_version, effective_date, prov,
            rounding_rule=_ROUND_USD, currency_code=CURRENCY):
    if price_basis not in PRICE_BASES:
        raise ValueError(f"price_basis {price_basis!r} not in {PRICE_BASES}")
    if accounting_perspective not in ACCOUNTING_PERSPECTIVES:
        raise ValueError(f"accounting_perspective must be one of {ACCOUNTING_PERSPECTIVES}")
    if not (isinstance(price_per_unit, (int, float)) and price_per_unit >= 0.0):
        raise ValueError("price_per_unit must be a non-negative number")
    return {
        "tariff_id": tariff_id,
        "currency_code": currency_code,
        "price_basis": price_basis,
        "price_per_unit": float(price_per_unit),   # full precision; NOT rounded here
        "applicability_scope": applicability_scope,
        "accounting_perspective": accounting_perspective,
        "effective_version": effective_version,
        "effective_date": effective_date,
        "rounding_rule": rounding_rule,             # presentation only
        "provenance": prov,
    }


_RAW_TARIFFS = {
    # operator_cost perspective: the operator's raw electricity + internal transport.
    "grid_electricity": _tariff(
        "grid_electricity", "joule", 3.6e-8, "grid_electricity",
        "operator_cost", "2024.1", "2024-01", _P_EIA),
    "metro_backhaul_transport": _tariff(
        "metro_backhaul_transport", "on_wire_byte", 3.0e-11, "metro_backhaul_transport",
        "operator_cost", "2024.1", "2024-01", _P_TRANSPORT_EST),
    "radio_access_transport": _tariff(
        "radio_access_transport", "on_wire_byte", 1.0e-11, "radio_access_transport",
        "operator_cost", "2024.1", "2024-01", _P_TRANSPORT_EST),
    # consumer_price perspective: service prices a customer pays (already embed
    # electricity), so they are NEVER summed with operator_cost tariffs.
    "wan_egress_transport": _tariff(
        "wan_egress_transport", "on_wire_byte", 9.0e-11, "wan_egress",
        "consumer_price", "2024.1", "2024-01", _P_AWS_EGRESS),
    "edge_compute_service": _tariff(
        "edge_compute_service", "cpu_second", 2.0e-5, "edge_compute_service",
        "consumer_price", "2024.1", "2024-01", _P_COMPUTE_EST),
    "cloud_compute_service": _tariff(
        "cloud_compute_service", "cpu_second", 1.0e-5, "cloud_compute_service",
        "consumer_price", "2024.1", "2024-01", _P_COMPUTE_EST),
}

# §14 double-count guard: (price_basis, applicability_scope) must be unique.
_seen = {}
for _tid, _t in _RAW_TARIFFS.items():
    _key = (_t["price_basis"], _t["applicability_scope"])
    if _key in _seen:
        raise ValueError(
            f"overlapping tariffs for {_key}: {_seen[_key]!r} and {_tid!r} "
            "would permit cost double counting"
        )
    _seen[_key] = _tid
del _seen, _tid, _t, _key

TARIFF_PROFILES = deep_freeze(_RAW_TARIFFS)

REQUIRED_KEYS = deep_freeze({
    "tariff_id", "currency_code", "price_basis", "price_per_unit",
    "applicability_scope", "accounting_perspective", "effective_version",
    "effective_date", "rounding_rule", "provenance",
})


def get_tariff(name):
    """Return a deep-immutable tariff by id (KeyError lists valid names)."""
    if name not in TARIFF_PROFILES:
        raise KeyError(f"Unknown tariff {name!r}. Valid: {sorted(TARIFF_PROFILES)}")
    return TARIFF_PROFILES[name]


def tariff_ids_by_perspective(perspective):
    """Tariff ids for one accounting perspective. A cost total sums within a single
    perspective only — never across — so a consumer service price (which already
    embeds electricity) is not added to the operator's raw electricity cost."""
    if perspective not in ACCOUNTING_PERSPECTIVES:
        raise ValueError(f"perspective must be one of {ACCOUNTING_PERSPECTIVES}")
    return tuple(sorted(
        tid for tid, t in TARIFF_PROFILES.items()
        if t["accounting_perspective"] == perspective
    ))
