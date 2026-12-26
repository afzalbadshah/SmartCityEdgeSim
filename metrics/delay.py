"""Calculate every simulator delay from observed physical events.

The formulas in this module are deliberately written in engineering order:

1. transmission delay = on-wire bits / achievable bit rate;
2. propagation delay = route distance / propagation speed;
3. packet-hop delay = queue + transmission + propagation + retry/outage waits;
4. task delay = access interruption + network delay + server-queue wait
   (when server queues are enabled) + processing delay.

The wireless achievable rate is calculated once by :mod:`metrics.channel` from
bandwidth, received power, thermal noise, interference and SINR. This module
uses that returned rate; it never invents a second radio-capacity formula.
Shared-link queue reservations, packetization, retries and outages are observed
from the packet engine and are not approximated here.

All stored values use seconds. Millisecond properties exist only for the legacy
scheduler/reporting boundary.

How to extend: add a new delay only when the packet/compute engine records a
physically distinct interval, then add that interval to ``TaskDelayBreakdown``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from network.engine import (
        PacketRouteTransmission,
        PacketTransmissionResult,
        RouteTransmissionResult,
    )
    from network.topology import ResolvedRoute


def _nonnegative(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _positive(name: str, value: float) -> float:
    result = _nonnegative(name, value)
    if result == 0.0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def transmission_delay_s(*, on_wire_bytes: int, achievable_rate_bps: float) -> float:
    """Return transmission time: ``on_wire_bytes * 8 / achievable_rate_bps``."""

    if (
        isinstance(on_wire_bytes, bool)
        or not isinstance(on_wire_bytes, int)
        or on_wire_bytes < 0
    ):
        raise ValueError("on_wire_bytes must be a non-negative integer")
    rate_bps = _positive("achievable_rate_bps", achievable_rate_bps)
    return (on_wire_bytes * 8.0) / rate_bps


def serialization_delay_s(*, data_bytes: int, bit_rate_bps: float) -> float:
    """Compatibility name for :func:`transmission_delay_s`."""

    return transmission_delay_s(
        on_wire_bytes=data_bytes,
        achievable_rate_bps=bit_rate_bps,
    )


def propagation_delay_s(*, distance_m: float, propagation_speed_m_s: float) -> float:
    """Return one-way propagation time for a distance and medium speed."""

    distance = _nonnegative("distance_m", distance_m)
    speed = _positive("propagation_speed_m_s", propagation_speed_m_s)
    return distance / speed


def sum_delay_components_s(*delay_components_s: float) -> float:
    """Return the sum of validated, mutually exclusive delay components."""

    return sum(
        _nonnegative(f"delay_components_s[{index}]", value)
        for index, value in enumerate(delay_components_s)
    )


@dataclass(frozen=True, slots=True)
class PacketDelayBreakdown:
    """Mutually exclusive components of one packet's one-hop elapsed time."""

    queue_delay_s: float
    serialization_delay_s: float
    propagation_delay_s: float
    retry_backoff_s: float
    outage_observation_s: float
    terminal_wait_s: float
    total_delay_s: float

    def __post_init__(self) -> None:
        for name in (
            "queue_delay_s",
            "serialization_delay_s",
            "propagation_delay_s",
            "retry_backoff_s",
            "outage_observation_s",
            "terminal_wait_s",
            "total_delay_s",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        if not isclose(self.component_sum_s, self.total_delay_s, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("delay components must sum to total_delay_s")

    @property
    def component_sum_s(self) -> float:
        """Return the sum of mutually exclusive delay components in seconds."""

        return (
            self.queue_delay_s
            + self.serialization_delay_s
            + self.propagation_delay_s
            + self.retry_backoff_s
            + self.outage_observation_s
            + self.terminal_wait_s
        )


@dataclass(frozen=True, slots=True)
class PacketRouteDelay:
    """Ordered per-hop delay breakdown for one packet route."""

    packet_id: str
    hop_delays: tuple[PacketDelayBreakdown, ...]
    elapsed_delay_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.packet_id, str) or not self.packet_id.strip():
            raise ValueError("packet_id must be a non-empty string")
        object.__setattr__(
            self,
            "elapsed_delay_s",
            _nonnegative("elapsed_delay_s", self.elapsed_delay_s),
        )
        if not isclose(
            sum(item.total_delay_s for item in self.hop_delays),
            self.elapsed_delay_s,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("hop delays must sum to the packet's routed elapsed delay")


@dataclass(frozen=True, slots=True)
class TaskDelayBreakdown:
    """Authoritative 1.1-compatible and observed delay result, in seconds.

    Every stored field is mutually exclusive. Aggregate and millisecond values
    are properties, so downstream code cannot accidentally rebuild the total.
    objective_delay_s preserves the agreed 1.1 scheduler definition:
    propagation + handover + the configured tier constant. Packet queue, retry,
    outage, and terminal waiting remain separate physical observations.
    """

    handover_delay_s: float
    coverage_outage_delay_s: float
    tier_constant_delay_s: float
    wireless_queue_delay_s: float
    wired_queue_delay_s: float
    wireless_transmission_delay_s: float
    wired_transmission_delay_s: float
    wireless_propagation_delay_s: float
    wired_propagation_delay_s: float
    retry_backoff_delay_s: float
    channel_outage_delay_s: float
    terminal_wait_delay_s: float
    processing_delay_s: float
    network_delay_s: float
    total_delay_s: float
    server_queue_delay_s: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "handover_delay_s",
            "coverage_outage_delay_s",
            "tier_constant_delay_s",
            "wireless_queue_delay_s",
            "wired_queue_delay_s",
            "wireless_transmission_delay_s",
            "wired_transmission_delay_s",
            "wireless_propagation_delay_s",
            "wired_propagation_delay_s",
            "retry_backoff_delay_s",
            "channel_outage_delay_s",
            "terminal_wait_delay_s",
            "processing_delay_s",
            "network_delay_s",
            "total_delay_s",
            "server_queue_delay_s",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))

        if not isclose(
            self.calculated_network_delay_s,
            self.network_delay_s,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("network components must sum to network_delay_s")
        if not isclose(
            self.calculated_total_delay_s,
            self.total_delay_s,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "access, tier constant, network, server queue, and processing delays "
                "must sum to total_delay_s"
            )

    @property
    def access_delay_s(self) -> float:
        """Return handover plus non-overlapping coverage-outage time."""

        return self.handover_delay_s + self.coverage_outage_delay_s

    @property
    def queue_delay_s(self) -> float:
        """Return wireless plus wired shared-resource queue waiting."""

        return self.wireless_queue_delay_s + self.wired_queue_delay_s

    @property
    def transmission_delay_s(self) -> float:
        """Return wireless plus wired packet transmission time."""

        return self.wireless_transmission_delay_s + self.wired_transmission_delay_s

    @property
    def propagation_delay_s(self) -> float:
        """Return wireless plus wired one-way propagation time."""

        return self.wireless_propagation_delay_s + self.wired_propagation_delay_s

    @property
    def objective_delay_s(self) -> float:
        """Return propagation + handover + the configured tier constant."""

        return sum_delay_components_s(
            self.propagation_delay_s,
            self.handover_delay_s,
            self.tier_constant_delay_s,
        )

    @property
    def complete_latency_s(self) -> float:
        """Return the 1.1 processing-inclusive latency."""

        return sum_delay_components_s(
            self.objective_delay_s,
            self.transmission_delay_s,
            self.processing_delay_s,
        )

    @property
    def packet_observation_overhead_s(self) -> float:
        """Return physical intervals added by packet execution beyond 1.1."""

        return sum_delay_components_s(
            self.coverage_outage_delay_s,
            self.queue_delay_s,
            self.retry_backoff_delay_s,
            self.channel_outage_delay_s,
            self.terminal_wait_delay_s,
            self.server_queue_delay_s,
        )

    @property
    def observed_complete_latency_s(self) -> float:
        """Return complete latency including packet/access observations."""

        return self.complete_latency_s + self.packet_observation_overhead_s

    @property
    def calculated_network_delay_s(self) -> float:
        """Return the explicit sum of all mutually exclusive network intervals."""

        return sum_delay_components_s(
            self.queue_delay_s,
            self.transmission_delay_s,
            self.propagation_delay_s,
            self.retry_backoff_delay_s,
            self.channel_outage_delay_s,
            self.terminal_wait_delay_s,
        )

    @property
    def calculated_total_delay_s(self) -> float:
        """Return ``access + network + server queue + processing`` in seconds."""

        return sum_delay_components_s(
            self.access_delay_s,
            self.tier_constant_delay_s,
            self.network_delay_s,
            self.server_queue_delay_s,
            self.processing_delay_s,
        )

    # Legacy millisecond names are read-only views of the canonical seconds.
    @property
    def handover_ms(self) -> float:
        """Return the observed handover interruption in milliseconds."""

        return self.handover_delay_s * 1000.0

    @property
    def coverage_outage_ms(self) -> float:
        """Return non-overlapping access-outage time in milliseconds."""

        return self.coverage_outage_delay_s * 1000.0

    @property
    def tier_constant_ms(self) -> float:
        """Return the configured 1.1 processing-tier constant in milliseconds."""

        return self.tier_constant_delay_s * 1000.0

    @property
    def pre_access_wait_ms(self) -> float:
        """Return total handover and access-outage waiting in milliseconds."""

        return self.access_delay_s * 1000.0

    @property
    def wireless_queue_ms(self) -> float:
        """Return wireless-resource queue waiting in milliseconds."""

        return self.wireless_queue_delay_s * 1000.0

    @property
    def wired_queue_ms(self) -> float:
        """Return wired-resource queue waiting in milliseconds."""

        return self.wired_queue_delay_s * 1000.0

    @property
    def queue_ms(self) -> float:
        """Return total shared-resource queue waiting in milliseconds."""

        return self.queue_delay_s * 1000.0

    @property
    def server_queue_ms(self) -> float:
        """Return waiting for a free compute worker in milliseconds."""

        return self.server_queue_delay_s * 1000.0

    @property
    def wireless_transmission_ms(self) -> float:
        """Return wireless packet transmission time in milliseconds."""

        return self.wireless_transmission_delay_s * 1000.0

    @property
    def wired_transmission_ms(self) -> float:
        """Return wired packet transmission time in milliseconds."""

        return self.wired_transmission_delay_s * 1000.0

    @property
    def serialization_ms(self) -> float:
        """Return total transmission time under the legacy CSV name."""

        return self.transmission_delay_s * 1000.0

    @property
    def wireless_serialization_ms(self) -> float:
        """Return wireless transmission time under the legacy CSV name."""

        return self.wireless_transmission_ms

    @property
    def wired_serialization_ms(self) -> float:
        """Return wired transmission time under the legacy CSV name."""

        return self.wired_transmission_ms

    @property
    def wireless_propagation_ms(self) -> float:
        """Return wireless propagation time in milliseconds."""

        return self.wireless_propagation_delay_s * 1000.0

    @property
    def wired_propagation_ms(self) -> float:
        """Return wired propagation time in milliseconds."""

        return self.wired_propagation_delay_s * 1000.0

    @property
    def propagation_ms(self) -> float:
        """Return total route propagation time in milliseconds."""

        return self.propagation_delay_s * 1000.0

    @property
    def retry_backoff_ms(self) -> float:
        """Return time between failed and repeated attempts in milliseconds."""

        return self.retry_backoff_delay_s * 1000.0

    @property
    def outage_observation_ms(self) -> float:
        """Return time spent observing channel outages in milliseconds."""

        return self.channel_outage_delay_s * 1000.0

    @property
    def terminal_wait_ms(self) -> float:
        """Return terminal deadline waiting without service in milliseconds."""

        return self.terminal_wait_delay_s * 1000.0

    @property
    def network_elapsed_ms(self) -> float:
        """Return complete packet-network delay in milliseconds."""

        return self.network_delay_s * 1000.0

    @property
    def processing_ms(self) -> float:
        """Return compute processing delay in milliseconds."""

        return self.processing_delay_s * 1000.0

    @property
    def objective_delay_ms(self) -> float:
        """Return propagation + handover + tier constant in milliseconds."""

        return self.objective_delay_s * 1000.0

    @property
    def complete_latency_ms(self) -> float:
        """Return the 1.1 processing-inclusive latency in milliseconds."""

        return self.complete_latency_s * 1000.0

    @property
    def packet_observation_overhead_ms(self) -> float:
        """Return queue/retry/outage observation overhead in milliseconds."""

        return self.packet_observation_overhead_s * 1000.0

    @property
    def observed_complete_latency_ms(self) -> float:
        """Return the complete observed latency in milliseconds."""

        return self.observed_complete_latency_s * 1000.0

    @property
    def total_ms(self) -> float:
        """Compatibility alias for complete observed latency in milliseconds."""

        return self.total_delay_s * 1000.0


def packet_delay_breakdown(result: PacketTransmissionResult) -> PacketDelayBreakdown:
    """Decompose an engine result without adding tier-latency proxies.

    ``terminal_wait_s`` is the auditable residual for a deadline expiry before a
    service attempt (including the valid zero-attempt case). All other components
    are derived directly from attempt and reservation timestamps.
    """

    from network.engine import PacketTransmissionResult

    if not isinstance(result, PacketTransmissionResult):
        raise ValueError("result must be a PacketTransmissionResult")
    attempts = result.attempts
    queue_delay_s = sum(
        attempt.channel_evaluated_at_s - attempt.requested_at_s
        for attempt in attempts
    )
    serialization_delay_s = sum(
        attempt.reservation.serialization_delay_s
        for attempt in attempts
        if attempt.reservation is not None
    )
    propagation_delay_s = sum(
        attempt.reservation.propagation_delay_s
        for attempt in attempts
        if attempt.reservation is not None
    )
    outage_observation_s = sum(
        attempt.ended_at_s - attempt.channel_evaluated_at_s
        for attempt in attempts
        if attempt.reservation is None
    )
    retry_backoff_s = sum(
        following.requested_at_s - previous.ended_at_s
        for previous, following in zip(attempts, attempts[1:])
    )
    total_delay_s = result.outcome.ended_at_s - result.outcome.started_at_s
    accounted_s = (
        queue_delay_s
        + serialization_delay_s
        + propagation_delay_s
        + retry_backoff_s
        + outage_observation_s
    )
    residual_s = total_delay_s - accounted_s
    if residual_s < -1e-10:
        raise ValueError("attempt timestamps exceed the final outcome duration")
    terminal_wait_s = max(0.0, residual_s)
    return PacketDelayBreakdown(
        queue_delay_s=queue_delay_s,
        serialization_delay_s=serialization_delay_s,
        propagation_delay_s=propagation_delay_s,
        retry_backoff_s=retry_backoff_s,
        outage_observation_s=outage_observation_s,
        terminal_wait_s=terminal_wait_s,
        total_delay_s=total_delay_s,
    )


def packet_route_delay(result: PacketRouteTransmission) -> PacketRouteDelay:
    """Return per-hop delay components for one packet's routed transmission."""

    from network.engine import PacketRouteTransmission

    if not isinstance(result, PacketRouteTransmission):
        raise ValueError("result must be a PacketRouteTransmission")
    if not result.hop_transmissions:
        return PacketRouteDelay(
            packet_id=result.packet_id,
            hop_delays=(),
            elapsed_delay_s=0.0,
        )
    hop_delays = tuple(packet_delay_breakdown(item) for item in result.hop_transmissions)
    elapsed = (
        result.hop_transmissions[-1].outcome.ended_at_s
        - result.hop_transmissions[0].outcome.started_at_s
    )
    return PacketRouteDelay(
        packet_id=result.packet_id,
        hop_delays=hop_delays,
        elapsed_delay_s=elapsed,
    )


def route_completion_delay_s(result: RouteTransmissionResult) -> float | None:
    """Application completion delay for the current ALL-packets rule."""

    from network.engine import RouteTransmissionResult

    if not isinstance(result, RouteTransmissionResult):
        raise ValueError("result must be a RouteTransmissionResult")
    if result.completed_at_s is None:
        return None
    return result.completed_at_s - result.packetization.pdu_set.created_at_s


def calculate_task_delay(
    *,
    critical_packet_delay: PacketRouteDelay | None = None,
    route: ResolvedRoute | None = None,
    network_elapsed_s: float = 0.0,
    handover_delay_s: float = 0.0,
    handover_interruption_s: float = 0.0,
    coverage_outage_duration_s: float = 0.0,
    access_observation_limit_s: float | None = None,
    tier_constant_delay_s: float = 0.0,
    processing_delay_s: float = 0.0,
    server_queue_delay_s: float = 0.0,
) -> TaskDelayBreakdown:
    """Calculate and return the single task-delay value used by the simulator.

    The radio rate already contains bandwidth, noise, interference and SINR.
    This function classifies the observed packet intervals by wireless/wired
    medium and returns one result; callers must not recalculate its totals.
    """

    from network.topology import Medium

    network_elapsed = _nonnegative("network_elapsed_s", network_elapsed_s)
    tier_constant = _nonnegative(
        "tier_constant_delay_s", tier_constant_delay_s
    )
    processing = _nonnegative("processing_delay_s", processing_delay_s)
    server_queue = _nonnegative("server_queue_delay_s", server_queue_delay_s)

    # Handover fields describe the same interruption under two legacy names.
    # Use the longer observation once, then count only outage time beyond it.
    handover = max(
        _nonnegative("handover_delay_s", handover_delay_s),
        _nonnegative("handover_interruption_s", handover_interruption_s),
    )
    coverage_outage = _nonnegative(
        "coverage_outage_duration_s", coverage_outage_duration_s
    )
    observed_access_delay = max(handover, coverage_outage)
    if access_observation_limit_s is not None:
        observed_access_delay = min(
            observed_access_delay,
            _nonnegative("access_observation_limit_s", access_observation_limit_s),
        )
    counted_handover = min(handover, observed_access_delay)
    counted_coverage_outage = observed_access_delay - counted_handover

    wireless_queue = 0.0
    wired_queue = 0.0
    wireless_transmission = 0.0
    wired_transmission = 0.0
    wireless_propagation = 0.0
    wired_propagation = 0.0
    retry_backoff = 0.0
    channel_outage = 0.0
    terminal_wait = 0.0

    if critical_packet_delay is None:
        if route is not None or network_elapsed != 0.0:
            raise ValueError(
                "a route and network delay require a critical_packet_delay"
            )
    else:
        if not isinstance(critical_packet_delay, PacketRouteDelay):
            raise ValueError("critical_packet_delay must be a PacketRouteDelay")
        if route is None:
            raise ValueError("packet delay classification requires a route")
        if len(critical_packet_delay.hop_delays) > len(route.hops):
            raise ValueError("packet delay contains more hops than the route")

        for resolved_hop, hop_delay in zip(
            route.hops, critical_packet_delay.hop_delays
        ):
            if resolved_hop.link.medium is Medium.RADIO:
                wireless_queue += hop_delay.queue_delay_s
                wireless_transmission += hop_delay.serialization_delay_s
                wireless_propagation += hop_delay.propagation_delay_s
            else:
                wired_queue += hop_delay.queue_delay_s
                wired_transmission += hop_delay.serialization_delay_s
                wired_propagation += hop_delay.propagation_delay_s
            retry_backoff += hop_delay.retry_backoff_s
            channel_outage += hop_delay.outage_observation_s
            terminal_wait += hop_delay.terminal_wait_s

    return TaskDelayBreakdown(
        handover_delay_s=counted_handover,
        coverage_outage_delay_s=counted_coverage_outage,
        tier_constant_delay_s=tier_constant,
        wireless_queue_delay_s=wireless_queue,
        wired_queue_delay_s=wired_queue,
        wireless_transmission_delay_s=wireless_transmission,
        wired_transmission_delay_s=wired_transmission,
        wireless_propagation_delay_s=wireless_propagation,
        wired_propagation_delay_s=wired_propagation,
        retry_backoff_delay_s=retry_backoff,
        channel_outage_delay_s=channel_outage,
        terminal_wait_delay_s=terminal_wait,
        processing_delay_s=processing,
        network_delay_s=network_elapsed,
        total_delay_s=sum_delay_components_s(
            counted_handover,
            counted_coverage_outage,
            tier_constant,
            network_elapsed,
            server_queue,
            processing,
        ),
        server_queue_delay_s=server_queue,
    )
