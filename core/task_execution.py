"""Execute one chosen task and produce its authoritative physical observation.

The scheduler may estimate several actions, but :class:`TaskExecutionRuntime`
runs only the selected one. Its stages are: access wait, route construction,
packet transmission, compute execution, then delay/energy/cost accounting. The
immutable result is consumed by reward, learning, batteries, status, and reports.

How to extend: change packet/channel behavior in ``network/``, physical formulas
in ``metrics/``, and tunable values in ``config/``. This orchestrator should only
connect those components. See ``docs/PACKET_EXECUTION_GUIDE.md`` first.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from types import MappingProxyType, SimpleNamespace
from typing import Mapping

from config.config import SERVER_CONFIG
from config.power import POWER_PROFILES
from config.resource_config import LEGACY_V1_RESOURCE_CONVERSION
from config.tariffs import TARIFF_PROFILES
from core.network_adapter import (
    LegacyUnitBoundary,
    NetworkTaskAdapter,
    TaskNetworkExecution,
)
from core.network_runtime import (
    DynamicAccessRouteBuilder,
    RuntimeHopParameterBuilder,
    build_network_engine,
)
from metrics.cost import (
    AccountingPerspective,
    CostMeasurement,
    aggregate_cost_lines,
    measure_cost,
)
from metrics.delay import TaskDelayBreakdown, calculate_task_delay
from metrics.calculator import TaskMetrics, compose_task_metrics
from metrics.energy import (
    TaskEnergyBreakdown,
    calculate_task_energy,
    compute_energy,
    incremental_compute_energy,
)
from entities.server import ServerQueueVisit
from network import DeliveryStatus, Medium, NetworkEngine, PhysicalTopology, Position3D


def _nonnegative(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _ratio(name: str, value: float) -> float:
    result = _nonnegative(name, value)
    if result > 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    return result


# Backward-compatible import name. The calculation and data now live together
# in metrics.delay; this module only orchestrates the selected task execution.
RealizedDelay = TaskDelayBreakdown
RealizedEnergy = TaskEnergyBreakdown


@dataclass(frozen=True, slots=True)
class RealizedTaskExecution:
    """Single immutable result for one chosen task execution.

    This is the hand-off between physical execution and the scheduler lifecycle.
    It carries timing, delivery, packet/byte counts, energy, cost completeness,
    and exact per-server battery debits.
    """

    task_id: str
    network_status: DeliveryStatus | None
    application_completed: bool
    deadline_missed: bool
    started_at_ms: float
    finished_at_ms: float
    metrics: TaskMetrics
    payload_bytes: int
    on_wire_bytes: int
    packet_count: int
    packet_hop_count: int
    server_battery_debits_j: Mapping[str, float]
    network_execution: TaskNetworkExecution | None = None
    failure_reason: str | None = None
    server_queue_visit: ServerQueueVisit | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.metrics, TaskMetrics):
            raise ValueError("metrics must be a TaskMetrics")
        start = _nonnegative("started_at_ms", self.started_at_ms)
        finish = _nonnegative("finished_at_ms", self.finished_at_ms)
        if finish < start:
            raise ValueError("finished_at_ms cannot precede started_at_ms")
        if not isclose(finish - start, self.delay.total_ms, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("execution timeline must match total delay")
        for name in ("payload_bytes", "on_wire_bytes", "packet_count", "packet_hop_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        debits = dict(self.server_battery_debits_j)
        if any(not isinstance(key, str) or not key.strip() for key in debits):
            raise ValueError("server battery debit IDs must be non-empty strings")
        for server_id, value in debits.items():
            debits[server_id] = _nonnegative(
                f"server_battery_debits_j[{server_id!r}]", value
            )
        object.__setattr__(self, "server_battery_debits_j", MappingProxyType(debits))
        if self.application_completed and self.network_status not in (
            None,
            DeliveryStatus.DELIVERED,
        ):
            raise ValueError("a completed application cannot have failed network delivery")
        if not self.application_completed and not self.failure_reason:
            raise ValueError("an incomplete application requires a failure reason")

    @property
    def delay(self) -> RealizedDelay:
        """Return the canonical task delay without recalculating it."""

        return self.metrics.delay

    @property
    def energy(self) -> RealizedEnergy:
        """Return the canonical task energy without recalculating it."""

        return self.metrics.energy

    @property
    def operator_cost(self) -> CostMeasurement:
        """Return the canonical operator-cost measurement."""

        return self.metrics.operator_cost

    @property
    def consumer_price(self) -> CostMeasurement:
        """Return the canonical consumer-price measurement."""

        return self.metrics.consumer_price

    @property
    def operator_cost_total(self) -> float | None:
        """Return complete operator cost, or ``None`` when it is incomplete."""

        if not self.operator_cost.complete:
            return None
        return self.operator_cost.snapshot.total_unrounded_cost

    @property
    def consumer_price_total(self) -> float | None:
        """Return complete consumer price, or ``None`` when it is incomplete."""

        if not self.consumer_price.complete:
            return None
        return self.consumer_price.snapshot.total_unrounded_cost


@dataclass(frozen=True, slots=True)
class _RemoteEnergyAccounting:
    """Internal bundle passed from energy accounting to result construction."""

    realized_energy: RealizedEnergy
    server_battery_debits_j: Mapping[str, float]
    access_wire_bytes: int
    backbone_wire_bytes: int


_COMPUTE_PROFILE_BY_TIER = {
    "LOCAL_DEVICE": "onboard_compute",
    "MEC": "mec_compute",
    "METRO": "metro_compute",
    "CLOUD": "cloud_compute",
    "UAV_BS": "uav_bs_compute",
}

_SERVER_CONFIG_KEY_BY_TIER = {
    "LOCAL_DEVICE": "Onboard",
    "MEC": "MEC",
    "METRO": "Metro",
    "CLOUD": "Cloud",
    "UAV_BS": "UAV_BS",
}


class TaskExecutionRuntime:
    """Orchestrate one selected local or remote task from start to observation.

    One instance is reused for a simulation run so devices share the same packet
    queues and ledger. The class does not choose the server or mutate scheduler
    policy state.
    """

    def __init__(
        self,
        topology: PhysicalTopology,
        *,
        experiment_seed: int | str = 0,
        engine: NetworkEngine | None = None,
        units: LegacyUnitBoundary | None = None,
        power_profiles: Mapping[str, Mapping[str, object]] = POWER_PROFILES,
        tariff_profiles: Mapping[str, Mapping[str, object]] = TARIFF_PROFILES,
    ) -> None:
        if not isinstance(topology, PhysicalTopology):
            raise ValueError("topology must be a PhysicalTopology")
        self._topology = topology
        self._units = units or LegacyUnitBoundary(bytes_per_legacy_kb=1000)
        self._engine = engine or build_network_engine(
            topology, experiment_seed=experiment_seed
        )
        self._adapter = NetworkTaskAdapter(engine=self._engine, units=self._units)
        self._routes = DynamicAccessRouteBuilder(topology)
        self._parameters = RuntimeHopParameterBuilder(
            topology, power_profiles=power_profiles
        )
        self._power_profiles = {
            key: dict(value) for key, value in power_profiles.items()
        }
        self._tariff_profiles = tariff_profiles

    @property
    def engine(self) -> NetworkEngine:
        """Expose the run's shared packet engine for diagnostics and snapshots."""

        return self._engine

    @staticmethod
    def _zero_cost(perspective: AccountingPerspective) -> CostMeasurement:
        return CostMeasurement(
            accounting_perspective=perspective,
            complete=True,
            snapshot=aggregate_cost_lines(
                (), accounting_perspective=perspective, currency_code="USD"
            ),
        )

    @staticmethod
    def _incomplete_consumer_price(reason: str) -> CostMeasurement:
        return CostMeasurement(
            accounting_perspective=AccountingPerspective.CONSUMER_PRICE,
            complete=False,
            snapshot=None,
            incomplete_reason=reason,
        )

    def _task_payload_bytes(self, task: object) -> int:
        """Return configured input bytes, falling back to the legacy KB boundary."""

        explicit_bytes = getattr(task, "input_payload_bytes", None)
        if explicit_bytes is not None:
            if isinstance(explicit_bytes, bool) or not isinstance(explicit_bytes, int):
                raise ValueError("task.input_payload_bytes must be an integer")
            if explicit_bytes < 0:
                raise ValueError("task.input_payload_bytes must be non-negative")
            return explicit_bytes
        return self._units.kilobytes_to_bytes(task.data_size_kb)

    def _consumer_compute_price(
        self,
        task: object,
        *,
        compute_tier: str,
        compute_completed: bool,
    ) -> CostMeasurement:
        """Price delivered compute using reference-vCPU seconds, never raw units."""

        work = getattr(task, "resource_demand", None)
        if work is None:
            work = LEGACY_V1_RESOURCE_CONVERSION.work_from_legacy(
                cpu_demand=float(getattr(task, "cpu_demand", 0.0) or 0.0),
                memory_demand=float(getattr(task, "memory_demand", 0.0) or 0.0),
                storage_demand=float(getattr(task, "storage_demand", 0.0) or 0.0),
            )
        cpu_seconds = (
            LEGACY_V1_RESOURCE_CONVERSION.cpu_seconds_for(work)
            if compute_completed
            else 0.0
        )
        tariff_id = (
            "cloud_compute_service"
            if compute_tier == "CLOUD"
            else "edge_compute_service"
        )
        return measure_cost(
            {tariff_id: cpu_seconds},
            self._tariff_profiles,
            accounting_perspective=AccountingPerspective.CONSUMER_PRICE,
        )

    @staticmethod
    def _tier(server: object) -> str:
        name = str(getattr(server, "name", "") or "")
        if name.startswith("LocalDevice"):
            return "LOCAL_DEVICE"
        tier = str(getattr(server, "tier", "") or "").upper()
        if tier in _COMPUTE_PROFILE_BY_TIER:
            return tier
        for candidate in ("UAV_BS", "MEC", "METRO", "CLOUD"):
            if name.upper().startswith(candidate):
                return candidate
        raise ValueError(f"cannot map server {name!r} to a compute power profile")

    @staticmethod
    def _tier_constant_delay_s(compute_tier: str) -> float:
        """Read the existing 1.1 tier latency constant and convert ms to s."""

        try:
            config_key = _SERVER_CONFIG_KEY_BY_TIER[compute_tier]
            latency_ms = SERVER_CONFIG[config_key]["latency"]
        except KeyError as exc:
            raise ValueError(
                f"missing latency configuration for compute tier {compute_tier!r}"
            ) from exc
        return _nonnegative(
            f"SERVER_CONFIG[{config_key!r}]['latency']", float(latency_ms)
        ) / 1000.0

    @staticmethod
    def _channel_results(
        network: TaskNetworkExecution,
    ) -> tuple:
        """Return the exact per-attempt channel observations used for delivery."""

        return tuple(
            attempt.channel_result
            for packet_route in network.transmission.packet_routes
            for hop_result in packet_route.hop_transmissions
            for attempt in hop_result.attempts
        )

    def _local_execution(
        self,
        task: object,
        *,
        current_time_ms: float,
        processing_duration_ms: float,
        utilization_after_ratio: float,
    ) -> RealizedTaskExecution:
        """Execute local compute with no route, packets, or network energy."""

        duration_ms = _nonnegative("processing_duration_ms", processing_duration_ms)
        energy = compute_energy(
            self._power_profiles["onboard_compute"],
            duration_s=duration_ms / 1000.0,
            utilization_ratio=_ratio(
                "utilization_after_ratio", utilization_after_ratio
            ),
        )
        realized_energy = calculate_task_energy(
            device_tx_energy_j=0.0,
            device_rx_energy_j=0.0,
            device_wait_energy_j=0.0,
            infrastructure_network_energy_j=0.0,
            compute_it_energy_j=energy.it_energy_j,
            facility_overhead_energy_j=energy.facility_overhead_energy_j,
            local_execution=True,
        )
        delay = calculate_task_delay(
            processing_delay_s=duration_ms / 1000.0,
            tier_constant_delay_s=self._tier_constant_delay_s("LOCAL_DEVICE"),
        )
        metrics = compose_task_metrics(
            channel_results=(),
            delay=delay,
            energy=realized_energy,
            operator_cost=self._zero_cost(AccountingPerspective.OPERATOR_COST),
            consumer_price=self._zero_cost(AccountingPerspective.CONSUMER_PRICE),
        )
        deadline = getattr(task, "deadline_ms", None)
        missed = deadline is not None and delay.total_ms > float(deadline)
        return RealizedTaskExecution(
            task_id=str(getattr(task, "id", "")),
            network_status=None,
            application_completed=True,
            deadline_missed=missed,
            started_at_ms=current_time_ms,
            finished_at_ms=current_time_ms + delay.total_ms,
            metrics=metrics,
            payload_bytes=self._task_payload_bytes(task),
            on_wire_bytes=0,
            packet_count=0,
            packet_hop_count=0,
            server_battery_debits_j={},
        )

    def _network_energy_and_debits(
        self,
        execution: TaskNetworkExecution,
        *,
        processing_server_id: str,
        compute_energy_j: float,
    ) -> tuple[float, float, float, dict[str, float], int, int]:
        device_tx_j = 0.0
        device_rx_j = 0.0
        infrastructure_j = 0.0
        debits: dict[str, float] = {}
        access_wire_bytes = 0
        backbone_wire_bytes = 0
        route = execution.transmission.route
        for packet_route in execution.transmission.packet_routes:
            for index, hop_result in enumerate(packet_route.hop_transmissions):
                outcome = hop_result.outcome
                resolved_hop = route.hops[index]
                if index == 0:
                    device_tx_j += outcome.tx_energy_j
                    device_rx_j += 0.0
                    infrastructure_j += outcome.rx_energy_j + outcome.transport_energy_j
                    access_wire_bytes += outcome.on_wire_bytes
                    receiver_id = resolved_hop.hop.destination_node_id
                    debits[receiver_id] = debits.get(receiver_id, 0.0) + outcome.rx_energy_j
                else:
                    infrastructure_j += (
                        outcome.tx_energy_j
                        + outcome.rx_energy_j
                        + outcome.transport_energy_j
                    )
                    backbone_wire_bytes += outcome.on_wire_bytes
                    if resolved_hop.link.medium is Medium.RADIO:
                        source_id = resolved_hop.hop.source_node_id
                        destination_id = resolved_hop.hop.destination_node_id
                        debits[source_id] = debits.get(source_id, 0.0) + outcome.tx_energy_j
                        debits[destination_id] = debits.get(destination_id, 0.0) + outcome.rx_energy_j
        debits[processing_server_id] = (
            debits.get(processing_server_id, 0.0) + compute_energy_j
        )
        return (
            device_tx_j,
            device_rx_j,
            infrastructure_j,
            debits,
            access_wire_bytes,
            backbone_wire_bytes,
        )

    def _access_deadline_expiry(
        self,
        task: object,
        *,
        current_time_ms: float,
        deadline_ms: float,
        payload_bytes: int,
        handover_delay_s: float,
        handover_interruption_s: float,
        coverage_outage_duration_s: float,
    ) -> RealizedTaskExecution:
        """Return the zero-packet result when access consumes the deadline."""

        delay = calculate_task_delay(
            handover_delay_s=handover_delay_s,
            handover_interruption_s=handover_interruption_s,
            coverage_outage_duration_s=coverage_outage_duration_s,
            access_observation_limit_s=deadline_ms / 1000.0,
        )
        device_wait_energy_j = (
            float(self._power_profiles["device_radio_default"]["idle_power_w"])
            * deadline_ms
            / 1000.0
        )
        energy = calculate_task_energy(
            device_tx_energy_j=0.0,
            device_rx_energy_j=0.0,
            device_wait_energy_j=device_wait_energy_j,
            infrastructure_network_energy_j=0.0,
            compute_it_energy_j=0.0,
            facility_overhead_energy_j=0.0,
            local_execution=False,
        )
        metrics = compose_task_metrics(
            channel_results=(),
            delay=delay,
            energy=energy,
            operator_cost=self._zero_cost(AccountingPerspective.OPERATOR_COST),
            consumer_price=self._zero_cost(AccountingPerspective.CONSUMER_PRICE),
        )
        return RealizedTaskExecution(
            task_id=str(getattr(task, "id", "")),
            network_status=DeliveryStatus.EXPIRED,
            application_completed=False,
            deadline_missed=True,
            started_at_ms=current_time_ms,
            finished_at_ms=current_time_ms + deadline_ms,
            metrics=metrics,
            payload_bytes=payload_bytes,
            on_wire_bytes=0,
            packet_count=0,
            packet_hop_count=0,
            server_battery_debits_j={},
            failure_reason="access_unavailable_until_deadline",
        )

    def _transmit_remote_task(
        self,
        task: object,
        *,
        destination_node_id: str,
        source_position: Position3D,
        access_node_id: str,
        position_overrides: Mapping[str, Position3D] | None,
        network_start_time_ms: float,
        remaining_deadline_ms: float | None,
    ) -> TaskNetworkExecution:
        """Build the declared route and execute the task's packet transfer."""

        route = self._routes.build(
            source_node_id=(
                f"device:{getattr(task, 'device_id', getattr(task, 'entity_id', task.id))}"
            ),
            source_position=source_position,
            access_node_id=access_node_id,
            destination_node_id=destination_node_id,
            position_overrides=position_overrides,
        )
        hop_parameters = self._parameters.build(
            route,
            source_position=source_position,
            position_overrides=position_overrides,
            access_interference_dbm=getattr(task, "interference_dbm", None),
        )
        network_task = SimpleNamespace(
            id=str(getattr(task, "id", "")),
            data_size_kb=task.data_size_kb,
            input_payload_bytes=self._task_payload_bytes(task),
            deadline_ms=remaining_deadline_ms,
            service_class=str(getattr(task, "service_class", "") or "best_effort"),
            application_type=str(
                getattr(task, "application_type", "") or "generic"
            ),
        )
        return self._adapter.execute(
            network_task,
            route,
            current_time_ms=network_start_time_ms,
            hop_parameters=hop_parameters,
        )

    def _compute_energy_after_delivery(
        self,
        *,
        network_delivered: bool,
        processing_duration_ms: float,
        compute_tier: str,
        utilization_before_ratio: float,
        utilization_after_ratio: float,
    ) -> tuple[float, float, float]:
        """Return actual processing ms, IT joules, and facility joules."""

        if not network_delivered:
            return 0.0, 0.0, 0.0
        compute = incremental_compute_energy(
            self._power_profiles[_COMPUTE_PROFILE_BY_TIER[compute_tier]],
            duration_s=processing_duration_ms / 1000.0,
            utilization_before_ratio=utilization_before_ratio,
            utilization_after_ratio=utilization_after_ratio,
        )
        return (
            processing_duration_ms,
            compute.incremental_it_energy_j,
            compute.facility_overhead_energy_j,
        )

    def _account_remote_energy(
        self,
        network: TaskNetworkExecution,
        *,
        processing_server_id: str,
        pre_access_wait_ms: float,
        server_queue_wait_ms: float,
        processing_duration_ms: float,
        compute_it_energy_j: float,
        facility_overhead_energy_j: float,
    ) -> _RemoteEnergyAccounting:
        """Combine observed packet energy, device waiting, and compute energy."""

        compute_total_energy_j = compute_it_energy_j + facility_overhead_energy_j
        (
            device_tx_energy_j,
            device_rx_energy_j,
            infrastructure_network_energy_j,
            server_battery_debits_j,
            access_wire_bytes,
            backbone_wire_bytes,
        ) = self._network_energy_and_debits(
            network,
            processing_server_id=processing_server_id,
            compute_energy_j=compute_total_energy_j,
        )
        access_active_s = sum(
            (
                attempt.reservation.serialization_delay_s
                if attempt.reservation is not None
                else attempt.ended_at_s - attempt.channel_evaluated_at_s
            )
            for packet_route in network.transmission.packet_routes
            for attempt in packet_route.hop_transmissions[0].attempts
        )
        total_duration_ms = (
            pre_access_wait_ms
            + network.network_elapsed_s * 1000.0
            + server_queue_wait_ms
            + processing_duration_ms
        )
        device_wait_s = max(0.0, total_duration_ms / 1000.0 - access_active_s)
        device_wait_energy_j = (
            float(self._power_profiles["device_radio_default"]["idle_power_w"])
            * device_wait_s
        )
        return _RemoteEnergyAccounting(
            realized_energy=calculate_task_energy(
                device_tx_energy_j=device_tx_energy_j,
                device_rx_energy_j=device_rx_energy_j,
                device_wait_energy_j=device_wait_energy_j,
                infrastructure_network_energy_j=infrastructure_network_energy_j,
                compute_it_energy_j=compute_it_energy_j,
                facility_overhead_energy_j=facility_overhead_energy_j,
                local_execution=False,
            ),
            server_battery_debits_j=server_battery_debits_j,
            access_wire_bytes=access_wire_bytes,
            backbone_wire_bytes=backbone_wire_bytes,
        )

    @staticmethod
    def _network_failure_reason(network: TaskNetworkExecution) -> str | None:
        """Return the last observed non-delivery reason, if delivery failed."""

        if network.status is DeliveryStatus.DELIVERED:
            return None
        terminal_failure = max(
            (
                hop_result.outcome
                for packet_route in network.transmission.packet_routes
                for hop_result in packet_route.hop_transmissions
                if hop_result.outcome.status is not DeliveryStatus.DELIVERED
            ),
            key=lambda outcome: outcome.ended_at_s,
            default=None,
        )
        return (
            terminal_failure.failure_reason
            if terminal_failure is not None
            else network.status.value
        )

    def execute(
        self,
        task: object,
        server: object,
        *,
        current_time_ms: float,
        processing_duration_ms: float,
        utilization_before_ratio: float,
        utilization_after_ratio: float,
        source_position: Position3D,
        access_node_id: str | None,
        position_overrides: Mapping[str, Position3D] | None = None,
    ) -> RealizedTaskExecution:
        """Execute the chosen task and return an immutable realized result.

        Times use legacy milliseconds at this boundary; positions use metres and
        utilization values use ratios in ``[0, 1]``. The method raises
        ``ValueError`` for invalid units, topology access, profiles, or server
        types. Local execution bypasses the network explicitly.
        """

        execution_start_ms = _nonnegative("current_time_ms", current_time_ms)
        requested_processing_ms = _nonnegative(
            "processing_duration_ms", processing_duration_ms
        )
        utilization_before = _ratio(
            "utilization_before_ratio", utilization_before_ratio
        )
        utilization_after = _ratio(
            "utilization_after_ratio", utilization_after_ratio
        )
        if utilization_after < utilization_before:
            raise ValueError("utilization_after_ratio cannot be below utilization_before_ratio")
        compute_tier = self._tier(server)

        # Local execution deliberately skips route construction and packet
        # accounting. This makes "no network was used" explicit in the result.
        if compute_tier == "LOCAL_DEVICE":
            return self._local_execution(
                task,
                current_time_ms=execution_start_ms,
                processing_duration_ms=requested_processing_ms,
                utilization_after_ratio=utilization_after,
            )

        if not isinstance(access_node_id, str) or not access_node_id.strip():
            raise ValueError("remote execution requires a non-empty access_node_id")
        if not isinstance(source_position, Position3D):
            raise ValueError("source_position must be a Position3D")

        payload_bytes = self._task_payload_bytes(task)
        handover_delay_s = _nonnegative(
            "handover_delay_ms",
            float(getattr(task, "handover_delay_ms", 0.0) or 0.0),
        ) / 1000.0
        handover_interruption_s = _nonnegative(
            "handover_interruption_ms",
            float(getattr(task, "handover_interruption_ms", 0.0) or 0.0),
        ) / 1000.0
        coverage_outage_duration_s = 0.0
        if bool(getattr(task, "coverage_outage_flag", False)):
            coverage_outage_duration_s = _nonnegative(
                "coverage_outage_duration_ms",
                float(getattr(task, "coverage_outage_duration_ms", 0.0) or 0.0),
            ) / 1000.0

        access_delay = calculate_task_delay(
            handover_delay_s=handover_delay_s,
            handover_interruption_s=handover_interruption_s,
            coverage_outage_duration_s=coverage_outage_duration_s,
        )
        pre_access_wait_ms = access_delay.pre_access_wait_ms
        task_deadline = getattr(task, "deadline_ms", None)
        deadline_ms = None if task_deadline is None else _nonnegative(
            "task.deadline_ms", float(task_deadline)
        )
        if deadline_ms is not None and pre_access_wait_ms >= deadline_ms:
            return self._access_deadline_expiry(
                task,
                current_time_ms=execution_start_ms,
                deadline_ms=deadline_ms,
                payload_bytes=payload_bytes,
                handover_delay_s=handover_delay_s,
                handover_interruption_s=handover_interruption_s,
                coverage_outage_duration_s=coverage_outage_duration_s,
            )

        destination_node_id = str(getattr(server, "name", "") or "")
        remaining_deadline_ms = (
            None
            if deadline_ms is None
            else max(0.0, deadline_ms - pre_access_wait_ms)
        )
        network_execution = self._transmit_remote_task(
            task,
            destination_node_id=destination_node_id,
            source_position=source_position,
            access_node_id=access_node_id,
            position_overrides=position_overrides,
            network_start_time_ms=execution_start_ms + pre_access_wait_ms,
            remaining_deadline_ms=remaining_deadline_ms,
        )
        (
            actual_processing_ms,
            compute_it_energy_j,
            facility_overhead_energy_j,
        ) = self._compute_energy_after_delivery(
            network_delivered=(
                network_execution.status is DeliveryStatus.DELIVERED
            ),
            processing_duration_ms=requested_processing_ms,
            compute_tier=compute_tier,
            utilization_before_ratio=utilization_before,
            utilization_after_ratio=utilization_after,
        )
        # The task joins the server queue when its upload finishes. Without a
        # queue, processing starts at once under the congestion multiplier.
        compute_queue = getattr(server, "compute_queue", None)
        queue_visit = None
        if compute_queue is not None and network_execution.status is DeliveryStatus.DELIVERED:
            queue_visit = compute_queue.join(
                execution_start_ms
                + pre_access_wait_ms
                + network_execution.network_elapsed_s * 1000.0,
                actual_processing_ms,
                getattr(task, "priority", 2),
            )
        server_queue_wait_ms = 0.0 if queue_visit is None else queue_visit.wait_ms
        energy_accounting = self._account_remote_energy(
            network_execution,
            processing_server_id=destination_node_id,
            pre_access_wait_ms=pre_access_wait_ms,
            server_queue_wait_ms=server_queue_wait_ms,
            processing_duration_ms=actual_processing_ms,
            compute_it_energy_j=compute_it_energy_j,
            facility_overhead_energy_j=facility_overhead_energy_j,
        )
        delay = calculate_task_delay(
            critical_packet_delay=network_execution.critical_packet_delay,
            route=network_execution.transmission.route,
            network_elapsed_s=network_execution.network_elapsed_s,
            handover_delay_s=handover_delay_s,
            handover_interruption_s=handover_interruption_s,
            coverage_outage_duration_s=coverage_outage_duration_s,
            tier_constant_delay_s=self._tier_constant_delay_s(compute_tier),
            processing_delay_s=actual_processing_ms / 1000.0,
            server_queue_delay_s=server_queue_wait_ms / 1000.0,
        )
        grid_energy_j = (
            energy_accounting.realized_energy.infrastructure_network_energy_j
            + compute_it_energy_j
            + facility_overhead_energy_j
        )
        operator_cost = measure_cost(
            {
                "grid_electricity": grid_energy_j,
                "radio_access_transport": float(
                    energy_accounting.access_wire_bytes
                ),
                "metro_backhaul_transport": float(
                    energy_accounting.backbone_wire_bytes
                ),
            },
            self._tariff_profiles,
            accounting_perspective=AccountingPerspective.OPERATOR_COST,
        )
        consumer_price = self._consumer_compute_price(
            task,
            compute_tier=compute_tier,
            compute_completed=network_execution.status is DeliveryStatus.DELIVERED,
        )
        application_completed = (
            network_execution.status is DeliveryStatus.DELIVERED
        )
        deadline_missed = deadline_ms is not None and delay.total_ms > deadline_ms
        metrics = compose_task_metrics(
            channel_results=self._channel_results(network_execution),
            delay=delay,
            energy=energy_accounting.realized_energy,
            operator_cost=operator_cost,
            consumer_price=consumer_price,
        )
        return RealizedTaskExecution(
            task_id=str(getattr(task, "id", "")),
            network_status=network_execution.status,
            application_completed=application_completed,
            deadline_missed=deadline_missed or not application_completed,
            started_at_ms=execution_start_ms,
            finished_at_ms=execution_start_ms + delay.total_ms,
            metrics=metrics,
            payload_bytes=payload_bytes,
            on_wire_bytes=network_execution.on_wire_bytes,
            packet_count=network_execution.packet_count,
            packet_hop_count=network_execution.packet_hop_count,
            server_battery_debits_j=energy_accounting.server_battery_debits_j,
            network_execution=network_execution,
            failure_reason=self._network_failure_reason(network_execution),
            server_queue_visit=queue_visit,
        )


__all__ = (
    "RealizedDelay",
    "RealizedEnergy",
    "RealizedTaskExecution",
    "TaskExecutionRuntime",
)
