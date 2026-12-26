"""Stateful compute server with physical resource capacities and allocations.

Author: Dr. Afzal Badshah
Department of Software Engineering, University of Sargodha
Website: https://afzalbadshah.com/index.php/afzal-badshah/
LinkedIn: https://www.linkedin.com/in/afzal-badshah-phd-305b03164/
Discussion Forum: resp.afzalbadshah.com

Notes:
- Legacy capacity fields remain available for saved policies and callers.

How to extend: add resource dimensions to ``entities.resources`` first, then
update admission, release, and utilization together in this class.
"""

import math
from bisect import insort
from dataclasses import dataclass

import config.config as cfg
from config.config import WORKLOAD, SERVER_CONFIG, MOBILITY_CONFIG
from mobility.random_waypoint import RandomWaypoint
from config.config import CITY_AREA
from config.resource_config import LEGACY_V1_RESOURCE_CONVERSION
from entities.resources import (
    ComputeCapacity,
    ComputeWork,
    ResourceAllocation,
    bounded_utilization_ratio,
    offered_load_ratio,
)


@dataclass(frozen=True, slots=True)
class ServerQueueVisit:
    """One task's passage through a server queue; times are simulation ms."""

    arrival_ms: float
    start_ms: float
    finish_ms: float
    waiting_by_priority: dict
    queued_workload_ms: float
    estimated_wait_ms: float

    @property
    def wait_ms(self) -> float:
        """Return time spent waiting for a free worker."""

        return self.start_ms - self.arrival_ms

    @property
    def queue_length(self) -> int:
        """Return how many tasks were already waiting on arrival."""

        return sum(self.waiting_by_priority.values())


class ServerQueue:
    """FIFO compute queue with one or more identical workers.

    Tasks are served in arrival order. The scheduler decides tasks one by one and
    needs each result at once, so a committed start time is never moved. A task
    that is decided later but arrives earlier uses an idle gap if it fits there;
    otherwise it waits behind the committed work.
    """

    def __init__(self, workers=1):
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("server queue workers must be a positive integer")
        self.workers = workers
        self.now_ms = 0.0
        # Per worker: sorted (start_ms, finish_ms, arrival_ms, priority).
        self._jobs = [[] for _ in range(workers)]

    def release(self, now_ms):
        """Advance the clock and forget work finished by then; the rest is backlog."""

        self.now_ms = float(now_ms)
        self._jobs = [[job for job in jobs if job[1] > self.now_ms] for jobs in self._jobs]

    def estimated_wait_ms(self):
        """Return unfinished committed work per worker, as seen at decision time."""

        unfinished = sum(
            job[1] - max(job[0], self.now_ms) for jobs in self._jobs for job in jobs
        )
        return unfinished / self.workers

    @staticmethod
    def _earliest_start(jobs, arrival_ms, service_ms):
        start = arrival_ms
        for job_start, job_finish, _arrival, _priority in jobs:
            if job_start - start >= service_ms:
                break
            start = max(start, job_finish)
        return start

    def join(self, arrival_ms, service_ms, priority=2):
        """Queue one task at its arrival time and return its ServerQueueVisit."""

        arrival, service = float(arrival_ms), float(service_ms)
        if not (math.isfinite(arrival) and math.isfinite(service)) or service < 0.0:
            raise ValueError("queue arrival and service times must be finite and valid")
        waiting, queued_workload_ms = {}, 0.0
        for jobs in self._jobs:
            for job_start, job_finish, job_arrival, job_priority in jobs:
                if job_arrival <= arrival < job_finish:
                    queued_workload_ms += job_finish - max(job_start, arrival)
                    if job_start > arrival:
                        waiting[job_priority] = waiting.get(job_priority, 0) + 1
        estimated_wait_ms = self.estimated_wait_ms()
        starts = [self._earliest_start(jobs, arrival, service) for jobs in self._jobs]
        start = min(starts)
        insort(self._jobs[starts.index(start)], (start, start + service, arrival, int(priority)))
        return ServerQueueVisit(
            arrival, start, start + service, waiting, queued_workload_ms, estimated_wait_ms
        )


class Server:
    """
    Represents a computing server (Edge, Regional, or Cloud) in the simulation.
    Each server has:
    - Name and index
    - Resource capacities (CPU, memory, storage, bandwidth)
    - Network cost and latency
    - Physical position (x, y) and optional mobility
    """

    def __init__(self, name, index, cpu_capacity, storage_capacity,
                 memory_capacity, bandwidth, latency, cost, tx_cost=0.0,
                 tier=None, resource_capacity=None):
        # Basic details
        self.name = name
        self.index = index
        self.cpu_capacity = cpu_capacity
        self.storage_capacity = storage_capacity
        self.memory_capacity = memory_capacity
        self.bandwidth = bandwidth
        self.latency = latency
        self.cost = cost
        self.tx_cost = tx_cost
        self.resource_capacity = (
            LEGACY_V1_RESOURCE_CONVERSION.capacity_from_legacy(
                cpu_capacity=cpu_capacity,
                memory_capacity=memory_capacity,
                storage_capacity=storage_capacity,
            )
            if resource_capacity is None
            else resource_capacity
        )
        if not isinstance(self.resource_capacity, ComputeCapacity):
            raise ValueError("resource_capacity must be a ComputeCapacity")
        self.compute_rate_cycles_per_s = (
            self.resource_capacity.compute_rate_cycles_per_s
        )
        self.memory_capacity_bytes = self.resource_capacity.memory_capacity_bytes
        self.storage_capacity_bytes = self.resource_capacity.storage_capacity_bytes
        self.resource_conversion_profile_id = (
            LEGACY_V1_RESOURCE_CONVERSION.profile_id
        )

        # Explicit tier (preferred) -- falls back to name-splitting for
        # backward compatibility. Multi-token tiers like "UAV_BS" break a
        # naive name.split('_')[0], so callers should pass tier= explicitly.
        self.tier = str(tier) if tier is not None else name.split('_')[0]

        # Position setup (from SERVER_CONFIG, if it defines static positions).
        # Tiers placed dynamically at runtime (MEC, UAV_BS -- see
        # core/simulator.py._initialize_servers()) don't have a "positions"
        # entry at all; default to the origin and let the caller set x,y
        # right after construction.
        positions = SERVER_CONFIG.get(self.tier, {}).get("positions")
        if positions and self.index < len(positions):
            self.x, self.y = positions[self.index]
        else:
            self.x, self.y = 0.0, 0.0
        self.location = self.x  # kept for backward compatibility

        # Mobility (optional; uniform "apply_to_servers" toggle for all tiers).
        # Mobile tiers like UAV_BS instead attach their own mobility model
        # explicitly in core/simulator.py and are exempt from this flag.
        if MOBILITY_CONFIG.get("enabled") and MOBILITY_CONFIG.get("apply_to_servers"):
            area = MOBILITY_CONFIG["area"]
            speed_range = MOBILITY_CONFIG["speed_range"]
            pause_time = MOBILITY_CONFIG["pause_time"]

            self.mobility = RandomWaypoint(area, speed_range, pause_time)

            # Start at configured static position
            try:
                self.mobility.pos = (self.x, self.y)
            except AttributeError:
                pass

            # Update to first simulated position
            self.x, self.y = self.mobility.next_position(0.0)
            self.location = self.x
        else:
            self.mobility = None
        self.force_mobile = False

        tier_spec = SERVER_CONFIG.get(self.tier, {}) or {}
        self.battery_backed = bool(tier_spec.get("battery_backed", False))
        self.battery_capacity_j = float(tier_spec.get("battery_capacity_j", 0.0) or 0.0)
        self.battery_remaining_j = float(tier_spec.get("battery_initial_j", self.battery_capacity_j) or 0.0)
        # Continuous flight/hover power draw (W), independent of workload --
        # only UAV_BS sets this > 0 (config/config.py SERVER_CONFIG); ground
        # tiers (MEC/Metro/Cloud) stay 0.0, i.e. no propulsion cost.
        self.hover_power_w = float(tier_spec.get("hover_power_w", 0.0) or 0.0)
        # Return-to-base recharge cycle (see mobility/manager.py) -- grounded
        # while recharging (no hover cost, not selectable), then reset to
        # full charge and back in rotation. Ground tiers never set this.
        self.recharging = False
        self.recharge_rounds_left = 0

        # Current available resources
        self.available_cpu = cpu_capacity
        self.available_storage = storage_capacity
        self.available_memory = memory_capacity
        self.available_compute_rate_cycles_per_s = self.compute_rate_cycles_per_s
        self.available_memory_bytes = self.memory_capacity_bytes
        self.available_storage_bytes = self.storage_capacity_bytes

        # Optional FIFO compute queue (None = the original congestion model).
        self.compute_queue = (
            ServerQueue(cfg.SERVER_QUEUE_WORKERS.get(self.tier, 1))
            if cfg.SERVER_QUEUE_ENABLED
            else None
        )

        # Task tracking
        self.running_tasks = {}  # {task_id: (cpu, storage, memory, release_time)}
        self.running_resource_allocations = {}
        self.total_data_transferred_kb = 0.0
        self.total_data_transferred_bytes = 0
        self.total_cost = 0.0

    # ------------------------------------------------------------------
    # Resource allocation methods
    # ------------------------------------------------------------------

    def can_allocate(self, cpu_demand, storage_demand, memory_demand=0):
        """
        Check a legacy request after explicit conversion to physical units.
        """
        work = LEGACY_V1_RESOURCE_CONVERSION.work_from_legacy(
            cpu_demand=cpu_demand,
            storage_demand=storage_demand,
            memory_demand=memory_demand,
        )
        return self.can_allocate_resources(work)

    def can_allocate_resources(self, work: ComputeWork) -> bool:
        """Return whether the task's physical reservation fits available capacity."""

        allocation = LEGACY_V1_RESOURCE_CONVERSION.allocation_for(work)
        return (
            self.available_compute_rate_cycles_per_s
            >= allocation.allocated_compute_rate_cycles_per_s
            and self.available_storage_bytes >= allocation.storage_allocated_bytes
            and self.available_memory_bytes >= allocation.memory_allocated_bytes
        )
    def allocate(
        self,
        task_id,
        cpu_demand,
        storage_demand,
        memory_demand,
        release_time,
        data_size_kb=None,
        resource_demand=None,
    ):
        """
        Allocate resources to a new task if possible.
        Returns True if allocation succeeds, otherwise False.
        """
        work = (
            LEGACY_V1_RESOURCE_CONVERSION.work_from_legacy(
                cpu_demand=cpu_demand,
                storage_demand=storage_demand,
                memory_demand=memory_demand,
            )
            if resource_demand is None
            else resource_demand
        )
        if not isinstance(work, ComputeWork):
            raise ValueError("resource_demand must be a ComputeWork")
        allocation = LEGACY_V1_RESOURCE_CONVERSION.allocation_for(work)
        if self.can_allocate_resources(work):
            # Deduct resources
            self.available_cpu -= cpu_demand
            self.available_storage -= storage_demand
            self.available_memory -= memory_demand
            self.available_compute_rate_cycles_per_s -= (
                allocation.allocated_compute_rate_cycles_per_s
            )
            self.available_storage_bytes -= allocation.storage_allocated_bytes
            self.available_memory_bytes -= allocation.memory_allocated_bytes

            # Track the task
            self.running_tasks[task_id] = (cpu_demand, storage_demand, memory_demand, release_time)
            self.running_resource_allocations[task_id] = allocation

            # Update transferred data and cost
            # The old implementation charged the global fallback workload for
            # every task, even while per-round/per-class task sizes varied.
            # Callers can now provide the actual admitted task volume; omission
            # preserves the legacy API for external schedulers.
            actual_data_size_kb = (
                WORKLOAD["data_per_device_kb"]
                if data_size_kb is None
                else max(0.0, float(data_size_kb))
            )
            self.total_data_transferred_kb += actual_data_size_kb
            self.total_data_transferred_bytes += round(actual_data_size_kb * 1000.0)
            self.total_cost += (cpu_demand * self.cost) + (actual_data_size_kb * self.tx_cost)
            return True
        return False

    def release_completed_tasks(self, current_time):
        """
        Free resources from tasks whose release time has passed.
        """
        if self.compute_queue is not None:
            self.compute_queue.release(current_time)
        completed = [tid for tid, (_, _, _, rt) in self.running_tasks.items() if current_time >= rt]
        for tid in completed:
            cpu, storage, memory, _ = self.running_tasks.pop(tid)
            allocation = self.running_resource_allocations.pop(tid)
            self.available_cpu += cpu
            self.available_storage += storage
            self.available_memory += memory
            self.available_compute_rate_cycles_per_s += (
                allocation.allocated_compute_rate_cycles_per_s
            )
            self.available_storage_bytes += allocation.storage_allocated_bytes
            self.available_memory_bytes += allocation.memory_allocated_bytes

    def battery_ratio(self):
        if not self.battery_backed or self.battery_capacity_j <= 0.0:
            return 1.0
        return max(0.0, min(1.0, self.battery_remaining_j / self.battery_capacity_j))

    def can_consume_battery(self, energy_j, min_ratio=0.0):
        if not self.battery_backed or self.battery_capacity_j <= 0.0:
            return True
        projected = self.battery_remaining_j - max(0.0, float(energy_j or 0.0))
        return projected >= self.battery_capacity_j * max(0.0, float(min_ratio or 0.0))

    def consume_battery(self, energy_j):
        if not self.battery_backed or self.battery_capacity_j <= 0.0:
            return self.battery_remaining_j
        self.battery_remaining_j = max(0.0, self.battery_remaining_j - max(0.0, float(energy_j or 0.0)))
        return self.battery_remaining_j

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def utilization(self):
        """
        Return compute, storage, and memory utilization percentages.
        """
        cpu_util = 100.0 * bounded_utilization_ratio(
            self.compute_rate_cycles_per_s - self.available_compute_rate_cycles_per_s,
            self.compute_rate_cycles_per_s,
        )
        storage_util = 100.0 * bounded_utilization_ratio(
            self.storage_capacity_bytes - self.available_storage_bytes,
            self.storage_capacity_bytes,
        )
        memory_util = 100.0 * bounded_utilization_ratio(
            self.memory_capacity_bytes - self.available_memory_bytes,
            self.memory_capacity_bytes,
        )
        return round(cpu_util, 2), round(storage_util, 2), round(memory_util, 2)
    def congestion(self):
        """
        Return bounded compute pressure for legacy state-vector compatibility.

        Network congestion belongs to the packet/link queues. This method no
        longer divides cumulative data by a rate without a time window.
        """
        cpu_util, storage_util, memory_util = self.utilization()
        return round(max(cpu_util, memory_util, storage_util), 2)

    def network_offered_load_ratio(
        self,
        *,
        bit_rate_bps,
        observation_window_s,
        offered_bytes=None,
    ):
        """Return windowed network offered load for compatibility diagnostics."""

        byte_count = (
            self.total_data_transferred_bytes
            if offered_bytes is None
            else int(offered_bytes)
        )
        return offered_load_ratio(
            byte_count * 8,
            bit_rate_bps,
            observation_window_s,
        )

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def __str__(self):
        cpu_u, storage_u, mem_u = self.utilization()
        return (
            f"{self.name} Server | CPU: {cpu_u}% | Memory: {mem_u}% | Storage: {storage_u}% | "
            f"Tasks: {len(self.running_tasks)} | Cost: {round(self.total_cost, 2)} | "
            f"Congestion: {self.congestion()}%"
        )


def place_servers_in_city(servers):
    m = [s for s in servers if s.name.startswith("Edge_") or s.name.startswith("PEaaS_")]
    u = [s for s in m if not hasattr(s, "x") or not hasattr(s, "y")]
    if not u:
        return

    xmin, xmax = CITY_AREA["xmin"], CITY_AREA["xmax"]
    ymin, ymax = CITY_AREA["ymin"], CITY_AREA["ymax"]

    n = len(u)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    xs = [xmin + (i + 0.5) * (xmax - xmin) / cols for i in range(cols)]
    ys = [ymin + (j + 0.5) * (ymax - ymin) / rows for j in range(rows)]

    k = 0
    for j in range(rows):
        for i in range(cols):
            if k >= n:
                break
            u[k].x, u[k].y = xs[i], ys[j]
            k += 1
