"""Shared server selection, admission, utilization, and service-time helpers.

Canonical processing uses cycles divided by cycles/s. Compatibility fallbacks
remain only for external task/server objects that predate the resource contract.

How to extend: add physical resource dimensions in ``entities/resources.py``
and update admission plus projected utilization together here.
"""

import math

import config.config as cfg
from entities.resources import bounded_utilization_ratio, processing_duration_s

from scheduler.common.common_action import (
    ACTION_CLOUD,
    ACTION_LOCAL,
    ACTION_MEC,
    ACTION_MEC_COLLAB,
    ACTION_METRO,
    ACTION_UAV_BS,
)


_KNOWN_TIERS = {"MEC", "METRO", "CLOUD", "UAV_BS", "LOCAL_DEVICE"}


def tier_of(server):
    # Prefer the explicit tier set at construction (entities/server.py) --
    # robust against multi-token tier names like "UAV_BS" that a naive
    # name.split('_')[0] would mis-parse.
    tier_attr = str(getattr(server, "tier", "") or "").upper()
    if tier_attr in _KNOWN_TIERS:
        return tier_attr

    name = str(getattr(server, "name", ""))
    if name.startswith("LocalDevice"):
        return "LOCAL_DEVICE"
    if name.startswith("UAV_BS"):
        return "UAV_BS"
    if name.startswith("MEC"):
        return "MEC"
    if name.startswith("Metro"):
        return "METRO"
    if name.startswith("Cloud"):
        return "CLOUD"
    return "OTHER"


def server_utilization(server):
    if server is None:
        return {"cpu": 0.0, "storage": 0.0, "memory": 0.0, "congestion": 0.0}
    if hasattr(server, "utilization"):
        cpu, storage, memory = server.utilization()
    else:
        cpu = storage = memory = 0.0
    congestion = float(server.congestion()) if hasattr(server, "congestion") else max(cpu, memory)
    return {"cpu": float(cpu), "storage": float(storage), "memory": float(memory), "congestion": congestion}


def has_capacity(server, task, util_threshold=100.0):
    if server is None:
        return False
    try:
        resource_demand = getattr(task, "resource_demand", None)
        if resource_demand is not None and hasattr(server, "can_allocate_resources"):
            ok = server.can_allocate_resources(resource_demand)
        else:
            ok = server.can_allocate(
                task.cpu_demand,
                task.storage_demand,
                task.memory_demand,
            )
    except Exception:
        ok = False
    if not ok:
        return False
    util = projected_utilization(server, task)
    return max(util["cpu"], util["memory"]) <= float(util_threshold)


def projected_utilization(server, task):
    if server is None:
        return {"cpu": 100.0, "memory": 100.0, "storage": 100.0, "peak": 100.0}
    allocation = getattr(task, "resource_allocation", None)
    if allocation is not None and hasattr(server, "compute_rate_cycles_per_s"):
        cpu_cap = float(server.compute_rate_cycles_per_s)
        mem_cap = float(server.memory_capacity_bytes)
        sto_cap = float(server.storage_capacity_bytes)
        cpu_used = cpu_cap - float(server.available_compute_rate_cycles_per_s)
        mem_used = mem_cap - float(server.available_memory_bytes)
        sto_used = sto_cap - float(server.available_storage_bytes)
        cpu = 100.0 * bounded_utilization_ratio(cpu_used, cpu_cap)
        mem = 100.0 * bounded_utilization_ratio(mem_used, mem_cap)
        sto = 100.0 * bounded_utilization_ratio(sto_used, sto_cap)
        cpu_after = 100.0 * bounded_utilization_ratio(
            cpu_used + allocation.allocated_compute_rate_cycles_per_s,
            cpu_cap,
        )
        mem_after = 100.0 * bounded_utilization_ratio(
            mem_used + allocation.memory_allocated_bytes,
            mem_cap,
        )
        sto_after = 100.0 * bounded_utilization_ratio(
            sto_used + allocation.storage_allocated_bytes,
            sto_cap,
        )
    else:
        cpu_cap = max(float(getattr(server, "cpu_capacity", 0.0) or 0.0), 1e-9)
        mem_cap = max(float(getattr(server, "memory_capacity", 0.0) or 0.0), 1e-9)
        sto_cap = max(float(getattr(server, "storage_capacity", 0.0) or 0.0), 1e-9)
        cpu = 100.0 * (1.0 - float(getattr(server, "available_cpu", 0.0)) / cpu_cap)
        mem = 100.0 * (1.0 - float(getattr(server, "available_memory", 0.0)) / mem_cap)
        sto = 100.0 * (1.0 - float(getattr(server, "available_storage", 0.0)) / sto_cap)
        cpu_after = min(100.0, cpu + 100.0 * float(task.cpu_demand) / cpu_cap)
        mem_after = min(100.0, mem + 100.0 * float(task.memory_demand) / mem_cap)
        sto_after = min(100.0, sto + 100.0 * float(task.storage_demand) / sto_cap)
    return {"cpu": cpu_after, "memory": mem_after, "storage": sto_after, "peak": max(cpu_after, mem_after, sto_after)}


def processing_time_ms(server, task):
    """
    Physical service time is task cycles divided by server cycles/s. Existing
    utilization then applies a bounded M/M/1-style waiting approximation. An
    idle server has no artificial congestion penalty from the arriving task.

    A server with a FIFO queue reports the plain service time of one worker:
    its waiting is measured by the queue, so the multiplier is not applied too.
    """
    if server is None:
        return 0.0
    min_ms = float(getattr(cfg, "MIN_PROCESSING_TIME_MS", 1.0) or 1.0)
    work_cycles = getattr(task, "compute_work_cycles", None)
    compute_rate = getattr(server, "compute_rate_cycles_per_s", None)
    if work_cycles is not None and compute_rate is not None:
        base_ms = max(
            min_ms,
            processing_duration_s(float(work_cycles), float(compute_rate)) * 1000.0,
        )
        compute_queue = getattr(server, "compute_queue", None)
        if compute_queue is not None:
            return max(min_ms, base_ms * compute_queue.workers)
        available_rate = float(
            getattr(server, "available_compute_rate_cycles_per_s", compute_rate)
        )
        u_before = bounded_utilization_ratio(
            max(0.0, float(compute_rate) - available_rate),
            float(compute_rate),
        )
    else:
        cpu_cap = max(float(getattr(server, "cpu_capacity", 0.0) or 0.0), 1e-9)
        cpu_demand = max(0.0, float(getattr(task, "cpu_demand", 0.0) or 0.0))
        scale_ms = float(getattr(cfg, "CPU_PROCESSING_TIME_SCALE_MS", 1000.0) or 1000.0)
        base_ms = max(min_ms, (cpu_demand / cpu_cap) * scale_ms)
        available_cpu = float(getattr(server, "available_cpu", cpu_cap) or 0.0)
        u_before = max(0.0, min(1.0, 1.0 - available_cpu / cpu_cap))
    floor = float(getattr(cfg, "CONGESTION_HEADROOM_FLOOR", 0.05) or 0.05)
    congestion_factor = 1.0 / max(1.0 - u_before, floor)
    return base_ms * congestion_factor


def service_time_ms(server, task):
    if server is None:
        return 0.0
    return float(getattr(server, "latency", 0.0) or 0.0) + processing_time_ms(server, task)


def distance_between(a, b):
    if a is None or b is None:
        return 0.0
    if not all(hasattr(obj, attr) for obj in (a, b) for attr in ("x", "y")):
        return 0.0
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def nearest_server(servers, tier, task=None, exclude_name=None):
    candidates = [s for s in servers if tier_of(s) == tier and str(getattr(s, "name", "")) != str(exclude_name)]
    if not candidates:
        return None
    origin = None
    if task is not None:
        ap_name = str(getattr(task, "wireless_ap", "") or "")
        origin = next((s for s in servers if s.name == ap_name), None)
    if origin is None:
        return min(candidates, key=lambda s: max(server_utilization(s)["cpu"], server_utilization(s)["memory"]))
    if str(tier).upper() == "METRO":
        max_dist = max(distance_between(origin, s) for s in candidates) or 1.0
        def metro_score(server):
            util = server_utilization(server)
            load = max(util["cpu"], util["memory"]) / 100.0
            distance = distance_between(origin, server) / max_dist
            return (0.70 * load) + (0.30 * distance)
        return min(candidates, key=metro_score)
    return min(candidates, key=lambda s: distance_between(origin, s))


def action_server(action, servers, task):
    action = int(action)
    ap_name = str(getattr(task, "wireless_ap", "") or "")
    if action == ACTION_LOCAL:
        return None
    if action == ACTION_MEC:
        # `wireless_ap` may now name a UAV_BS (device handed over to an
        # aerial cell) -- match by name AND tier so an ACTION_MEC choice
        # never gets silently routed to a UAV_BS just because that's what
        # the device happens to be attached to this round.
        ap_srv = next((s for s in servers if s.name == ap_name), None)
        if ap_srv is not None and str(getattr(ap_srv, "tier", "MEC")).upper() != "MEC":
            ap_srv = None
        return ap_srv or nearest_server(servers, "MEC", task)
    if action == ACTION_MEC_COLLAB:
        # Disabled for now -- no distinct cost/delay structure exists yet to
        # make collaboration a real, differentiated choice (it currently
        # priced identically to a plain MEC hop), so it's treated as
        # structurally unavailable (no server) rather than a soft
        # preference -- same category as a zero-instance tier.
        return None
    if action == ACTION_METRO:
        return nearest_server(servers, "METRO", task)
    if action == ACTION_CLOUD:
        return nearest_server(servers, "CLOUD", task)
    if action == ACTION_UAV_BS:
        # Same tier-checked preference as ACTION_MEC: use the device's
        # actual attached UAV_BS (from the handover scheduler) when it is
        # in fact one, else fall back to nearest.
        ap_srv = next((s for s in servers if s.name == ap_name), None)
        if ap_srv is not None and str(getattr(ap_srv, "tier", "UAV_BS")).upper() != "UAV_BS":
            ap_srv = None
        return ap_srv or nearest_server(servers, "UAV_BS", task)
    return None
