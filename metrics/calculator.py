"""Compose the already-calculated observations for one selected task.

This module owns no physical formula.  It is the hand-off boundary that keeps
the channel observations, delay, energy, operator cost, and consumer price from
being independently reconstructed by schedulers, reports, plots, or the GUI.
"""

from __future__ import annotations

from dataclasses import dataclass

from metrics.cost import CostMeasurement
from metrics.delay import TaskDelayBreakdown
from metrics.energy import TaskEnergyBreakdown
from network import ChannelResult


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    """Immutable metric bundle produced once for one selected task."""

    channel_results: tuple[ChannelResult, ...]
    delay: TaskDelayBreakdown
    energy: TaskEnergyBreakdown
    operator_cost: CostMeasurement
    consumer_price: CostMeasurement

    def __post_init__(self) -> None:
        if not isinstance(self.channel_results, tuple) or any(
            not isinstance(result, ChannelResult) for result in self.channel_results
        ):
            raise ValueError("channel_results must be a tuple of ChannelResult values")
        if not isinstance(self.delay, TaskDelayBreakdown):
            raise ValueError("delay must be a TaskDelayBreakdown")
        if not isinstance(self.energy, TaskEnergyBreakdown):
            raise ValueError("energy must be a TaskEnergyBreakdown")
        if not isinstance(self.operator_cost, CostMeasurement):
            raise ValueError("operator_cost must be a CostMeasurement")
        if not isinstance(self.consumer_price, CostMeasurement):
            raise ValueError("consumer_price must be a CostMeasurement")


def compose_task_metrics(
    *,
    channel_results: tuple[ChannelResult, ...],
    delay: TaskDelayBreakdown,
    energy: TaskEnergyBreakdown,
    operator_cost: CostMeasurement,
    consumer_price: CostMeasurement,
) -> TaskMetrics:
    """Return the sole task metric object from canonical calculated parts."""

    return TaskMetrics(
        channel_results=channel_results,
        delay=delay,
        energy=energy,
        operator_cost=operator_cost,
        consumer_price=consumer_price,
    )
