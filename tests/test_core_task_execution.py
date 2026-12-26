import random
import unittest
from math import factorial
from types import SimpleNamespace

from config.topology import get_topology
from core.task_execution import TaskExecutionRuntime
from entities.server import ServerQueue
from network import DeliveryStatus, PhysicalTopology, Position3D


def task(**overrides):
    values = {
        "id": "T0",
        "device_id": 0,
        "entity_id": 0,
        "data_size_kb": 0.1,
        "cpu_demand": 1.0,
        "memory_demand": 0.0,
        "storage_demand": 0.1,
        "deadline_ms": 1000.0,
        "service_class": "URLLC",
        "application_type": "safety_upload",
        "tx_power_w": 1.3,
        "interference_dbm": "",
        "handover_delay_ms": 0.0,
        "handover_interruption_ms": 0.0,
        "coverage_outage_flag": 0,
        "coverage_outage_duration_ms": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def server(name, tier):
    return SimpleNamespace(name=name, tier=tier)


class TaskExecutionRuntimeTests(unittest.TestCase):
    def setUp(self):
        topology = PhysicalTopology.from_mapping(
            "smartcity_default", get_topology("smartcity_default")
        )
        self.runtime = TaskExecutionRuntime(topology, experiment_seed=17)

    def test_remote_execution_is_packetized_and_measured(self):
        result = self.runtime.execute(
            task(),
            server("MEC_1", "MEC"),
            current_time_ms=0.0,
            processing_duration_ms=10.0,
            utilization_before_ratio=0.0,
            utilization_after_ratio=0.1,
            source_position=Position3D(5000.0, 7400.0, 1.5),
            access_node_id="MEC_1",
        )

        self.assertTrue(result.application_completed)
        self.assertEqual(result.network_status, DeliveryStatus.DELIVERED)
        self.assertEqual(result.payload_bytes, 100)
        self.assertEqual(result.packet_count, 1)
        self.assertGreater(result.on_wire_bytes, result.payload_bytes)
        self.assertGreater(result.delay.wireless_transmission_ms, 0.0)
        self.assertGreater(result.delay.wireless_propagation_ms, 0.0)
        self.assertEqual(result.delay.wired_transmission_ms, 0.0)
        self.assertAlmostEqual(
            result.delay.total_ms,
            result.delay.pre_access_wait_ms
            + result.delay.network_elapsed_ms
            + result.delay.tier_constant_ms
            + result.delay.processing_ms,
        )
        self.assertEqual(result.delay.tier_constant_ms, 5.0)
        self.assertAlmostEqual(
            result.delay.objective_delay_ms,
            result.delay.propagation_ms
            + result.delay.handover_ms
            + result.delay.tier_constant_ms,
        )
        self.assertIs(result.delay, result.metrics.delay)
        self.assertIs(result.energy, result.metrics.energy)
        self.assertTrue(result.metrics.channel_results)
        self.assertGreater(result.energy.device_tx_energy_j, 0.0)
        self.assertGreater(result.energy.infrastructure_network_energy_j, 0.0)
        self.assertGreater(result.energy.compute_it_energy_j, 0.0)
        self.assertTrue(result.operator_cost.complete)
        self.assertTrue(result.consumer_price.complete)
        self.assertGreater(result.consumer_price_total, 0.0)

    def test_local_execution_bypasses_network_and_has_zero_service_price(self):
        result = self.runtime.execute(
            task(),
            server("LocalDevice_0", "LOCAL_DEVICE"),
            current_time_ms=5.0,
            processing_duration_ms=8.0,
            utilization_before_ratio=0.0,
            utilization_after_ratio=0.5,
            source_position=Position3D(10.0, 10.0, 1.5),
            access_node_id=None,
        )

        self.assertTrue(result.application_completed)
        self.assertIsNone(result.network_status)
        self.assertEqual(result.packet_count, 0)
        self.assertEqual(result.on_wire_bytes, 0)
        self.assertEqual(result.delay.handover_ms, 0.0)
        self.assertEqual(result.delay.coverage_outage_ms, 0.0)
        self.assertEqual(result.delay.network_elapsed_ms, 0.0)
        self.assertGreater(result.energy.compute_it_energy_j, 0.0)
        self.assertEqual(result.operator_cost_total, 0.0)
        self.assertEqual(result.consumer_price_total, 0.0)

    def test_access_outage_can_expire_before_any_packet_is_sent(self):
        result = self.runtime.execute(
            task(
                deadline_ms=100.0,
                coverage_outage_flag=1,
                coverage_outage_duration_ms=5000.0,
            ),
            server("MEC_1", "MEC"),
            current_time_ms=20.0,
            processing_duration_ms=10.0,
            utilization_before_ratio=0.0,
            utilization_after_ratio=0.1,
            source_position=Position3D(5000.0, 7400.0, 1.5),
            access_node_id="MEC_1",
        )

        self.assertFalse(result.application_completed)
        self.assertEqual(result.network_status, DeliveryStatus.EXPIRED)
        self.assertEqual(result.finished_at_ms, 120.0)
        self.assertEqual(result.packet_count, 0)
        self.assertEqual(result.on_wire_bytes, 0)
        self.assertEqual(result.delay.handover_ms, 0.0)
        self.assertEqual(result.delay.coverage_outage_ms, 100.0)
        self.assertGreater(result.energy.device_wait_energy_j, 0.0)
        self.assertEqual(
            result.energy.total_energy_j, result.energy.device_wait_energy_j
        )
        self.assertEqual(result.failure_reason, "access_unavailable_until_deadline")

    def test_handover_interruption_is_counted_once_as_pre_access_wait(self):
        result = self.runtime.execute(
            task(handover_delay_ms=5.0, handover_interruption_ms=25.0),
            server("MEC_1", "MEC"),
            current_time_ms=0.0,
            processing_duration_ms=10.0,
            utilization_before_ratio=0.0,
            utilization_after_ratio=0.1,
            source_position=Position3D(5000.0, 7400.0, 1.5),
            access_node_id="MEC_1",
        )

        self.assertEqual(result.delay.pre_access_wait_ms, 25.0)
        self.assertEqual(result.delay.handover_ms, 25.0)
        self.assertEqual(result.delay.coverage_outage_ms, 0.0)
        self.assertGreater(result.delay.total_ms, 35.0)


class ServerQueueTests(unittest.TestCase):
    @staticmethod
    def _theoretical_wait_ms(load, workers, service_ms):
        """Mean M/M/c queue wait (Erlang C); workers=1 is the M/M/1 case."""
        offered = load * workers
        below = sum(offered**k / factorial(k) for k in range(workers))
        waiting = offered**workers / factorial(workers) / (1.0 - load)
        return waiting / (below + waiting) * service_ms / (workers * (1.0 - load))

    def test_mean_wait_matches_mm1_and_mmc_theory(self):
        for workers, load in ((1, 0.5), (1, 0.7), (2, 0.7), (4, 0.7)):
            with self.subTest(workers=workers, load=load):
                rng = random.Random(f"queue-theory-{workers}-{load}")
                queue, now, waited, customers = ServerQueue(workers), 0.0, 0.0, 150_000
                for index in range(customers):
                    now += rng.expovariate(load * workers / 10.0)
                    if index % 50 == 0:
                        queue.release(now)
                    waited += queue.join(now, rng.expovariate(1.0 / 10.0)).wait_ms
                expected = self._theoretical_wait_ms(load, workers, 10.0)
                self.assertAlmostEqual(waited / customers / expected, 1.0, delta=0.08)

    def test_arrival_order_backlog_and_idle_gaps(self):
        queue = ServerQueue(1)
        self.assertEqual(queue.join(0.0, 100.0, priority=1).wait_ms, 0.0)
        second = queue.join(10.0, 100.0, priority=3)
        third = queue.join(20.0, 10.0, priority=2)
        self.assertEqual((second.start_ms, third.start_ms), (100.0, 200.0))
        self.assertEqual((third.queue_length, third.waiting_by_priority), (1, {3: 1}))
        self.assertEqual(third.queued_workload_ms, 180.0)
        queue.release(150.0)                       # work left over from earlier
        self.assertEqual(queue.estimated_wait_ms(), 60.0)
        self.assertEqual(queue.join(150.0, 5.0).wait_ms, 60.0)
        queue.join(1000.0, 10.0)                   # idle before 1000 ms
        self.assertEqual(queue.join(300.0, 50.0).wait_ms, 0.0)

    def test_invalid_worker_counts_are_rejected(self):
        for workers in (0, -1, 1.5, True):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                ServerQueue(workers)

    def test_wait_enters_latency_deadline_and_waiting_energy(self):
        topology = PhysicalTopology.from_mapping(
            "smartcity_default", get_topology("smartcity_default")
        )

        def execute(busy_ms):
            queue = ServerQueue(1)
            if busy_ms:
                queue.join(0.0, busy_ms)
            target = SimpleNamespace(name="MEC_1", tier="MEC", compute_queue=queue)
            return TaskExecutionRuntime(topology, experiment_seed=17).execute(
                task(deadline_ms=500.0), target, current_time_ms=0.0,
                processing_duration_ms=10.0, utilization_before_ratio=0.0,
                utilization_after_ratio=0.1, source_position=Position3D(5000.0, 7400.0, 1.5),
                access_node_id="MEC_1",
            )

        idle, busy = execute(0.0), execute(1000.0)
        wait_ms = busy.delay.server_queue_ms
        self.assertEqual(idle.delay.server_queue_ms, 0.0)
        self.assertGreater(wait_ms, 900.0)
        self.assertEqual(busy.delay.queue_ms, idle.delay.queue_ms)
        self.assertAlmostEqual(busy.delay.total_ms, idle.delay.total_ms + wait_ms)
        self.assertFalse(idle.deadline_missed)
        self.assertTrue(busy.deadline_missed)
        self.assertTrue(busy.application_completed)
        self.assertGreater(busy.energy.device_wait_energy_j, idle.energy.device_wait_energy_j)
        self.assertEqual(busy.energy.compute_it_energy_j, idle.energy.compute_it_energy_j)


if __name__ == "__main__":
    unittest.main()
