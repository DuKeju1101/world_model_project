from dataclasses import dataclass


@dataclass
class Flow:
    flow_id: int
    source: int
    destination: int
    packet_rate: float


@dataclass
class StepMetrics:
    generated: int = 0
    delivered: int = 0
    dropped: int = 0
    route_breaks: int = 0
    delay_sum: float = 0.0
    throughput_bytes: int = 0
    routing_overhead: int = 0
    preemptive_switches: int = 0
    preemptive_checks: int = 0
