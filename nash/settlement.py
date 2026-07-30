from __future__ import annotations

from dataclasses import dataclass, field

from data_objects.models import OptimizationResult, ZeroCarbonProblem
from problem_solver.distributed_nash_solver import DistributedNashSolver


@dataclass
class NashSettlement:
    standalone_costs: dict[str, float] = field(default_factory=dict)
    coalition_cost: float = 0.0
    cooperation_savings: float = 0.0
    bargaining_weights: dict[str, float] = field(default_factory=dict)
    allocated_savings: dict[str, float] = field(default_factory=dict)
    final_costs: dict[str, float] = field(default_factory=dict)
    net_benefit: dict[str, float] = field(default_factory=dict)


def compute_nash_settlement(problem: ZeroCarbonProblem) -> tuple[OptimizationResult, NashSettlement]:
    """Compatibility wrapper around the S1-S5 distributed implementation."""
    distributed = DistributedNashSolver(problem).solve()
    coalition = distributed.quantity_result
    settlement = NashSettlement(
        standalone_costs=dict(distributed.standalone_costs),
        coalition_cost=coalition.objective,
        cooperation_savings=sum(distributed.standalone_costs.values()) - coalition.objective,
        bargaining_weights=dict(distributed.bargaining_weights),
        final_costs=dict(distributed.final_costs),
    )
    settlement.allocated_savings = {
        name: settlement.standalone_costs[name] - settlement.final_costs.get(name, settlement.standalone_costs[name])
        for name in settlement.standalone_costs
    }
    settlement.net_benefit = dict(settlement.allocated_savings)
    coalition.nash = {
        "status": distributed.status,
        "standalone_costs": settlement.standalone_costs,
        "coalition_cost": settlement.coalition_cost,
        "cooperation_savings": settlement.cooperation_savings,
        "bargaining_weights": settlement.bargaining_weights,
        "allocated_savings": settlement.allocated_savings,
        "final_costs": settlement.final_costs,
        "net_benefit": settlement.net_benefit,
        "electricity_prices": distributed.electricity_prices,
        "carbon_prices": distributed.carbon_prices,
    }
    return coalition, settlement
