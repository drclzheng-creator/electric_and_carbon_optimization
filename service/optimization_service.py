from __future__ import annotations

from data_objects.models import OptimizationResult, ZeroCarbonProblem
from problem_solver.distributed_nash_solver import DistributedNashSolver


def optimize(problem: ZeroCarbonProblem) -> tuple[OptimizationResult, dict]:
    distributed = DistributedNashSolver(problem).solve()
    result = distributed.quantity_result
    result.status = distributed.status
    allocated_savings = {
        name: distributed.standalone_costs[name] - distributed.final_costs.get(name, distributed.standalone_costs[name])
        for name in distributed.standalone_costs
    }
    encode = lambda values: {f"{i}-{j}": series for (i, j), series in values.items()}
    return result, {
        "status": distributed.status,
        "standalone_costs": distributed.standalone_costs,
        "coalition_cost": result.objective,
        "cooperation_savings": sum(distributed.standalone_costs.values()) - result.objective,
        "bargaining_weights": distributed.bargaining_weights,
        "allocated_savings": allocated_savings,
        "final_costs": distributed.final_costs,
        "net_benefit": allocated_savings,
        "electricity_prices": encode(distributed.electricity_prices),
        "carbon_prices": encode(distributed.carbon_prices),
        "quantity_admm_history": [item.__dict__ for item in distributed.quantity_history],
        "price_admm_history": [item.__dict__ for item in distributed.price_history],
        "diagnostics": distributed.diagnostics,
    }
