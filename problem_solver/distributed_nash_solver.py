from __future__ import annotations

from data_objects.models import DistributedNashResult, ZeroCarbonProblem
from problem_solver.coalition_milp_solver import CoalitionMilpSolver
from problem_solver.price_admm_solver import PriceAdmmSolver
from problem_solver.quantity_admm_solver import QuantityAdmmSolver


class DistributedNashSolver:
    """S1-S5 implementation of the document's two-stage ADMM algorithm."""

    def __init__(self, problem: ZeroCarbonProblem) -> None:
        self.p = problem

    def solve(self) -> DistributedNashResult:
        # S1 and disagreement point U_i: each park operates without P2P trading.
        standalone = CoalitionMilpSolver(self.p, allow_trading=False).solve()
        if standalone.status != "OPTIMAL":
            raise RuntimeError(f"standalone problem failed: {standalone.status}")

        # S2-S3: distributed operating-cost and trade-quantity optimization.
        quantity, quantity_history = QuantityAdmmSolver(self.p).solve()
        if quantity.status == "LOCAL_SOLVE_FAILED":
            return DistributedNashResult(quantity.status, quantity, standalone.park_costs)

        # S4-S5: asymmetric Nash bargaining and bilateral price consensus.
        price_solver = PriceAdmmSolver(self.p, quantity, standalone.park_costs)
        pe, pc, final_costs, price_history, price_diagnostics = price_solver.solve()
        individual_rational = {
            name: final_costs[name] <= standalone.park_costs[name] + 1e-5
            for name in standalone.park_costs
        }
        price_converged = bool(price_diagnostics["converged"])
        quantity_converged = bool(quantity.diagnostics.get("converged"))
        cooperation_savings = sum(standalone.park_costs.values()) - quantity.objective
        no_market = self.p.market.p2p_e_capacity <= 0 and self.p.market.p2p_c_capacity <= 0
        if not quantity_converged or not price_converged:
            status = "ADMM_NOT_CONVERGED"
        elif no_market:
            status = "OPTIMAL"
        elif cooperation_savings <= 1e-6:
            status = "NO_COOPERATION_SURPLUS"
        elif not all(individual_rational.values()):
            status = "NASH_INDIVIDUAL_RATIONALITY_FAILED"
        else:
            status = "OPTIMAL"
        quantity.nash = {
            "standalone_costs": standalone.park_costs,
            "bargaining_weights": price_solver.theta,
            "final_costs": final_costs,
            "electricity_prices": pe,
            "carbon_prices": pc,
            "individual_rational": individual_rational,
        }
        return DistributedNashResult(
            status=status,
            quantity_result=quantity,
            standalone_costs=standalone.park_costs,
            electricity_prices=pe,
            carbon_prices=pc,
            bargaining_weights=price_solver.theta,
            final_costs=final_costs,
            quantity_history=quantity_history,
            price_history=price_history,
            diagnostics={
                "algorithm": "S1-S5 interval-adaptive two-stage ADMM",
                "quantity": quantity.diagnostics,
                "price": price_diagnostics,
                "individual_rational": individual_rational,
                "cooperation_savings": cooperation_savings,
            },
        )
