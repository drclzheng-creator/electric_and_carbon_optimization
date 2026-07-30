from __future__ import annotations

import math

import numpy as np

from data_objects.models import AdmmIteration, OptimizationResult, ZeroCarbonProblem
from problem_solver.local_park_milp_solver import LocalParkMilpSolver, LocalParkSolution


class QuantityAdmmSolver:
    """Distributed solution of document subproblem 1, equations (14)-(18)."""

    def __init__(self, problem: ZeroCarbonProblem) -> None:
        self.p = problem
        self.n = len(problem.parks)
        self.pairs = [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]
        shape = problem.periods
        self.qe = {(i, j): np.zeros(shape) for i in range(self.n) for j in range(self.n) if i != j}
        self.qc = {(i, j): np.zeros(shape) for i in range(self.n) for j in range(self.n) if i != j}
        self.le = {pair: np.zeros(shape) for pair in self.pairs}
        self.lc = {pair: np.zeros(shape) for pair in self.pairs}

    def solve(self) -> tuple[OptimizationResult, list[AdmmIteration]]:
        m = self.p.market
        rho_e, rho_c = m.quantity_admm_rho_e, m.quantity_admm_rho_c
        history: list[AdmmIteration] = []
        local: dict[int, LocalParkSolution] = {}
        fixed_binaries: dict[int, dict[str, int]] = {}
        refinement_attempts = 0
        refinement_accepted = 0
        converged = not self.pairs or (m.p2p_e_capacity <= 0 and m.p2p_c_capacity <= 0)
        for iteration in range(1, m.admm_max_iterations + 1):
            old_e = {key: value.copy() for key, value in self.qe.items()}
            old_c = {key: value.copy() for key, value in self.qc.items()}
            # Gauss-Seidel primal update in formula (15): each park sees the
            # most recently announced strategy of every counterparty.
            for i in range(self.n):
                solution = LocalParkMilpSolver(
                    self.p, i,
                    {j: self.qe[(j, i)] for j in range(self.n) if j != i},
                    {j: self.qc[(j, i)] for j in range(self.n) if j != i},
                    self.le, self.lc, rho_e, rho_c,
                    fixed_binaries.get(i),
                ).solve()
                if solution.status != "OPTIMAL":
                    return self._failed(solution.status), history
                local[i] = solution
                if m.admm_exact_continuous_refinement:
                    refinement_attempts += 1
                    refinement_accepted += int(solution.refinement_accepted)
                if m.admm_freeze_binary_after_first and i not in fixed_binaries:
                    fixed_binaries[i] = solution.binary_values
                for j, values in solution.electricity_trade.items():
                    self.qe[(i, j)] = np.asarray(values)
                for j, values in solution.carbon_trade.items():
                    self.qc[(i, j)] = np.asarray(values)

            primal_e = sum(float(np.dot(self.qe[(i, j)] + self.qe[(j, i)],
                                              self.qe[(i, j)] + self.qe[(j, i)])) for i, j in self.pairs)
            primal_c = sum(float(np.dot(self.qc[(i, j)] + self.qc[(j, i)],
                                              self.qc[(i, j)] + self.qc[(j, i)])) for i, j in self.pairs)
            dual_e = sum(float(np.dot(self.qe[key] - old_e[key], self.qe[key] - old_e[key])) for key in self.qe)
            dual_c = sum(float(np.dot(self.qc[key] - old_c[key], self.qc[key] - old_c[key])) for key in self.qc)
            for i, j in self.pairs:
                self.le[(i, j)] += rho_e * (self.qe[(i, j)] + self.qe[(j, i)])
                self.lc[(i, j)] += rho_c * (self.qc[(i, j)] + self.qc[(j, i)])
            rho_e = self._adapt(rho_e, primal_e, dual_e)
            rho_c = self._adapt(rho_c, primal_c, dual_c)
            history.append(AdmmIteration(iteration, primal_e, primal_c, dual_e, dual_c, rho_e, rho_c))
            if max(primal_e, primal_c, dual_e, dual_c) <= m.quantity_admm_tolerance:
                converged = True
                break

        # Reconcile the two private announcements into an exactly antisymmetric
        # executable trade. At convergence this projection is numerically null.
        trades_e = {(i, j): ((self.qe[(i, j)] - self.qe[(j, i)]) / 2).tolist() for i, j in self.pairs}
        trades_c = {(i, j): ((self.qc[(i, j)] - self.qc[(j, i)]) / 2).tolist() for i, j in self.pairs}
        zero_dual = {pair: np.zeros(self.p.periods) for pair in self.pairs}
        polished: dict[int, LocalParkSolution] = {}
        for i in range(self.n):
            fixed_e: dict[int, np.ndarray] = {}
            fixed_c: dict[int, np.ndarray] = {}
            for j in range(self.n):
                if i == j:
                    continue
                pair = min(i, j), max(i, j)
                sign = 1.0 if i < j else -1.0
                fixed_e[j] = sign * np.asarray(trades_e[pair])
                fixed_c[j] = sign * np.asarray(trades_c[pair])
            polished[i] = LocalParkMilpSolver(
                self.p, i,
                {j: -fixed_e[j] for j in fixed_e},
                {j: -fixed_c[j] for j in fixed_c},
                zero_dual, zero_dual, 0.0, 0.0,
                fixed_binaries.get(i), fixed_e, fixed_c,
            ).solve()
            if polished[i].status != "OPTIMAL":
                return self._failed(f"post-ADMM dispatch failed for park {i}"), history
        local = polished
        costs = {self.p.parks[i].name: local[i].operating_cost for i in range(self.n)}
        carbon = {self.p.parks[i].name: local[i].carbon_cost for i in range(self.n)}
        schedules = {self.p.parks[i].name: local[i].schedule for i in range(self.n)}
        result = OptimizationResult(
            status="OPTIMAL" if converged else "ADMM_MAX_ITERATIONS",
            objective=sum(costs.values()),
            park_costs=costs,
            schedules=schedules,
            electricity_trade=trades_e,
            carbon_trade=trades_c,
            carbon_costs=carbon,
            diagnostics={
                "method": "distributed_quantity_admm",
                "converged": converged,
                "iterations": len(history),
                "final_residuals": history[-1].__dict__ if history else {},
                "quadratic_model": "MILP mode selection plus exact continuous quadratic refinement",
                "binary_strategy": "fixed after first local solve" if m.admm_freeze_binary_after_first else "updated every iteration",
                "continuous_refinement_acceptance": {
                    "accepted": refinement_accepted,
                    "attempted": refinement_attempts,
                },
                "post_admm_dispatch": "trades projected to exact antisymmetry and local schedules re-solved",
            },
        )
        return result, history

    def _adapt(self, rho: float, primal: float, dual: float) -> float:
        m = self.p.market
        if primal > 10 * max(dual, 1e-16):
            rho *= m.admm_rho_scale
        elif dual > 10 * max(primal, 1e-16):
            rho /= m.admm_rho_scale
        return min(m.quantity_admm_rho_max, max(m.quantity_admm_rho_min, rho))

    def _failed(self, message: str) -> OptimizationResult:
        return OptimizationResult("LOCAL_SOLVE_FAILED", math.nan, diagnostics={"message": message})
