from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from data_objects.models import AdmmIteration, OptimizationResult, ZeroCarbonProblem


class PriceAdmmSolver:
    """Distributed asymmetric Nash price bargaining, equations (19)-(23)."""

    def __init__(self, problem: ZeroCarbonProblem, quantity: OptimizationResult,
                 standalone_costs: dict[str, float]) -> None:
        self.p = problem
        self.quantity = quantity
        self.standalone = standalone_costs
        self.n = len(problem.parks)
        self.pairs = [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]
        self.qe = self._directed(quantity.electricity_trade)
        self.qc = self._directed(quantity.carbon_trade)
        self.theta = self._bargaining_weights()

    def _directed(self, trades: dict[tuple[int, int], list[float]]) -> dict[tuple[int, int], np.ndarray]:
        directed: dict[tuple[int, int], np.ndarray] = {}
        for i, j in self.pairs:
            values = np.asarray(trades.get((i, j), [0.0] * self.p.periods), dtype=float)
            directed[(i, j)] = values
            directed[(j, i)] = -values
        return directed

    def _bargaining_weights(self) -> dict[str, float]:
        m = self.p.market
        metrics: dict[int, tuple[float, float, float, float]] = {}
        for i in range(self.n):
            ev = np.concatenate([self.qe[(i, j)] for j in range(self.n) if j != i]) if self.n > 1 else np.zeros(1)
            cv = np.concatenate([self.qc[(i, j)] for j in range(self.n) if j != i]) if self.n > 1 else np.zeros(1)
            metrics[i] = (float(np.maximum(ev, 0).sum()), float(np.maximum(-ev, 0).sum()),
                          float(np.maximum(cv, 0).sum()), float(np.maximum(-cv, 0).sum()))
        maxima = [max((metrics[i][k] for i in range(self.n)), default=0.0) for k in range(4)]
        raw: dict[str, float] = {}
        for i, park in enumerate(self.p.parks):
            e = sum(metrics[i][k] / maxima[k] if maxima[k] > 0 else 0.0 for k in (0, 1))
            c = sum(metrics[i][k] / maxima[k] if maxima[k] > 0 else 0.0 for k in (2, 3))
            raw[park.name] = max(0.0, park.bargaining_power) * (
                m.electricity_bargaining_share * e + m.carbon_bargaining_share * c)
        total = sum(raw.values())
        if total <= 0:
            return {park.name: 1 / self.n for park in self.p.parks}
        return {name: value / total for name, value in raw.items()}

    def solve(self) -> tuple[dict[tuple[int, int], list[float]], dict[tuple[int, int], list[float]],
                             dict[str, float], list[AdmmIteration], dict]:
        m, t_count = self.p.market, self.p.periods
        if m.p2p_e_capacity <= 0 and m.p2p_c_capacity <= 0:
            return {}, {}, dict(self.standalone), [], {
                "converged": True,
                "iterations": 0,
                "local_warnings": [],
                "final_residuals": {},
                "reason": "no P2P market is enabled",
            }
        pe = {(i, j): (np.asarray(m.buy_price) + np.asarray(m.sell_price)) / 2
              for i in range(self.n) for j in range(self.n) if i != j}
        pc = {(i, j): np.full(t_count, m.carbon_price / 2)
              for i in range(self.n) for j in range(self.n) if i != j}
        le = {pair: np.zeros(t_count) for pair in self.pairs}
        lc = {pair: np.zeros(t_count) for pair in self.pairs}
        rho_e, rho_c = m.price_admm_rho_e, m.price_admm_rho_c
        history: list[AdmmIteration] = []
        converged = not self.pairs
        failures: list[str] = []
        for iteration in range(1, m.admm_max_iterations + 1):
            old_e = {key: value.copy() for key, value in pe.items()}
            old_c = {key: value.copy() for key, value in pc.items()}
            for i in range(self.n):
                neighbors = [j for j in range(self.n) if j != i]
                size = len(neighbors) * t_count
                x0 = np.concatenate([np.concatenate([pe[(i, j)] for j in neighbors]),
                                     np.concatenate([pc[(i, j)] for j in neighbors])])
                bounds = []
                e_min = m.p2p_e_price_min or m.sell_price
                e_max = m.p2p_e_price_max or m.buy_price
                for _ in neighbors:
                    bounds.extend(zip(e_min, e_max))
                for _ in neighbors:
                    bounds.extend([(0.0, m.carbon_price)] * t_count)

                base_gain = self.standalone[self.p.parks[i].name] - self.quantity.park_costs[self.p.parks[i].name]
                theta = self.theta[self.p.parks[i].name]

                def unpack(x: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
                    e = {j: x[k*t_count:(k+1)*t_count] for k, j in enumerate(neighbors)}
                    c = {j: x[size+k*t_count:size+(k+1)*t_count] for k, j in enumerate(neighbors)}
                    return e, c

                def gain(x: np.ndarray) -> float:
                    e, c = unpack(x)
                    revenue = sum(float(np.dot(e[j], self.qe[(i, j)])) * self.p.duration_hours
                                  + float(np.dot(c[j], self.qc[(i, j)])) for j in neighbors)
                    return base_gain + revenue

                def objective(x: np.ndarray) -> float:
                    e, c = unpack(x)
                    g = max(gain(x), 1e-9)
                    value = -theta * np.log(g)
                    for j in neighbors:
                        pair = min(i, j), max(i, j)
                        sign = 1.0 if i < j else -1.0
                        de = sign * (e[j] - pe[(j, i)])
                        dc = sign * (c[j] - pc[(j, i)])
                        value += float(np.dot(le[pair], de) + 0.5*rho_e*np.dot(de, de))
                        value += float(np.dot(lc[pair], dc) + 0.5*rho_c*np.dot(dc, dc))
                    return value

                opt = minimize(objective, x0, method="SLSQP", bounds=bounds,
                               constraints={"type": "ineq", "fun": lambda x: gain(x) - 1e-7},
                               options={"maxiter": 300, "ftol": 1e-10})
                if not opt.success:
                    failures.append(f"{self.p.parks[i].name}: {opt.message}")
                e, c = unpack(opt.x)
                for j in neighbors:
                    pe[(i, j)] = e[j]
                    pc[(i, j)] = c[j]

            primal_e = sum(float(np.dot(pe[(i, j)] - pe[(j, i)], pe[(i, j)] - pe[(j, i)])) for i, j in self.pairs)
            primal_c = sum(float(np.dot(pc[(i, j)] - pc[(j, i)], pc[(i, j)] - pc[(j, i)])) for i, j in self.pairs)
            dual_e = sum(float(np.dot(pe[key] - old_e[key], pe[key] - old_e[key])) for key in pe)
            dual_c = sum(float(np.dot(pc[key] - old_c[key], pc[key] - old_c[key])) for key in pc)
            for i, j in self.pairs:
                le[(i, j)] += rho_e * (pe[(i, j)] - pe[(j, i)])
                lc[(i, j)] += rho_c * (pc[(i, j)] - pc[(j, i)])
            rho_e = self._adapt(rho_e, primal_e, dual_e)
            rho_c = self._adapt(rho_c, primal_c, dual_c)
            history.append(AdmmIteration(iteration, primal_e, primal_c, dual_e, dual_c, rho_e, rho_c))
            if max(primal_e, primal_c, dual_e, dual_c) <= m.price_admm_tolerance:
                converged = True
                break

        consensus_e = {(i, j): ((pe[(i, j)] + pe[(j, i)]) / 2).tolist() for i, j in self.pairs}
        consensus_c = {(i, j): ((pc[(i, j)] + pc[(j, i)]) / 2).tolist() for i, j in self.pairs}
        final_costs = {}
        for i, park in enumerate(self.p.parks):
            revenue = 0.0
            for j in range(self.n):
                if i == j:
                    continue
                pair = min(i, j), max(i, j)
                revenue += float(np.dot(consensus_e[pair], self.qe[(i, j)])) * self.p.duration_hours
                revenue += float(np.dot(consensus_c[pair], self.qc[(i, j)]))
            final_costs[park.name] = self.quantity.park_costs[park.name] - revenue
        diagnostics = {"converged": converged, "iterations": len(history), "local_warnings": failures,
                       "final_residuals": history[-1].__dict__ if history else {}}
        return consensus_e, consensus_c, final_costs, history, diagnostics

    def _adapt(self, rho: float, primal: float, dual: float) -> float:
        m = self.p.market
        if primal > 10 * max(dual, 1e-16):
            rho *= m.admm_rho_scale
        elif dual > 10 * max(primal, 1e-16):
            rho /= m.admm_rho_scale
        return min(m.price_admm_rho_max, max(m.price_admm_rho_min, rho))
