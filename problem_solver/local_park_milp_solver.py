from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import coo_matrix

from data_objects.models import ZeroCarbonProblem


@dataclass
class LocalParkSolution:
    status: str
    operating_cost: float
    carbon_cost: float
    schedule: dict[str, list[float]]
    electricity_trade: dict[int, list[float]]
    carbon_trade: dict[int, list[float]]
    binary_values: dict[str, int]
    refinement_accepted: bool = False


class LocalParkMilpSolver:
    """MILP approximation of one park's augmented-Lagrangian problem.

    The physical constraints remain hard local constraints. Only q_ij + q_ji = 0
    is relaxed. The convex squared penalty is represented by supporting tangents;
    this keeps each private park problem solvable by SciPy/HiGHS.
    """

    def __init__(
        self,
        problem: ZeroCarbonProblem,
        park_index: int,
        neighbor_e: dict[int, np.ndarray],
        neighbor_c: dict[int, np.ndarray],
        dual_e: dict[tuple[int, int], np.ndarray],
        dual_c: dict[tuple[int, int], np.ndarray],
        rho_e: float,
        rho_c: float,
        fixed_binaries: dict[str, int] | None = None,
        fixed_electricity_trade: dict[int, np.ndarray] | None = None,
        fixed_carbon_trade: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.p = problem
        self.i = park_index
        self.park = problem.parks[park_index]
        self.neighbor_e = neighbor_e
        self.neighbor_c = neighbor_c
        self.dual_e = dual_e
        self.dual_c = dual_c
        self.rho_e = rho_e
        self.rho_c = rho_c
        self.fixed_binaries = fixed_binaries or {}
        self.fixed_electricity_trade = fixed_electricity_trade or {}
        self.fixed_carbon_trade = fixed_carbon_trade or {}
        self.refinement_accepted = False
        self.names: list[str] = []
        self.index: dict[str, int] = {}
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integrality: list[int] = []
        self.cost: list[float] = []
        self.rows: list[dict[int, float]] = []
        self.row_lb: list[float] = []
        self.row_ub: list[float] = []

    def _var(self, name: str, lb: float = 0.0, ub: float = math.inf,
             cost: float = 0.0, integer: bool = False) -> int:
        idx = len(self.names)
        self.names.append(name)
        self.index[name] = idx
        self.lb.append(lb)
        self.ub.append(ub)
        self.cost.append(cost)
        self.integrality.append(int(integer))
        if integer and name in self.fixed_binaries:
            self.lb[-1] = self.ub[-1] = float(self.fixed_binaries[name])
        return idx

    def _add(self, terms: dict[int, float], lb: float, ub: float) -> None:
        self.rows.append({idx: value for idx, value in terms.items() if abs(value) > 1e-12})
        self.row_lb.append(lb)
        self.row_ub.append(ub)

    def _eq(self, terms: dict[int, float], rhs: float) -> None:
        self._add(terms, rhs, rhs)

    def _pair(self, j: int) -> tuple[int, int]:
        return min(self.i, j), max(self.i, j)

    def solve(self) -> LocalParkSolution:
        self._build_variables()
        self._build_constraints()
        rr: list[int] = []
        cc: list[int] = []
        vv: list[float] = []
        for r, row in enumerate(self.rows):
            for c, value in row.items():
                rr.append(r); cc.append(c); vv.append(value)
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(self.rows), len(self.names))).tocsr()
        result = milp(
            c=np.asarray(self.cost),
            integrality=np.asarray(self.integrality),
            bounds=Bounds(self.lb, self.ub),
            constraints=LinearConstraint(matrix, self.row_lb, self.row_ub),
            options={"time_limit": 120},
        )
        if not result.success or result.x is None:
            return LocalParkSolution(str(result.message), math.nan, math.nan, {}, {}, {}, {}, False)
        # The MILP selects local binary operating modes. With those modes fixed,
        # refine all continuous variables using the exact quadratic ADMM term.
        # This avoids the cycling that a finite piecewise-linear grid can cause.
        if self.p.market.admm_exact_continuous_refinement:
            return self._interpret(self._continuous_refinement(result.x))
        return self._interpret(result.x)

    def _continuous_refinement(self, initial: np.ndarray) -> np.ndarray:
        linear = np.asarray(self.cost, dtype=float).copy()
        auxiliary = np.asarray([name.startswith(("ze_", "zc_")) for name in self.names])
        integer = np.asarray(self.integrality, dtype=bool)
        active = ~(auxiliary | integer)
        active_indices = np.flatnonzero(active)
        position = {full: reduced for reduced, full in enumerate(active_indices)}
        fixed = initial.copy()
        fixed[integer] = np.round(fixed[integer])
        linear_active = linear[active]
        q_terms: list[tuple[int, float, float]] = []
        for j in range(len(self.p.parks)):
            if j == self.i:
                continue
            for t in range(self.p.periods):
                q_terms.append((position[self.index[f"qe_{j}_{t}"]], float(self.neighbor_e[j][t]), self.rho_e))
                q_terms.append((position[self.index[f"qc_{j}_{t}"]], float(self.neighbor_c[j][t]), self.rho_c))

        def objective(y: np.ndarray) -> float:
            value = float(np.dot(linear_active, y))
            for idx, neighbor, rho in q_terms:
                residual = y[idx] + neighbor
                value += 0.5 * rho * residual * residual
            return value

        def gradient(y: np.ndarray) -> np.ndarray:
            grad = linear_active.copy()
            for idx, neighbor, rho in q_terms:
                grad[idx] += rho * (y[idx] + neighbor)
            return grad
        # Tangent epigraph rows belong only to the MILP mode-selection step.
        # Build the exact refinement constraints from physical rows alone.
        physical_rows = []
        physical_lb = []
        physical_ub = []
        for row, lb, ub in zip(self.rows, self.row_lb, self.row_ub):
            if any(self.names[idx].startswith(("ze_", "zc_")) for idx in row):
                continue
            physical_rows.append(row); physical_lb.append(lb); physical_ub.append(ub)
        rr: list[int] = []
        cc: list[int] = []
        vv: list[float] = []
        for r, row in enumerate(physical_rows):
            for c, value in row.items():
                rr.append(r); cc.append(c); vv.append(value)
        physical = coo_matrix((vv, (rr, cc)), shape=(len(physical_rows), len(self.names))).tocsr()
        fixed_effect = physical[:, ~active] @ fixed[~active]
        physical = physical[:, active]
        physical_lb = np.asarray(physical_lb) - fixed_effect
        physical_ub = np.asarray(physical_ub) - fixed_effect
        equality = np.isclose(physical_lb, physical_ub)
        constraints = []
        if equality.any():
            constraints.append(LinearConstraint(physical[equality], physical_lb[equality], physical_ub[equality]))
        if (~equality).any():
            constraints.append(LinearConstraint(physical[~equality], physical_lb[~equality], physical_ub[~equality]))

        refined = minimize(
            objective,
            initial[active],
            jac=gradient,
            method="SLSQP",
            bounds=Bounds(np.asarray(self.lb)[active], np.asarray(self.ub)[active]),
            constraints=constraints,
            options={"maxiter": 150, "ftol": 1e-8},
        )
        candidate = refined.x
        activity = physical @ candidate
        violation = max(
            float(np.max(np.maximum(physical_lb - activity, 0), initial=0.0)),
            float(np.max(np.maximum(activity - physical_ub, 0), initial=0.0)),
            float(np.max(np.maximum(np.asarray(self.lb)[active] - candidate, 0), initial=0.0)),
            float(np.max(np.maximum(candidate - np.asarray(self.ub)[active], 0), initial=0.0)),
        )
        if not np.all(np.isfinite(candidate)) or violation > 1e-5:
            return initial
        result = fixed
        result[active] = candidate
        self.refinement_accepted = True
        return result

    def _build_variables(self) -> None:
        p, m, dt = self.park, self.p.market, self.p.duration_hours
        for t in range(self.p.periods):
            self._var(f"buy_{t}", cost=m.buy_price[t] * dt)
            self._var(f"sell_{t}", cost=-m.sell_price[t] * dt)
            self._var(f"esc_{t}", ub=p.storage_charge_max_kw, cost=m.storage_charge_cost * dt)
            self._var(f"esd_{t}", ub=p.storage_discharge_max_kw, cost=m.storage_discharge_cost * dt)
            self._var(f"esmode_{t}", ub=1, integer=True)
            cut_ratio = (p.cut_ratio or [0.0] * self.p.periods)[t]
            self._var(f"cut_{t}", ub=int(cut_ratio > 0),
                      cost=m.cut_unit_cost * cut_ratio * p.base_load_kw[t] * dt + m.cut_fixed_cost,
                      integer=True)
            self._var(f"evc_{t}", ub=p.ev_charge_max_kw)
            self._var(f"evd_{t}", ub=p.ev_discharge_max_kw,
                      cost=m.ev_discharge_compensation * dt)
            self._var(f"evmode_{t}", ub=1, integer=True)
        for t in range(self.p.periods + 1):
            self._var(f"soc_{t}", lb=p.storage_min_kwh, ub=p.storage_max_kwh)
            self._var(f"evsoc_{t}", lb=0.2 * p.ev_capacity_kwh, ub=p.ev_capacity_kwh)
        if p.shift_duration > 0 and p.shift_power_kw > 0:
            allowed_end = p.shift_end if p.shift_end is not None else self.p.periods
            last = min(allowed_end - p.shift_duration, self.p.periods - p.shift_duration)
            for start in range(max(0, p.shift_start), max(0, last) + 1):
                self._var(f"shiftstart_{start}", ub=1,
                          cost=m.shift_unit_cost * p.shift_power_kw * p.shift_duration * dt,
                          integer=True)
        self._var("carbon_neg", ub=max(p.carbon_allowance, 0.0), cost=-0.4 * m.carbon_price)
        for k, slope in enumerate((1, 1 + m.carbon_beta, 1 + 2*m.carbon_beta, 1 + 3*m.carbon_beta)):
            self._var(f"carbon_pos_{k}", ub=m.carbon_segment_length if k < 3 else math.inf,
                      cost=m.carbon_price * slope)
        for j in range(len(self.p.parks)):
            if j == self.i:
                continue
            pair = self._pair(j)
            for t in range(self.p.periods):
                qe = self._var(f"qe_{j}_{t}", lb=-m.p2p_e_capacity, ub=m.p2p_e_capacity,
                               cost=float(self.dual_e[pair][t]))
                qc = self._var(f"qc_{j}_{t}", lb=-m.p2p_c_capacity, ub=m.p2p_c_capacity,
                               cost=float(self.dual_c[pair][t]))
                if j in self.fixed_electricity_trade:
                    self.lb[qe] = self.ub[qe] = float(self.fixed_electricity_trade[j][t])
                if j in self.fixed_carbon_trade:
                    self.lb[qc] = self.ub[qc] = float(self.fixed_carbon_trade[j][t])
                ze = self._var(f"ze_{j}_{t}", cost=0.5 * self.rho_e)
                zc = self._var(f"zc_{j}_{t}", cost=0.5 * self.rho_c)
                center_e = -float(self.dual_e[pair][t]) / max(self.rho_e, 1e-12)
                center_c = -float(self.dual_c[pair][t]) / max(self.rho_c, 1e-12)
                radius_e = max(m.buy_price) / max(self.rho_e, 1e-12)
                radius_c = m.carbon_price * (1 + 3*m.carbon_beta) / max(self.rho_c, 1e-12)
                self._add_square_tangents(qe, ze, float(self.neighbor_e[j][t]),
                                          m.p2p_e_capacity, center_e, radius_e)
                self._add_square_tangents(qc, zc, float(self.neighbor_c[j][t]),
                                          m.p2p_c_capacity, center_c, radius_c)

    def _add_square_tangents(self, q: int, z: int, neighbor: float, capacity: float,
                             center: float, marginal_radius: float) -> None:
        if capacity <= 0:
            self._add({q: 1}, 0, 0)
            return
        segments = max(4, self.p.market.admm_quadratic_segments)
        coarse = np.linspace(-2 * capacity, 2 * capacity, min(8, segments) + 1)
        radius = min(2 * capacity, max(marginal_radius, capacity / segments))
        local = np.linspace(center - radius, center + radius, segments + 1)
        points = np.unique(np.clip(np.concatenate([coarse, local]), -2 * capacity, 2 * capacity))
        for point in points:
            # z >= 2*x0*(q + q_neighbor) - x0^2
            self._add({z: 1, q: -2 * float(point)},
                      2 * float(point) * neighbor - float(point) ** 2, math.inf)

    def _build_constraints(self) -> None:
        p, m, dt = self.park, self.p.market, self.p.duration_hours
        self._eq({self.index["soc_0"]: 1}, p.storage_initial_kwh)
        self._eq({self.index[f"soc_{self.p.periods}"]: 1}, p.storage_initial_kwh)
        self._eq({self.index["evsoc_0"]: 1}, p.ev_initial_kwh)
        self._eq({self.index[f"evsoc_{self.p.periods}"]: 1}, p.ev_initial_kwh)
        shifts = [idx for name, idx in self.index.items() if name.startswith("shiftstart_")]
        if shifts:
            self._eq({idx: 1 for idx in shifts}, 1)
        carbon = {self.index["carbon_neg"]: 1}
        for k in range(4):
            carbon[self.index[f"carbon_pos_{k}"]] = -1
        for t in range(self.p.periods):
            esc, esd, mode = (self.index[f"esc_{t}"], self.index[f"esd_{t}"], self.index[f"esmode_{t}"])
            self._add({esc: 1, mode: -p.storage_charge_max_kw}, -math.inf, 0)
            self._add({esd: 1, mode: p.storage_discharge_max_kw}, -math.inf, p.storage_discharge_max_kw)
            self._eq({self.index[f"soc_{t+1}"]: 1, self.index[f"soc_{t}"]: -1,
                      esc: -dt*p.charge_efficiency, esd: dt/p.discharge_efficiency}, 0)
            evc, evd, evmode = (self.index[f"evc_{t}"], self.index[f"evd_{t}"], self.index[f"evmode_{t}"])
            self._add({evc: 1, evmode: -p.ev_charge_max_kw}, -math.inf, 0)
            self._add({evd: 1, evmode: p.ev_discharge_max_kw}, -math.inf, p.ev_discharge_max_kw)
            self._eq({self.index[f"evsoc_{t+1}"]: 1, self.index[f"evsoc_{t}"]: -1,
                      evc: -dt*p.charge_efficiency, evd: dt/p.discharge_efficiency}, 0)
            ratio = (p.cut_ratio or [0.0] * self.p.periods)[t]
            balance = {
                self.index[f"buy_{t}"]: 1, self.index[f"sell_{t}"]: -1,
                esd: 1, esc: -1, evd: 1, evc: -1,
                self.index[f"cut_{t}"]: ratio * p.base_load_kw[t],
            }
            for idx in shifts:
                start = int(self.names[idx].split("_")[-1])
                if start <= t < start + p.shift_duration:
                    balance[idx] = -p.shift_power_kw
            for j in range(len(self.p.parks)):
                if j != self.i:
                    balance[self.index[f"qe_{j}_{t}"]] = -1
                    carbon[self.index[f"qc_{j}_{t}"]] = 1
            self._eq(balance, p.base_load_kw[t] - p.renewable_kw[t])
            carbon[self.index[f"buy_{t}"]] = m.grid_emission_factor * dt
        self._eq(carbon, p.carbon_allowance)

    def _interpret(self, x: np.ndarray) -> LocalParkSolution:
        p, m, dt = self.park, self.p.market, self.p.duration_hours
        get = lambda name: float(x[self.index[name]])
        schedule = {name: [get(f"{name}_{t}") for t in range(self.p.periods)]
                    for name in ("buy", "sell", "esc", "esd", "cut", "evc", "evd")}
        schedule["soc"] = [get(f"soc_{t}") for t in range(self.p.periods + 1)]
        carbon_cost = -0.4*m.carbon_price*get("carbon_neg") + sum(
            m.carbon_price*(1+k*m.carbon_beta)*get(f"carbon_pos_{k}") for k in range(4))
        operating_cost = carbon_cost
        for t in range(self.p.periods):
            ratio = (p.cut_ratio or [0.0] * self.p.periods)[t]
            operating_cost += dt * (
                m.buy_price[t]*schedule["buy"][t] - m.sell_price[t]*schedule["sell"][t]
                + m.storage_charge_cost*schedule["esc"][t]
                + m.storage_discharge_cost*schedule["esd"][t]
                + m.ev_discharge_compensation*schedule["evd"][t]
                + (m.cut_unit_cost*ratio*p.base_load_kw[t] + m.cut_fixed_cost)*schedule["cut"][t]
            )
        operating_cost += sum(get(name)*self.cost[idx] for name, idx in self.index.items()
                              if name.startswith("shiftstart_"))
        qe = {j: [get(f"qe_{j}_{t}") for t in range(self.p.periods)]
              for j in range(len(self.p.parks)) if j != self.i}
        qc = {j: [get(f"qc_{j}_{t}") for t in range(self.p.periods)]
              for j in range(len(self.p.parks)) if j != self.i}
        binaries = {name: int(round(get(name))) for name, idx in self.index.items() if self.integrality[idx]}
        return LocalParkSolution("OPTIMAL", operating_cost, carbon_cost, schedule, qe, qc,
                                 binaries, self.refinement_accepted)
