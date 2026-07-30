from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from data_objects.models import OptimizationResult, ZeroCarbonProblem


class CoalitionMilpSolver:
    """Central benchmark, not the document's distributed solution algorithm.

    P2P transfers are represented once per unordered park pair. Positive values
    mean export from the lower indexed park to the higher indexed park, which
    enforces q_ij = -q_ji by construction. The S1-S5 production path is
    DistributedNashSolver; this class supplies disagreement points and checks.
    """

    def __init__(self, problem: ZeroCarbonProblem, allow_trading: bool = True):
        self.p = problem
        self.allow_trading = allow_trading
        self.names: list[str] = []
        self.index: dict[str, int] = {}
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integrality: list[int] = []
        self.c: list[float] = []
        self.rows: list[dict[int, float]] = []
        self.row_lb: list[float] = []
        self.row_ub: list[float] = []

    def _var(self, name: str, lb: float = 0.0, ub: float = math.inf,
             cost: float = 0.0, integer: bool = False) -> int:
        idx = len(self.names)
        self.names.append(name); self.index[name] = idx
        self.lb.append(lb); self.ub.append(ub); self.c.append(cost)
        self.integrality.append(1 if integer else 0)
        return idx

    def _add(self, terms: dict[int, float], lb: float, ub: float) -> None:
        self.rows.append({k: v for k, v in terms.items() if abs(v) > 1e-12})
        self.row_lb.append(lb); self.row_ub.append(ub)

    def _eq(self, terms: dict[int, float], rhs: float) -> None:
        self._add(terms, rhs, rhs)

    def _get(self, prefix: str, i: int, t: int) -> int:
        return self.index[f"{prefix}_{i}_{t}"]

    def solve(self) -> OptimizationResult:
        self._validate()
        self._build_variables()
        self._build_constraints()
        matrix = self._matrix()
        result = milp(c=np.asarray(self.c), integrality=np.asarray(self.integrality),
                      bounds=Bounds(self.lb, self.ub),
                      constraints=LinearConstraint(matrix, self.row_lb, self.row_ub),
                      options={"time_limit": 120})
        if not result.success or result.x is None:
            return OptimizationResult(status=str(result.message), objective=float("nan"),
                                      diagnostics={"solver_status": int(result.status)})
        return self._interpret(result.x, float(result.fun), result.message)

    def _validate(self) -> None:
        if not self.p.parks:
            raise ValueError("at least one park is required")
        if self.p.periods <= 0 or self.p.duration_hours <= 0:
            raise ValueError("periods and duration_hours must be positive")
        for field in (self.p.market.buy_price, self.p.market.sell_price):
            if len(field) != self.p.periods:
                raise ValueError("market price arrays must match periods")
        for park in self.p.parks:
            if len(park.base_load_kw) != self.p.periods or len(park.renewable_kw) != self.p.periods:
                raise ValueError(f"load and renewable arrays for {park.name} must match periods")
            if park.storage_min_kwh > park.storage_initial_kwh or park.storage_initial_kwh > park.storage_max_kwh:
                raise ValueError(f"invalid storage initial energy for {park.name}")

    def _build_variables(self) -> None:
        dt, m = self.p.duration_hours, self.p.market
        for i, park in enumerate(self.p.parks):
            for t in range(self.p.periods):
                self._var(f"buy_{i}_{t}", cost=m.buy_price[t] * dt)
                self._var(f"sell_{i}_{t}", cost=-m.sell_price[t] * dt)
                self._var(f"esc_{i}_{t}", ub=park.storage_charge_max_kw, cost=m.storage_charge_cost * dt)
                self._var(f"esd_{i}_{t}", ub=park.storage_discharge_max_kw, cost=m.storage_discharge_cost * dt)
                self._var(f"esmode_{i}_{t}", ub=1, integer=True)
                cut_ratio = (park.cut_ratio or [0.0] * self.p.periods)[t]
                self._var(f"cut_{i}_{t}", ub=1 if cut_ratio > 0 else 0,
                          cost=(m.cut_unit_cost * cut_ratio * park.base_load_kw[t] * dt + m.cut_fixed_cost), integer=True)
                self._var(f"evc_{i}_{t}", ub=park.ev_charge_max_kw)
                self._var(f"evd_{i}_{t}", ub=park.ev_discharge_max_kw,
                          cost=m.ev_discharge_compensation * dt)
                self._var(f"evmode_{i}_{t}", ub=1, integer=True)
            for t in range(self.p.periods + 1):
                self._var(f"soc_{i}_{t}", lb=park.storage_min_kwh, ub=park.storage_max_kwh)
                ev_max = park.ev_capacity_kwh if park.ev_capacity_kwh > 0 else 0
                self._var(f"evsoc_{i}_{t}", lb=0.2 * ev_max, ub=ev_max)
            if park.shift_duration > 0 and park.shift_power_kw > 0:
                allowed_end = park.shift_end if park.shift_end is not None else self.p.periods
                last_start = min(allowed_end - park.shift_duration, self.p.periods - park.shift_duration)
                for s in range(max(0, park.shift_start), max(0, last_start) + 1):
                    self._var(
                        f"shiftstart_{i}_{s}",
                        ub=1,
                        cost=m.shift_unit_cost * park.shift_power_kw * park.shift_duration * dt,
                        integer=True,
                    )
            self._var(f"carbon_neg_{i}", ub=max(park.carbon_allowance, 0.0), cost=-0.4 * m.carbon_price)
            slopes = [1.0, 1 + m.carbon_beta, 1 + 2*m.carbon_beta, 1 + 3*m.carbon_beta]
            for k, slope in enumerate(slopes):
                upper = m.carbon_segment_length if k < 3 else math.inf
                self._var(f"carbon_pos_{i}_{k}", ub=upper, cost=m.carbon_price * slope)
        cap_e = self.p.market.p2p_e_capacity if self.allow_trading else 0.0
        cap_c = self.p.market.p2p_c_capacity if self.allow_trading else 0.0
        for i in range(len(self.p.parks)):
            for j in range(i + 1, len(self.p.parks)):
                for t in range(self.p.periods):
                    self._var(f"qe_{i}_{j}_{t}", lb=-cap_e, ub=cap_e)
                    self._var(f"qc_{i}_{j}_{t}", lb=-cap_c, ub=cap_c)

    def _build_constraints(self) -> None:
        dt, market = self.p.duration_hours, self.p.market
        n = len(self.p.parks)
        for i, park in enumerate(self.p.parks):
            self._eq({self.index[f"soc_{i}_0"]: 1}, park.storage_initial_kwh)
            self._eq({self.index[f"soc_{i}_{self.p.periods}"]: 1}, park.storage_initial_kwh)
            self._eq({self.index[f"evsoc_{i}_0"]: 1}, park.ev_initial_kwh)
            self._eq({self.index[f"evsoc_{i}_{self.p.periods}"]: 1}, park.ev_initial_kwh)
            shift_vars = [idx for name, idx in self.index.items() if name.startswith(f"shiftstart_{i}_")]
            if park.shift_duration > 0 and park.shift_power_kw > 0:
                self._eq({idx: 1 for idx in shift_vars}, 1)
            elif shift_vars:
                self._eq({idx: 1 for idx in shift_vars}, 0)
            carbon_balance: dict[int, float] = {self.index[f"carbon_neg_{i}"]: 1}
            for k in range(4): carbon_balance[self.index[f"carbon_pos_{i}_{k}"]] = -1
            carbon_rhs = park.carbon_allowance
            for t in range(self.p.periods):
                esc, esd, mode = self._get("esc", i, t), self._get("esd", i, t), self._get("esmode", i, t)
                self._add({esc: 1, mode: -park.storage_charge_max_kw}, -math.inf, 0)
                self._add({esd: 1, mode: park.storage_discharge_max_kw}, -math.inf, park.storage_discharge_max_kw)
                self._eq({self.index[f"soc_{i}_{t+1}"]: 1, self.index[f"soc_{i}_{t}"]: -1,
                          esc: -dt*park.charge_efficiency, esd: dt/park.discharge_efficiency}, 0)
                evc, evd, evmode = self._get("evc", i, t), self._get("evd", i, t), self._get("evmode", i, t)
                self._add({evc: 1, evmode: -park.ev_charge_max_kw}, -math.inf, 0)
                self._add({evd: 1, evmode: park.ev_discharge_max_kw}, -math.inf, park.ev_discharge_max_kw)
                self._eq({self.index[f"evsoc_{i}_{t+1}"]: 1, self.index[f"evsoc_{i}_{t}"]: -1,
                          evc: -dt*park.charge_efficiency, evd: dt/park.discharge_efficiency}, 0)
                cut_ratio = (park.cut_ratio or [0.0] * self.p.periods)[t]
                balance = {self._get("buy", i, t): 1, self._get("sell", i, t): -1,
                           esd: 1, esc: -1, evd: 1, evc: -1,
                           self._get("cut", i, t): cut_ratio * park.base_load_kw[t]}
                for sidx in shift_vars:
                    s = int(self.names[sidx].rsplit("_", 1)[1])
                    if s <= t < s + park.shift_duration:
                        balance[sidx] = -park.shift_power_kw
                for j in range(n):
                    if i == j: continue
                    a, b = sorted((i, j))
                    q = self.index[f"qe_{a}_{b}_{t}"]
                    balance[q] = -1 if i == a else 1
                    qc = self.index[f"qc_{a}_{b}_{t}"]
                    carbon_balance[qc] = carbon_balance.get(qc, 0) + (1 if i == a else -1)
                self._eq(balance, park.base_load_kw[t] - park.renewable_kw[t])
                carbon_balance[self._get("buy", i, t)] = carbon_balance.get(self._get("buy", i, t), 0) + market.grid_emission_factor * dt
            self._eq(carbon_balance, carbon_rhs)

    def _matrix(self):
        rr, cc, vv = [], [], []
        for r, row in enumerate(self.rows):
            for c, value in row.items(): rr.append(r); cc.append(c); vv.append(value)
        return coo_matrix((vv, (rr, cc)), shape=(len(self.rows), len(self.names))).tocsr()

    def _interpret(self, x: np.ndarray, objective: float, message: str) -> OptimizationResult:
        dt, m = self.p.duration_hours, self.p.market
        schedules, park_costs, carbon_costs = {}, {}, {}
        get: Callable[[str], float] = lambda name: float(x[self.index[name]])
        for i, park in enumerate(self.p.parks):
            fields = {k: [get(f"{k}_{i}_{t}") for t in range(self.p.periods)]
                      for k in ("buy", "sell", "esc", "esd", "cut", "evc", "evd")}
            fields["soc"] = [get(f"soc_{i}_{t}") for t in range(self.p.periods + 1)]
            carbon_cost = -0.4*m.carbon_price*get(f"carbon_neg_{i}") + sum(
                m.carbon_price*(1+k*m.carbon_beta)*get(f"carbon_pos_{i}_{k}") for k in range(4))
            cost = carbon_cost
            for t in range(self.p.periods):
                ratio = (park.cut_ratio or [0.0]*self.p.periods)[t]
                cost += (m.buy_price[t]*fields["buy"][t] - m.sell_price[t]*fields["sell"][t]
                         + m.storage_charge_cost*fields["esc"][t] + m.storage_discharge_cost*fields["esd"][t]
                         + m.ev_discharge_compensation*fields["evd"][t]
                         + (m.cut_unit_cost*ratio*park.base_load_kw[t] + m.cut_fixed_cost)*fields["cut"][t]) * dt
            cost += sum(get(name)*self.c[idx] for name, idx in self.index.items() if name.startswith(f"shiftstart_{i}_"))
            schedules[park.name] = fields; park_costs[park.name] = cost; carbon_costs[park.name] = carbon_cost
        qe, qc = {}, {}
        for i in range(len(self.p.parks)):
            for j in range(i+1, len(self.p.parks)):
                qe[(i,j)] = [get(f"qe_{i}_{j}_{t}") for t in range(self.p.periods)]
                qc[(i,j)] = [get(f"qc_{i}_{j}_{t}") for t in range(self.p.periods)]
        return OptimizationResult("OPTIMAL", objective, park_costs, schedules, qe, qc, carbon_costs,
                                  diagnostics={"message": str(message), "variables": len(self.names), "constraints": len(self.rows)})
