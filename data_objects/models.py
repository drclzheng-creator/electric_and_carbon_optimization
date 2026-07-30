from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class ParkConfig:
    name: str
    base_load_kw: list[float]
    renewable_kw: list[float]
    important_load_kw: list[float] | None = None
    storage_capacity_kwh: float = 1000.0
    storage_initial_kwh: float = 300.0
    storage_min_kwh: float = 100.0
    storage_max_kwh: float = 950.0
    storage_charge_max_kw: float = 400.0
    storage_discharge_max_kw: float = 400.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    ev_count: int = 0
    ev_charge_max_kw: float = 0.0
    ev_discharge_max_kw: float = 0.0
    ev_initial_kwh: float = 0.0
    ev_capacity_kwh: float = 0.0
    cut_ratio: list[float] | None = None
    shift_power_kw: float = 0.0
    shift_duration: int = 0
    shift_start: int = 0
    shift_end: int | None = None
    carbon_allowance: float = 0.0
    bargaining_power: float = 1.0
    carbon_weight: float = 0.5

@dataclass
class MarketConfig:
    buy_price: list[float]
    sell_price: list[float]
    p2p_e_price_min: list[float] | None = None
    p2p_e_price_max: list[float] | None = None
    carbon_price: float = 80.0
    carbon_beta: float = 0.25
    carbon_segment_length: float = 100.0
    grid_emission_factor: float = 0.55
    allowance_factor: float = 0.55
    storage_charge_cost: float = 0.01
    storage_discharge_cost: float = 0.01
    ev_discharge_compensation: float = 0.03
    cut_unit_cost: float = 0.20
    cut_fixed_cost: float = 2.0
    shift_unit_cost: float = 0.04
    p2p_e_capacity: float = 500.0
    p2p_c_capacity: float = 500.0
    electricity_bargaining_share: float = 0.5
    carbon_bargaining_share: float = 0.5
    quantity_admm_rho_e: float = 100.0
    quantity_admm_rho_c: float = 100.0
    price_admm_rho_e: float = 1.0
    price_admm_rho_c: float = 1.0
    admm_rho_min: float = 1e-3
    admm_rho_max: float = 1e3
    quantity_admm_rho_min: float = 100.0
    quantity_admm_rho_max: float = 1e3
    price_admm_rho_min: float = 1e-3
    price_admm_rho_max: float = 1e3
    admm_rho_scale: float = 2.0
    admm_tolerance: float = 1e-4
    quantity_admm_tolerance: float = 5.0
    price_admm_tolerance: float = 1e-3
    admm_max_iterations: int = 200
    admm_quadratic_segments: int = 16
    admm_exact_continuous_refinement: bool = True
    admm_freeze_binary_after_first: bool = True

@dataclass
class ZeroCarbonProblem:
    parks: list[ParkConfig]
    market: MarketConfig
    periods: int
    duration_hours: float = 1.0

@dataclass
class OptimizationResult:
    status: str
    objective: float
    park_costs: dict[str, float] = field(default_factory=dict)
    schedules: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    electricity_trade: dict[tuple[int, int], list[float]] = field(default_factory=dict)
    carbon_trade: dict[tuple[int, int], list[float]] = field(default_factory=dict)
    carbon_costs: dict[str, float] = field(default_factory=dict)
    nash: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdmmIteration:
    iteration: int
    primal_e: float
    primal_c: float
    dual_e: float
    dual_c: float
    rho_e: float
    rho_c: float


@dataclass
class DistributedNashResult:
    status: str
    quantity_result: OptimizationResult
    standalone_costs: dict[str, float]
    electricity_prices: dict[tuple[int, int], list[float]] = field(default_factory=dict)
    carbon_prices: dict[tuple[int, int], list[float]] = field(default_factory=dict)
    bargaining_weights: dict[str, float] = field(default_factory=dict)
    final_costs: dict[str, float] = field(default_factory=dict)
    quantity_history: list[AdmmIteration] = field(default_factory=list)
    price_history: list[AdmmIteration] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
