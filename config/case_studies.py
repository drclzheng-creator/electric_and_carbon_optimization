from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from config.defaults import default_problem
from data_objects.models import ZeroCarbonProblem


def base_case_problem(periods: int = 24) -> ZeroCarbonProblem:
    problem = default_problem(parks=3, periods=periods)
    for idx, park in enumerate(problem.parks):
        park.storage_initial_kwh = 300 + 40 * idx
        park.storage_min_kwh = 100
        park.storage_max_kwh = 900
        park.storage_charge_max_kw = 220 + 40 * idx
        park.storage_discharge_max_kw = 220 + 40 * idx
        park.cut_ratio = [0.08 if 17 <= t < 21 else 0.0 for t in range(periods)]
        park.shift_power_kw = 35 + 10 * idx
        park.shift_duration = 2
        park.shift_start = 9
        park.shift_end = 16
        park.ev_capacity_kwh = 220 + 30 * idx
        park.ev_initial_kwh = 110 + 15 * idx
        park.ev_charge_max_kw = 70 + 10 * idx
        park.ev_discharge_max_kw = 55 + 10 * idx
        park.carbon_allowance = sum(park.base_load_kw) * problem.duration_hours * 0.55 * (0.82 + 0.04 * idx)
    return problem


def case_study_problems(periods: int = 24) -> dict[str, ZeroCarbonProblem]:
    base = base_case_problem(periods)

    electricity_only = deepcopy(base)
    market = electricity_only.market
    embedded_carbon_ceiling = [
        price + market.grid_emission_factor * market.carbon_price * (1 + 3 * market.carbon_beta)
        for price in market.buy_price
    ]
    electricity_only.market = replace(
        market,
        p2p_e_capacity=500.0,
        p2p_c_capacity=0.0,
        p2p_e_price_max=embedded_carbon_ceiling,
        quantity_admm_rho_e=5.0,
        quantity_admm_rho_min=5.0,
        quantity_admm_rho_max=5.0,
    )

    carbon_only = deepcopy(base)
    carbon_only.market = replace(
        carbon_only.market,
        p2p_e_capacity=0.0,
        p2p_c_capacity=500.0,
    )

    electricity_carbon = deepcopy(base)
    electricity_carbon.market = replace(electricity_carbon.market, p2p_e_capacity=500.0, p2p_c_capacity=500.0)

    return {
        "case_1_electricity_p2p": electricity_only,
        "case_2_carbon_p2p": carbon_only,
        "case_3_electricity_carbon_p2p": electricity_carbon,
    }
