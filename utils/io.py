from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from data_objects.models import MarketConfig, OptimizationResult, ParkConfig, ZeroCarbonProblem


def problem_to_dict(problem: ZeroCarbonProblem) -> dict:
    return {
        "periods": problem.periods,
        "duration_hours": problem.duration_hours,
        "market": asdict(problem.market),
        "parks": [asdict(park) for park in problem.parks],
    }


def problem_from_dict(payload: dict) -> ZeroCarbonProblem:
    market = MarketConfig(**payload["market"])
    parks = [ParkConfig(**item) for item in payload["parks"]]
    return ZeroCarbonProblem(parks=parks, market=market, periods=int(payload["periods"]),
                             duration_hours=float(payload.get("duration_hours", 1.0)))


def problem_from_json(path: str | Path) -> ZeroCarbonProblem:
    return problem_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def result_to_dict(result: OptimizationResult) -> dict:
    return {
        "status": result.status,
        "objective": result.objective,
        "park_costs": result.park_costs,
        "schedules": result.schedules,
        "electricity_trade": {f"{i}-{j}": series for (i, j), series in result.electricity_trade.items()},
        "carbon_trade": {f"{i}-{j}": series for (i, j), series in result.carbon_trade.items()},
        "carbon_costs": result.carbon_costs,
        "nash": result.nash,
        "diagnostics": result.diagnostics,
    }


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

