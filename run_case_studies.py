from __future__ import annotations

import argparse
import json
from pathlib import Path

from config.case_studies import case_study_problems
from service.optimization_service import optimize
from utils.io import result_to_dict, write_json
from utils.plot_charts import bar_chart, line_chart
from utils.paper_charts import paper_carbon_trading, paper_electricity_trading, paper_load_profiles


def _case_label(name: str) -> str:
    return {
        "case_1_electricity_p2p": "Case 1 Electricity P2P",
        "case_2_carbon_p2p": "Case 2 Carbon P2P",
        "case_3_electricity_carbon_p2p": "Case 3 Electricity-Carbon P2P",
    }.get(name, name)


def _trade_series(result_dict: dict, key: str) -> dict[str, list[float]]:
    return {pair: [float(v) for v in values] for pair, values in result_dict[key].items()}


def _plot_case(case_dir: Path, case_name: str, result_dict: dict) -> None:
    schedules = result_dict["schedules"]
    periods = len(next(iter(schedules.values()))["buy"])
    labels = [str(i) for i in range(periods)]

    line_chart(
        case_dir / "grid_power.png",
        f"{_case_label(case_name)} - Grid Buy Power",
        labels,
        {name: values["buy"] for name, values in schedules.items()},
    )
    line_chart(
        case_dir / "storage_soc.png",
        f"{_case_label(case_name)} - Storage SOC",
        [str(i) for i in range(periods + 1)],
        {name: values["soc"] for name, values in schedules.items()},
    )
    line_chart(
        case_dir / "electricity_trade.png",
        f"{_case_label(case_name)} - Electricity P2P Trade",
        labels,
        _trade_series(result_dict, "electricity_trade") or {"no_trade": [0.0] * periods},
    )
    line_chart(
        case_dir / "carbon_trade.png",
        f"{_case_label(case_name)} - Carbon P2P Trade",
        labels,
        _trade_series(result_dict, "carbon_trade") or {"no_trade": [0.0] * periods},
    )
    bar_chart(
        case_dir / "park_costs.png",
        f"{_case_label(case_name)} - Park Costs",
        list(result_dict["park_costs"].keys()),
        {
            "operation_cost": list(result_dict["park_costs"].values()),
            "final_nash_cost": [result_dict["nash"]["final_costs"][name] for name in result_dict["park_costs"]],
        },
    )
    bar_chart(
        case_dir / "nash_savings.png",
        f"{_case_label(case_name)} - Nash Savings Allocation",
        list(result_dict["nash"]["allocated_savings"].keys()),
        {"allocated_savings": list(result_dict["nash"]["allocated_savings"].values())},
    )
    for key, title, filename in (
        ("quantity_admm_history", "Quantity ADMM Convergence", "quantity_admm_convergence.png"),
        ("price_admm_history", "Price ADMM Convergence", "price_admm_convergence.png"),
    ):
        history = result_dict["nash"].get(key, [])
        if history:
            line_chart(
                case_dir / filename,
                f"{_case_label(case_name)} - {title}",
                [str(item["iteration"]) for item in history],
                {
                    "primal_e": [item["primal_e"] for item in history],
                    "primal_c": [item["primal_c"] for item in history],
                    "dual_e": [item["dual_e"] for item in history],
                    "dual_c": [item["dual_c"] for item in history],
                },
            )
            line_chart(
                case_dir / filename.replace("convergence", "rho"),
                f"{_case_label(case_name)} - {title.replace('Convergence', 'Penalty')}",
                [str(item["iteration"]) for item in history],
                {
                    "rho_e": [item["rho_e"] for item in history],
                    "rho_c": [item["rho_c"] for item in history],
                },
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run three zero-carbon park case studies")
    parser.add_argument("--periods", type=int, default=24)
    parser.add_argument("--output-dir", type=str, default="outputs/case_studies")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = case_study_problems(periods=args.periods)

    summary: list[dict] = []
    result_payloads: dict[str, dict] = {}
    for case_name, problem in cases.items():
        result, settlement = optimize(problem)
        payload = result_to_dict(result)
        payload["nash"] = settlement
        result_payloads[case_name] = payload
        case_dir = output_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        write_json(case_dir / "result.json", payload)
        _plot_case(case_dir, case_name, payload)
        summary.append({
            "case": case_name,
            "status": payload["status"],
            "objective": payload["objective"],
            "cooperation_savings": payload["nash"]["cooperation_savings"],
            "total_final_cost": sum(payload["nash"]["final_costs"].values()),
            "electricity_trade_abs": sum(abs(v) for values in payload["electricity_trade"].values() for v in values),
            "carbon_trade_abs": sum(abs(v) for values in payload["carbon_trade"].values() for v in values),
        })

    write_json(output_dir / "summary.json", {"cases": summary})
    bar_chart(
        output_dir / "case_total_cost_comparison.png",
        "Case Study - Total Cost Comparison",
        [_case_label(item["case"]) for item in summary],
        {
            "coalition_objective": [item["objective"] for item in summary],
            "nash_final_total": [item["total_final_cost"] for item in summary],
        },
    )
    bar_chart(
        output_dir / "case_trade_volume_comparison.png",
        "Case Study - P2P Trade Volume",
        [_case_label(item["case"]) for item in summary],
        {
            "electricity_trade_abs": [item["electricity_trade_abs"] for item in summary],
            "carbon_trade_abs": [item["carbon_trade_abs"] for item in summary],
        },
    )
    paper_load_profiles(
        output_dir / "paper_figure_2_load_profiles.png",
        cases["case_3_electricity_carbon_p2p"],
        result_payloads["case_3_electricity_carbon_p2p"],
    )
    paper_electricity_trading(
        output_dir / "paper_figure_3_electricity_trading.png",
        cases["case_1_electricity_p2p"],
        result_payloads["case_1_electricity_p2p"],
        cases["case_3_electricity_carbon_p2p"],
        result_payloads["case_3_electricity_carbon_p2p"],
    )
    paper_carbon_trading(
        output_dir / "paper_figure_4_carbon_trading.png",
        cases["case_3_electricity_carbon_p2p"],
        result_payloads["case_3_electricity_carbon_p2p"],
    )
    print(json.dumps({"output_dir": str(output_dir), "cases": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
