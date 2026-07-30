from __future__ import annotations

import argparse
from pathlib import Path

from config.defaults import default_problem
from service.optimization_service import optimize
from utils.io import problem_from_json, result_to_dict, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-carbon park optimization")
    parser.add_argument("--input", type=str, default="", help="Optional problem JSON path")
    parser.add_argument("--output", type=str, default="", help="Optional output JSON path")
    parser.add_argument("--parks", type=int, default=3)
    parser.add_argument("--periods", type=int, default=24)
    args = parser.parse_args()

    problem = problem_from_json(args.input) if args.input else default_problem(args.parks, args.periods)
    result, settlement = optimize(problem)
    payload = result_to_dict(result)
    payload["nash"] = settlement

    if args.output:
        write_json(Path(args.output), payload)
    else:
        print(result.status)
        print(payload["objective"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

