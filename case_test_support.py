from __future__ import annotations

import math

from config.case_studies import case_study_problems
from service.optimization_service import optimize


def solve_case(case_name: str, periods: int = 24):
    problem = case_study_problems(periods=periods)[case_name]
    result, settlement = optimize(problem)
    return problem, result, settlement


def assert_optimal_case(testcase, problem, result, settlement) -> None:
    testcase.assertEqual(result.status, "OPTIMAL")
    testcase.assertTrue(math.isfinite(result.objective))
    testcase.assertEqual(len(result.park_costs), len(problem.parks))
    testcase.assertEqual(len(settlement["final_costs"]), len(problem.parks))
    testcase.assertGreaterEqual(settlement["cooperation_savings"], 0.0)
