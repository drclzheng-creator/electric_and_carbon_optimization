from __future__ import annotations

import unittest

from case_test_support import assert_optimal_case, solve_case


class ElectricityCarbonP2PCaseTest(unittest.TestCase):
    def test_case_3_runs_full_optimization(self) -> None:
        problem, result, settlement = solve_case("case_3_electricity_carbon_p2p", periods=24)
        self.assertGreater(problem.market.p2p_e_capacity, 0.0)
        self.assertGreater(problem.market.p2p_c_capacity, 0.0)
        assert_optimal_case(self, problem, result, settlement)


if __name__ == "__main__":
    unittest.main()
