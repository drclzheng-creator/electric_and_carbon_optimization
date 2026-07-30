from __future__ import annotations
import math
from data_objects.models import MarketConfig, ParkConfig, ZeroCarbonProblem

def default_problem(parks: int = 3, periods: int = 24) -> ZeroCarbonProblem:
    buy = [0.38 if 7 <= t < 11 else 0.95 if 17 <= t < 22 else 0.58 for t in range(periods)]
    sell = [p * 0.65 for p in buy]
    market = MarketConfig(buy_price=buy, sell_price=sell)
    values = []
    for i in range(parks):
        load = [450 + 80 * math.sin((t - 6) * math.pi / 12) + 35 * i for t in range(periods)]
        pv = [max(0.0, (220 + 25 * i) * math.sin((t - 6) * math.pi / 12)) for t in range(periods)]
        values.append(ParkConfig(name=f"park_{i+1}", base_load_kw=load, renewable_kw=pv,
                                 important_load_kw=[x * .55 for x in load], carbon_allowance=sum(load) * .55 * .9,
                                 bargaining_power=1 + i))
    return ZeroCarbonProblem(values, market, periods)
