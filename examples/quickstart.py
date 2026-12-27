"""Quickstart: evaluate two synthetic equity curves and cost sensitivity."""
from aqbt_eval import (
    breakeven_cost,
    cost_sensitivity,
    paired_daily_test,
    performance_metrics,
    resolution_report,
)
from aqbt_eval.demo import generate_demo_equities


def main() -> None:
    base, candidate = generate_demo_equities()
    print("candidate vs base metrics:")
    print(performance_metrics(candidate, benchmark=base))

    paired = paired_daily_test(base, candidate, lag=5)
    print("\npaired daily test:")
    print(paired)

    resolution = resolution_report(base, candidate, lag=5)
    print("\nresolution summary:")
    print(resolution["summary"])

    # Minimal synthetic cost example:
    # strategy monthly return 1.2%, benchmark 0.8%, turnover 1.5.
    strat = [0.012] * 24
    bm = [0.008] * 24
    turn = [1.5] * 24
    print("\ncost sensitivity:")
    for row in cost_sensitivity(strat, bm, turn, [0.0005, 0.001, 0.0015]):
        print(row)
    print("breakeven round-trip cost:", breakeven_cost(strat, bm, turn))


if __name__ == "__main__":
    main()
