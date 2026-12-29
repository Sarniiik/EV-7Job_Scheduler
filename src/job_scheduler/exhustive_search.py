import itertools
from job_scheduler.evaluator import evaluate_schedule


def find_exact_optimum(jobs=(1, 2, 3, 4, 5, 6, 7)):
    """
    Enumerate all 7! = 5,040 job permutations to find the exact minimum cost T*.

    Returns:
        best_cost (int): Exact global optimum T*.
        optimal_schedules (list[list[int]]): All schedules achieving T*.
        total_checked (int): Number of permutations evaluated (5,040).
    """
    best_cost = float("inf")
    optimal_schedules = []
    total_checked = 0

    for perm in itertools.permutations(jobs):
        total_checked += 1
        _, total_cost, _ = evaluate_schedule(perm)

        if total_cost < best_cost:
            best_cost = total_cost
            optimal_schedules = [list(perm)]
        elif total_cost == best_cost:
            optimal_schedules.append(list(perm))

    return best_cost, optimal_schedules, total_checked




def compute_percentage_gap(t_best, t_star):
    """Compute Gap (%) = 100 * (T_best - T*) / T*."""
    return 100.0 * (t_best - t_star) / t_star


def is_success(t_best, t_star):
    """A run succeeds if its best cost equals T*, regardless of the sequence."""
    return t_best == t_star


def summarize_config_runs(run_best_costs, t_star):
    """
    Compute the Task 5 comparison table metrics for one operator configuration
    across its 3 random seeds.
    """
    gaps = [compute_percentage_gap(cost, t_star) for cost in run_best_costs]
    successes = sum(1 for cost in run_best_costs if is_success(cost, t_star))

    return {
        "lowest_cost": min(run_best_costs),
        "mean_cost": sum(run_best_costs) / len(run_best_costs),
        "mean_gap_pct": sum(gaps) / len(gaps),
        "successes": successes,
        "total_runs": len(run_best_costs),
    }