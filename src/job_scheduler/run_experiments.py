import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt

from job_scheduler.operators.crossover import cycle_crossover, order_crossover, pmx_crossover
from job_scheduler.exhustive_search import (
    compute_percentage_gap,
    find_exact_optimum,
    is_success,
    summarize_config_runs,
)
from job_scheduler.population import create_initial_population
from job_scheduler.ga_loop import  run_ga
from job_scheduler.operators.mutation import inversion_mutation, scramble_mutation, swap_mutation


# --- Experiment Configuration ---

CROSSOVERS = {
    "OX": order_crossover,
    "PMX": pmx_crossover,
    "CX": cycle_crossover,
}

MUTATIONS = {
    "Swap": swap_mutation,
    "Inversion": inversion_mutation,
    "Scramble": scramble_mutation,
}

SEEDS = (42, 100, 2026)
POP_SIZE = 50
GENERATIONS = 100
ELITE_COUNT = 2
TOURNAMENT_K = 3
P_C = 0.8
P_M = 0.2

OUTPUT_DIR = Path("outputs")


def run_all_experiments():
    """
    Execute all 9 crossover-mutation pairs across 3 distinct seeds (27 runs).
    Each seed uses one shared Generation 0 population; run_ga deep-copies it
    internally so every configuration starts on an identical footing.
    """
    # 1. Exact optimum T* (strictly separate from the GA; post-hoc evaluation only)
    t_star, optimal_schedules, total_checked = find_exact_optimum()
    print(f"Exhaustive Search: checked {total_checked} schedules")
    print(f"Exact Optimum T*:  {t_star}")
    print(f"Optimal Sequence(s): {optimal_schedules}\n")

    # 2. Generate one shared Generation 0 population per seed
    base_populations = {
        seed: create_initial_population(pop_size=POP_SIZE, seed=seed)
        for seed in SEEDS
    }

    run_logs = []
    comparison_rows = []
    histories_by_config = {}

    header = (
        f"{'Crossover':<10} {'Mutation':<10} "
        f"{'Lowest Cost':>12} {'Mean Cost':>11} "
        f"{'Mean Gap (%)':>13} {'Successes / 3':>14}"
    )
    print(header)
    print("-" * len(header))

    # 3. Run all 9 configurations x 3 seeds = 27 runs
    for cx_name, cx_fn in CROSSOVERS.items():
        for mut_name, mut_fn in MUTATIONS.items():
            seed_best_costs = []
            max_histories = []
            mean_histories = []

            for seed in SEEDS:
                result = run_ga(
                    initial_population=base_populations[seed],
                    crossover_fn=cx_fn,
                    mutation_fn=mut_fn,
                    p_c=P_C,
                    p_m=P_M,
                    generations=GENERATIONS,
                    elite_count=ELITE_COUNT,
                    tournament_k=TOURNAMENT_K,
                    seed=seed,
                )

                best_cost = result["best_cost"]
                gap_pct = compute_percentage_gap(best_cost, t_star)
                success = is_success(best_cost, t_star)

                seed_best_costs.append(best_cost)
                max_histories.append(result["max_fitness_history"])
                mean_histories.append(result["mean_fitness_history"])

                run_logs.append(
                    {
                        "crossover": cx_name,
                        "mutation": mut_name,
                        "seed": seed,
                        "best_sequence": result["best_schedule"],
                        "total_weighted_completion_time": best_cost,
                        "exact_optimum_t_star": t_star,
                        "gap_pct": round(gap_pct, 4),
                        "success": success,
                        "generations_completed": GENERATIONS,
                    }
                )

            # Aggregate 3-seed metrics for the comparison table
            summary = summarize_config_runs(seed_best_costs, t_star)
            comparison_rows.append(
                {
                    "crossover": cx_name,
                    "mutation": mut_name,
                    "lowest_cost": summary["lowest_cost"],
                    "mean_cost": round(summary["mean_cost"], 2),
                    "mean_gap_pct": round(summary["mean_gap_pct"], 2),
                    "successes": f"{summary['successes']} / {summary['total_runs']}",
                }
            )

            # Average fitness curves across the 3 seeds (101 points: Gen 0..100)
            avg_max_fitness = [
                sum(vals) / len(vals) for vals in zip(*max_histories)
            ]
            avg_mean_fitness = [
                sum(vals) / len(vals) for vals in zip(*mean_histories)
            ]
            histories_by_config[(cx_name, mut_name)] = {
                "avg_max_fitness": avg_max_fitness,
                "avg_mean_fitness": avg_mean_fitness,
            }

            print(
                f"{cx_name:<10} {mut_name:<10} "
                f"{summary['lowest_cost']:>12} "
                f"{summary['mean_cost']:>11.2f} "
                f"{summary['mean_gap_pct']:>12.2f}% "
                f"{summary['successes']:>10} / {summary['total_runs']}"
            )

    return t_star, optimal_schedules, run_logs, comparison_rows, histories_by_config


def save_run_logs(t_star, optimal_schedules, run_logs, comparison_rows):
    """Save the 27-run log to CSV and JSON, plus the comparison table to CSV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Run log CSV
    csv_path = OUTPUT_DIR / "run_log.csv"
    fieldnames = [
        "crossover",
        "mutation",
        "seed",
        "best_sequence",
        "total_weighted_completion_time",
        "exact_optimum_t_star",
        "gap_pct",
        "success",
        "generations_completed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in run_logs:
            csv_row = dict(row)
            csv_row["best_sequence"] = " ".join(map(str, row["best_sequence"]))
            writer.writerow(csv_row)

    # 2. Run log JSON (includes experiment metadata + exact optimum)
    json_path = OUTPUT_DIR / "run_log.json"
    payload = {
        "config": {
            "seeds": list(SEEDS),
            "pop_size": POP_SIZE,
            "generations": GENERATIONS,
            "elite_count": ELITE_COUNT,
            "tournament_k": TOURNAMENT_K,
            "p_c": P_C,
            "p_m": P_M,
        },
        "exact_result": {
            "t_star": t_star,
            "optimal_schedules": optimal_schedules,
        },
        "comparison_table": comparison_rows,
        "runs": run_logs,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 3. Comparison table CSV
    table_csv_path = OUTPUT_DIR / "comparison_table.csv"
    with table_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "crossover",
                "mutation",
                "lowest_cost",
                "mean_cost",
                "mean_gap_pct",
                "successes",
            ],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print(f"\nSaved run logs to:\n  - {csv_path}\n  - {json_path}\n  - {table_csv_path}")


def plot_fitness_curves(histories_by_config, t_star):
    """
    Plot a 3x3 grid of averaged maximum and mean population fitness curves
    across generations 0..100 with shared x and y axes.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generations = list(range(GENERATIONS + 1))
    optimal_fitness = 1.0 / t_star

    cx_names = list(CROSSOVERS.keys())
    mut_names = list(MUTATIONS.keys())

    fig, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(14, 10),
        sharex=True,
        sharey=True,
    )

    for row_idx, cx_name in enumerate(cx_names):
        for col_idx, mut_name in enumerate(mut_names):
            ax = axes[row_idx, col_idx]
            data = histories_by_config[(cx_name, mut_name)]

            ax.plot(
                generations,
                data["avg_max_fitness"],
                label="Max Fitness (3-seed avg)",
                linewidth=1.8,
            )
            ax.plot(
                generations,
                data["avg_mean_fitness"],
                label="Mean Fitness (3-seed avg)",
                linewidth=1.5,
                linestyle="--",
            )
            ax.axhline(
                optimal_fitness,
                color="gray",
                linestyle=":",
                linewidth=1.2,
                label=f"Exact Optimum (1/T* = {optimal_fitness:.6f})",
            )

            ax.set_title(f"{cx_name} + {mut_name}", fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.3)

            if row_idx == 2:
                ax.set_xlabel("Generation")
            if col_idx == 0:
                ax.set_ylabel("Fitness (1 / T)")

    # Single shared legend at the top of the figure
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(
        f"GA Fitness Curves Averaged Over 3 Seeds (p_c={P_C}, p_m={P_M}, pop={POP_SIZE})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))

    plot_path = OUTPUT_DIR / "fitness_curves_3x3.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fitness plot to:\n  - {plot_path}")


if __name__ == "__main__":
    t_star, optimal_schedules, run_logs, comparison_rows, histories_by_config = (
        run_all_experiments()
    )
    save_run_logs(t_star, optimal_schedules, run_logs, comparison_rows)
    plot_fitness_curves(histories_by_config, t_star)