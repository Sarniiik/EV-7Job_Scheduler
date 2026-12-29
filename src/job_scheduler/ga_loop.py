from job_scheduler.operators.selection import select_parent_pair
from job_scheduler.utils import is_valid_schedule
import random
from job_scheduler.population import evaluate_population

# Selecting the Top 2 Elites
def select_elites(population, fitnesses, elite_count=2):
    """
    Return unchanged copies of the top `elite_count` schedules
    with the highest fitness (lowest T(X)).
    """
    # Pair each chromosome with its fitness and sort highest fitness first
    ranked = sorted(
        zip(population, fitnesses),
        key=lambda pair: pair[1],
        reverse=True,
    )

    # Copy each elite chromosome so later in-place mutations cannot alter it
    elites = [list(chrom) for chrom, _ in ranked[:elite_count]]
    return elites





def create_next_generation(
    population,
    fitnesses,
    crossover_fn,
    mutation_fn,
    p_c,
    p_m,
    rng,
    elite_count=2,
    tournament_k=3,
):
    """
    Build the next generation of 50 schedules:
      - Copy top 2 elites unchanged.
      - Fill the remaining 48 slots via tournament selection, crossover, and mutation.
    """
    pop_size = len(population)
    next_generation = select_elites(population, fitnesses, elite_count=elite_count)

    while len(next_generation) < pop_size:
        parent1, parent2 = select_parent_pair(
            population, fitnesses, rng, k=tournament_k
        )

        # Crossover with probability p_c; otherwise copy parents unchanged
        if rng.random() < p_c:
            child1, child2 = crossover_fn(parent1, parent2, rng)
        else:
            child1, child2 = list(parent1), list(parent2)

        # Mandatory validation after crossover
        assert is_valid_schedule(child1), f"Invalid child1 after crossover: {child1}"
        assert is_valid_schedule(child2), f"Invalid child2 after crossover: {child2}"

        # Independent mutation per child with probability p_m
        if rng.random() < p_m:
            child1 = mutation_fn(child1, rng)
        if rng.random() < p_m:
            child2 = mutation_fn(child2, rng)

        # Mandatory validation after mutation
        assert is_valid_schedule(child1), f"Invalid child1 after mutation: {child1}"
        assert is_valid_schedule(child2), f"Invalid child2 after mutation: {child2}"

        next_generation.append(child1)
        if len(next_generation) < pop_size:
            next_generation.append(child2)

    return next_generation



###  ---------------- --------------------- ------------------- -------------

 
def run_ga(
    initial_population,
    crossover_fn,
    mutation_fn,
    p_c=0.8,
    p_m=0.2,
    generations=100,
    elite_count=2,
    tournament_k=3,
    seed=42,
):
    """
    Run the 100-generation GA starting from an independent copy of `initial_population`.
    Logs max and mean fitness from Generation 0 through Generation 100 (101 entries).
    """
    rng = random.Random(seed)
    population = [list(chrom) for chrom in initial_population]

    max_fitness_history = []
    mean_fitness_history = []

    # Generation 0
    costs, fitnesses = evaluate_population(population)
    max_fitness_history.append(max(fitnesses))
    mean_fitness_history.append(sum(fitnesses) / len(fitnesses))

    # Generations 1..100
    for _ in range(generations):
        population = create_next_generation(
            population=population,
            fitnesses=fitnesses,
            crossover_fn=crossover_fn,
            mutation_fn=mutation_fn,
            p_c=p_c,
            p_m=p_m,
            rng=rng,
            elite_count=elite_count,
            tournament_k=tournament_k,
        )
        costs, fitnesses = evaluate_population(population)
        max_fitness_history.append(max(fitnesses))
        mean_fitness_history.append(sum(fitnesses) / len(fitnesses))

    best_idx = min(range(len(costs)), key=lambda i: costs[i])

    return {
        "best_schedule": list(population[best_idx]),
        "best_cost": costs[best_idx],
        "best_fitness": fitnesses[best_idx],
        "max_fitness_history": max_fitness_history,
        "mean_fitness_history": mean_fitness_history,
    }

