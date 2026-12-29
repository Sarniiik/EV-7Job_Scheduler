import random
from job_scheduler.evaluator import evaluate_schedule


def create_initial_population(pop_size=50, jobs=None, seed=42):
    if jobs is None:
        jobs = list(range(1, 8))

    rng = random.Random(seed)
    population = []

    for _ in range(pop_size):
        schedule = list(jobs)
        rng.shuffle(schedule)
        population.append(schedule)

    return population



def evaluate_population(population):
    """Compute costs T(X) and fitnesses 1/T(X) for every schedule in the population."""
    costs = []
    fitnesses = []
    for schedule in population:
        _, total_cost, fitness = evaluate_schedule(schedule)
        costs.append(total_cost)
        fitnesses.append(fitness)
    return costs, fitnesses