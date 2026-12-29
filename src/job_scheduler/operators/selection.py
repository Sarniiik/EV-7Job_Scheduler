import random


def tournament_select(population, fitnesses, rng , k=3):
    """
    Select one parent using tournament selection of size k.

    Args:
        population (list[list[int]]): Current population of 50 schedules.
        fitnesses (list[float]): Precomputed fitness (1 / T(X)) for each schedule.
        rng (random.Random): Seeded random number generator.
        k (int): Tournament size (default 3).

    Returns:
        list[int]: A copy of the winning schedule.
    """


    # 1. Sample k distinct indices uniformly without replacement
    candidate_indices = rng.sample(range(len(population)), k)

    # 2. Find the highest fitness among the k sampled candidates
    best_fitness = max(fitnesses[i] for i in candidate_indices)

    # 3. Collect all candidates tied for the highest fitness and break ties at random
    tied_winners = [i for i in candidate_indices if fitnesses[i] == best_fitness]
    winner_idx = rng.choice(tied_winners)

    # Return a shallow copy so crossover/mutation never mutates the current population
    return list(population[winner_idx])



def select_parent_pair(population, fitnesses, rng, k=3):
    """Run two independent tournaments to select Parent 1 and Parent 2."""
    parent1 = tournament_select(population, fitnesses, rng, k=k)
    parent2 = tournament_select(population, fitnesses, rng, k=k)
    return parent1, parent2


