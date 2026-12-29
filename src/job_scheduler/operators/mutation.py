import random



def swap_mutation(schedule, rng=None, indices=None):
    """
    Perform Swap mutation on a 7-job permutation schedule by exchanging
    the jobs at two distinct positions.

    Args:
        schedule (list[int]): Input 7-job schedule permutation.
        rng (random.Random, optional): Seeded RNG for reproducibility.
        indices (tuple[int, int], optional): Explicit 0-based distinct
            positions (i, j) to swap. Sampled uniformly at random if None.

    Returns:
        list[int]: A new mutated schedule (original list is not modified).
    """
    if rng is None:
        rng = random.Random()

    n = len(schedule)
    if indices is None:
        i, j = rng.sample(range(n), 2)
    else:
        i, j = indices
        if i == j:
            raise ValueError("Swap mutation requires two distinct indices.")

    mutated = list(schedule)
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated





def inversion_mutation(schedule, rng=None, indices=None):
    """
    Perform Inversion mutation on a 7-job permutation schedule by reversing
    the jobs within a contiguous segment [start, end] (inclusive).

    Args:
        schedule (list[int]): Input 7-job schedule permutation.
        rng (random.Random, optional): Seeded RNG for reproducibility.
        indices (tuple[int, int], optional): Explicit 0-based inclusive
            cut indices (start, end) with 0 <= start < end < len(schedule).
            Sampled uniformly at random if None.

    Returns:
        list[int]: A new mutated schedule (original list is not modified).
    """
    if rng is None:
        rng = random.Random()

    n = len(schedule)
    if indices is None:
        start, end = sorted(rng.sample(range(n), 2))
    else:
        start, end = indices
        if not (0 <= start < end < n):
            raise ValueError(
                f"Inversion mutation requires 0 <= start < end < {n}, got ({start}, {end})."
            )

    mutated = list(schedule)
    mutated[start : end + 1] = reversed(mutated[start : end + 1])
    return mutated




def scramble_mutation(schedule, rng=None, cut_points=None):
    """
    Perform Scramble mutation on a 7-job permutation schedule by uniformly
    shuffling the jobs within a contiguous segment [start, end] (inclusive).

    Args:
        schedule (list[int]): Input 7-job schedule permutation.
        rng (random.Random, optional): Seeded RNG for reproducibility.
        cut_points (tuple[int, int], optional): Explicit 0-based inclusive
            indices (start, end) with start < end. Sampled at random if None.

    Returns:
        list[int]: A new mutated schedule (original list is not modified).
    """
    if rng is None:
        rng = random.Random()

    n = len(schedule)
    if cut_points is None:
        start, end = sorted(rng.sample(range(n), 2))
    else:
        start, end = cut_points
        if not (0 <= start < end < n):
            raise ValueError(
                "Scramble mutation requires 0 <= start < end < len(schedule)."
            )

    mutated = list(schedule)
    segment = mutated[start : end + 1]
    rng.shuffle(segment)
    mutated[start : end + 1] = segment
    return mutated