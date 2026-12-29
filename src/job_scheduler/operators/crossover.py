import random

# We must implement 3 permutation crossover operators
# and pair each with 3 mutation operators
# Crossover ops
# 1.OX ( Order Crossover )
# 2. PMX ( Partially Mapped Crossover )

def _ox_single_child(segment_parent, order_parent, start, end):
    """
    Build one OX child by copying segment_parent[start:end+1] verbatim
    and filling remaining slots in the cyclic order of order_parent.
    """
    n = len(segment_parent) 
    child = [None] * n

    # 1. Copy the contiguous segment from segment_parent
    child[start : end + 1] = segment_parent[start : end + 1]
    copied_jobs = set(child[start : end + 1])

    # 2. Scan order_parent cyclically starting immediately after `end`
    cyclic_order = order_parent[end + 1 :] + order_parent[: end + 1]
    remaining_jobs = [job for job in cyclic_order if job not in copied_jobs]

    # 3. Fill empty positions cyclically starting immediately after `end`
    fill_positions = list(range(end + 1, n)) + list(range(0, start))
    for pos, job in zip(fill_positions, remaining_jobs):
        child[pos] = job

    return child


def order_crossover(parent1, parent2, rng=None, cut_points=None):
    """
    Perform Order crossover (OX) on two 7-job permutation parents.

    Args:
        parent1 (list[int]): First parent schedule.
        parent2 (list[int]): Second parent schedule.
        rng (random.Random, optional): Seeded RNG for reproducibility.
        cut_points (tuple[int, int], optional): Inclusive 0-based (start, end)
            indices. Sampled uniformly at random if None.

    Returns:
        tuple[list[int], list[int]]: Two valid child schedules (child1, child2).
    """
    if rng is None:
        rng = random.Random()

    n = len(parent1)
    if cut_points is None:
        start, end = sorted(rng.sample(range(n), 2))
    else:
        start, end = cut_points

    child1 = _ox_single_child(parent1, parent2, start, end)
    child2 = _ox_single_child(parent2, parent1, start, end)
    return child1, child2



# ----------------------------------------------------------------------------------------------------

## PMX

def _pmx_single_child(segment_parent, fill_parent, start, end):
    """
    Build one PMX child by copying segment_parent[start:end+1] verbatim
    and filling outside positions from fill_parent using segment mapping chains.
    """
    n = len(segment_parent)
    child = [None] * n

    # 1. Copy the contiguous segment from segment_parent
    child[start : end + 1] = segment_parent[start : end + 1]
    copied_jobs = set(child[start : end + 1])

    # 2. Build mapping: job in segment_parent -> job at same index in fill_parent
    mapping = {
        segment_parent[i]: fill_parent[i]
        for i in range(start, end + 1)
    }

    # 3. Fill outside positions from fill_parent, following mapping chains on conflict
    for i in range(n):
        if start <= i <= end:
            continue
        candidate = fill_parent[i]
        while candidate in copied_jobs:
            candidate = mapping[candidate]
        child[i] = candidate

    return child


def pmx_crossover(parent1, parent2, rng=None, cut_points=None):
    """
    Perform Partially mapped crossover (PMX) on two 7-job permutation parents.

    Args:
        parent1 (list[int]): First parent schedule.
        parent2 (list[int]): Second parent schedule.
        rng (random.Random, optional): Seeded RNG for reproducibility.
        cut_points (tuple[int, int], optional): Inclusive 0-based (start, end)
            indices. Sampled uniformly at random if None.

    Returns:
        tuple[list[int], list[int]]: Two valid child schedules (child1, child2).
    """
    if rng is None:
        rng = random.Random()

    n = len(parent1)
    if cut_points is None:
        start, end = sorted(rng.sample(range(n), 2))
    else:
        start, end = cut_points

    child1 = _pmx_single_child(parent1, parent2, start, end)
    child2 = _pmx_single_child(parent2, parent1, start, end)
    return child1, child2





#------------------------------------------------------------------------------------
##CX
def cycle_crossover(parent1, parent2, rng=None):
    """
    Perform Cycle crossover (CX) on two 7-job permutation parents.

    Args:
        parent1 (list[int]): First parent schedule.
        parent2 (list[int]): Second parent schedule.
        rng (random.Random, optional): Unused (CX is deterministic); kept for
            interface compatibility with `crossover_fn(parent1, parent2, rng)`.

    Returns:
        tuple[list[int], list[int]]: Two valid child schedules (child1, child2).
    """
    n = len(parent1)
    child1 = [None] * n
    child2 = [None] * n

    # Map each job ID to its 0-based index in parent1 for O(1) lookups
    p1_index = {job: idx for idx, job in enumerate(parent1)}
    visited = [False] * n
    cycle_num = 0

    for start_idx in range(n):
        if visited[start_idx]:
            continue

        # Trace the closed cycle starting from start_idx
        cycle_indices = []
        idx = start_idx
        while not visited[idx]:
            visited[idx] = True
            cycle_indices.append(idx)
            idx = p1_index[parent2[idx]]

        # Alternate parents by cycle (0, 2, ... -> P1/P2; 1, 3, ... -> P2/P1)
        if cycle_num % 2 == 0:
            for i in cycle_indices:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
        else:
            for i in cycle_indices:
                child1[i] = parent2[i]
                child2[i] = parent1[i]

        cycle_num += 1

    return child1, child2