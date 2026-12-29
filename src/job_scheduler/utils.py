VALID_JOBS = {1, 2, 3, 4, 5, 6, 7}


def is_valid_schedule(schedule):
    """Check that schedule is a valid permutation of job IDs 1 through 7."""
    return len(schedule) == 7 and set(schedule) == VALID_JOBS