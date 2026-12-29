from job_scheduler import utils
from job_scheduler.data import PROCESSING_TIME, WEIGHT, SETUP_TIME

'''
    Completion time C_k for job k is defined as the time at which job k finishes processing.
    C1 = Px1

    Ck = Ck-1 + Sx(k-1)xk + Pxk for k = 2, ..., 7

    Total weighted completion time T(X) is defined as the sum of the weighted completion times for all jobs in the schedule:
    T(X) = sum(Wxk * Ck for k = 1, ..., 7)

    Fitness is defined as the reciprocal of the total weighted completion time:
    Fitness = 1 / T(X)  



'''

def evaluate_schedule(schedule):
    """
    Evaluate a 7-job schedule permutation.

    Returns:
        completion_times (list[int]): Completion times [C_1, ..., C_7]
        total_cost (int): Total weighted completion time T(X)
        fitness (float): Reciprocal fitness 1 / T(X)
    """
    if not utils.is_valid_schedule(schedule):
        raise ValueError(f"Invalid schedule permutation: {schedule}")

    completion_times = []
    total_cost = 0

    for k, job in enumerate(schedule):
        if k == 0:
            # First job starts at time 0 with no setup time
            c_k = PROCESSING_TIME[job]
        else:
            prev_job = schedule[k - 1]
            setup = SETUP_TIME[prev_job - 1][job - 1]
            c_k = completion_times[-1] + setup + PROCESSING_TIME[job]

        completion_times.append(c_k)
        total_cost += WEIGHT[job] * c_k

    fitness = 1.0 / total_cost
    
    return completion_times, total_cost, fitness