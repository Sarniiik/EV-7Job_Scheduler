# Dataset from the assignment brief (keyed by 1-based Job ID)
PROCESSING_TIME = {
    1: 12,
    2: 7,
    3: 15,
    4: 5,
    5: 9,
    6: 11,
    7: 8,
}

WEIGHT = {
    1: 4,
    2: 9,
    3: 3,
    4: 7,
    5: 5,
    6: 6,
    7: 8,
}


# Setup time matrix SETUP_TIME[from_job - 1][to_job - 1]
SETUP_TIME = [
    [0, 4, 6, 5, 7, 3, 4],  # From Job 1
    [4, 0, 5, 6, 4, 5, 6],  # From Job 2
    [6, 5, 0, 4, 5, 7, 6],  # From Job 3
    [5, 6, 4, 0, 3, 4, 5],  # From Job 4
    [7, 4, 5, 3, 0, 6, 4],  # From Job 5
    [3, 5, 7, 4, 6, 0, 5],  # From Job 6
    [4, 6, 6, 5, 4, 5, 0],  # From Job 7
]

