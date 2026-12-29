## Reproducing the Experiments

### 1. Environment Setup

Clone the repository:

```bash
git clone https://github.com/Sarniiik/EV-7Job_Scheduler.git
cd 7Job-scheduler
```

Create and activate a virtual environment:

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Run the Experiments

The experiments compare three crossover operators:

- Order Crossover (OX)
- Partially Mapped Crossover (PMX)
- Cycle Crossover (CX)

With three mutation operators:

- Swap
- Inversion
- Scramble

Each configuration is evaluated using three random seeds:

```text
42, 100, 2026
```

Experimental parameters:

| Parameter | Value |
|---|---:|
| Population Size | 50 |
| Crossover Probability | 0.8 |
| Mutation Probability | 0.2 |
| Number of Generations | 100 |
| Number of Seeds | 3 |

**Run the experiment:**

```bash
python run_experiment.py
```

### 3. Run Tests

```bash
pytest
```

### 4. Experimental Outputs

The experiment generates:

- Individual run results for all 27 experiments.
- Summary table comparing all nine operator configurations.
- Fitness curves averaged over three random seeds.
- Best job sequence and its total weighted completion time for each run.

The results can be used to compare solution quality, convergence speed, and the reliability of different crossover and mutation combinations.