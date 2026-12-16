"""Per-trial objective: simulate a staffing policy across posterior samples.

Each Optuna trial proposes one `StaffingPolicy`; `evaluate_policy` runs it
against every `theta` in a fixed batch of posterior service-time samples --
"the objective computed across posterior samples" the research plan calls
for -- so the chosen policy is robust to real uncertainty in service times,
not just optimized against one point estimate. `make_objective` combines
that mean wait time with the policy's staffing cost into the single scalar
Optuna minimizes; without a cost term, the optimizer would trivially always
pick the top of the search space; (more staff/bays monotonically reduces
wait time with no offsetting penalty).
"""

from collections.abc import Callable

import numpy as np
import optuna
import torch

from er_sim.config import AppConfig, OptimizeConfig
from er_sim.inference.simulator_adapter import theta_to_config
from er_sim.optimize.search_space import StaffingPolicy, policy_to_sim_config, suggest_policy
from er_sim.sim.runner import run_simulation


def staffing_cost(policy: StaffingPolicy, optimize_config: OptimizeConfig) -> float:
    """Linear cost proxy: a fixed charge per bay plus per on-duty staff-shift.

    In the same units (hours -- sim/'s own native unit) as mean wait time,
    via `cost_per_bay`/`cost_per_staff_shift`, so the two terms trade off
    directly in `make_objective`'s sum.
    """
    bay_cost = optimize_config.cost_per_bay * policy.num_bays
    staff_cost = optimize_config.cost_per_staff_shift * sum(policy.staff_by_shift.values())
    return bay_cost + staff_cost


def evaluate_policy(
    policy: StaffingPolicy,
    posterior_samples: torch.Tensor,
    config: AppConfig,
    rng: np.random.Generator,
) -> float:
    """Mean wait time for `policy`, averaged across every posterior sample's service-time draw.

    Reuses `inference.simulator_adapter.theta_to_config`'s week-long
    observation horizon (built for SBI's reliability needs) for the same
    reason: it gives each trial a far less noisy mean-wait signal than the
    configured default horizon would, at the cost of a longer simulation.
    """
    mean_waits = []
    for theta in posterior_samples:
        sim_config = theta_to_config(theta, config)
        updated_sim = policy_to_sim_config(policy, sim_config.sim)
        full_config = sim_config.model_copy(update={"sim": updated_sim})

        seed = int(rng.integers(0, 2**31 - 1))
        result = run_simulation(full_config, seed=seed)
        mean_waits.append(result.mean_wait_time())
    return float(np.mean(mean_waits))


def make_objective(
    posterior_samples: torch.Tensor,
    config: AppConfig,
    rng: np.random.Generator,
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective closure for one study against a fixed `posterior_samples` batch.

    `posterior_samples` is passed in (rather than drawn inside) so every
    trial in the study is scored against the exact same batch.
    """

    def objective(trial: optuna.Trial) -> float:
        policy = suggest_policy(
            trial,
            num_bays_range=config.optimize.num_bays_range,
            staff_per_shift_range=config.optimize.staff_per_shift_range,
        )
        mean_wait = evaluate_policy(policy, posterior_samples, config, rng)
        return mean_wait + staffing_cost(policy, config.optimize)

    return objective
