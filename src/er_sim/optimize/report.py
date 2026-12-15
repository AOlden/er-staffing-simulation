"""Turn an Optuna study into plain results notebooks/the dashboard can use.

Keeps Optuna's `Study`/`FrozenTrial` types out of `dashboard/` and
notebooks -- callers just get a `pandas.DataFrame` and plain dicts.
"""

import optuna
import pandas as pd


def study_to_dataframe(study: optuna.Study) -> pd.DataFrame:
    """One row per completed trial: its staffing-policy params and objective value."""
    records = [
        {"trial_number": trial.number, "objective_value": trial.value, **trial.params}
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df
    return df.sort_values("objective_value").reset_index(drop=True)


def best_policy_summary(study: optuna.Study) -> dict[str, float]:
    """The best trial's staffing-policy params plus its objective value."""
    best = study.best_trial
    return {"objective_value": best.value, **best.params}
