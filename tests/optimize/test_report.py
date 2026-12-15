"""Tests for er_sim.optimize.report: Optuna study -> plain results table."""

import optuna

from er_sim.optimize.report import best_policy_summary, study_to_dataframe


def _toy_study() -> optuna.Study:
    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_int("x", 0, 10)
        return float((x - 3) ** 2)

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=5)
    return study


def test_study_to_dataframe_has_one_row_per_trial_sorted_by_objective() -> None:
    df = study_to_dataframe(_toy_study())

    assert len(df) == 5
    assert list(df.columns) == ["trial_number", "objective_value", "x"]
    assert df["objective_value"].is_monotonic_increasing


def test_best_policy_summary_matches_studys_best_trial() -> None:
    study = _toy_study()
    summary = best_policy_summary(study)

    assert summary["objective_value"] == study.best_trial.value
    assert summary["x"] == study.best_trial.params["x"]
