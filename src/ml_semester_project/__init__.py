from pathlib import Path
import time

import pandas as pd

from .experiment_runner import (
    EXPERIMENT_PLAN,
    run_final_test_evaluations,
    run_validation_experiments,
)
from .models.logistic_regression import SELECTED_PARAMS as LR_SELECTED_PARAMS
from .models.logistic_regression import TRAINING_SETTINGS as LR_TRAINING_SETTINGS
from .models.mlp import SELECTED_PARAMS as MLP_SELECTED_PARAMS
from .models.mlp import TRAINING_SETTINGS as MLP_TRAINING_SETTINGS
from .models.naive_bayes import SELECTED_PARAMS as NB_SELECTED_PARAMS
from .models.naive_bayes import TRAINING_SETTINGS as NB_TRAINING_SETTINGS
from .run_manifest import build_manifest, check_datasets, write_manifest
from .visualize_results import save_result_charts


def main() -> None:
    started = time.perf_counter()
    data_dir = Path(__file__).parent / "data"
    training_file = data_dir / "train-00000-of-00001.parquet"
    test_file = data_dir / "test-00000-of-00001.parquet"
    training_data = pd.read_parquet(
        training_file
    ).reset_index().rename(columns={"index": "review_id"})
    test_data = pd.read_parquet(
        test_file
    ).reset_index().rename(columns={"index": "review_id"})
    # Stop before the long run if a table is broken (missing text, odd labels).
    data_summary = check_datasets(training_data, test_data)

    validation_results, validation_predictions = run_validation_experiments(
        training_data,
        EXPERIMENT_PLAN,
    )

    results_dir = Path(__file__).parent / "output"
    results_dir.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(results_dir / "validation-results.csv", index=False)
    validation_predictions.to_parquet(
        results_dir / "validation-predictions.parquet",
        index=False,
    )

    test_results, test_predictions = run_final_test_evaluations(
        training_data,
        test_data,
        EXPERIMENT_PLAN,
    )
    test_results.to_csv(results_dir / "test-results.csv", index=False)
    test_predictions.to_parquet(
        results_dir / "test-predictions.parquet",
        index=False,
    )

    chart_paths = save_result_charts(
        validation_results,
        test_results,
        results_dir,
    )

    manifest_path = write_manifest(
        build_manifest(
            EXPERIMENT_PLAN,
            training_data,
            {"train": training_file, "test": test_file},
            data_summary,
            runtime_seconds=time.perf_counter() - started,
            model_settings={
                "logistic_regression": {**LR_TRAINING_SETTINGS, **LR_SELECTED_PARAMS},
                "mlp": {**MLP_TRAINING_SETTINGS, **MLP_SELECTED_PARAMS},
                "naive_bayes": {**NB_TRAINING_SETTINGS, **NB_SELECTED_PARAMS},
            },
        ),
        results_dir / "run-manifest.json",
    )

    skipped_runs = (test_results["status"] == "not_implemented").sum()
    completed_runs = len(test_results) - skipped_runs
    print(
        f"Test evaluation finished for {completed_runs} model runs; "
        f"skipped {skipped_runs} unimplemented models."
    )
    print(f"Saved validation results to {results_dir / 'validation-results.csv'}")
    print(f"Saved test results to {results_dir / 'test-results.csv'}")
    print(f"Saved run manifest to {manifest_path}")
    for chart_path in chart_paths:
        print(f"Saved chart to {chart_path}")
