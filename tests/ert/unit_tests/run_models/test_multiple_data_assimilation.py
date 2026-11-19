import io
import math
from argparse import Namespace
from queue import SimpleQueue
from unittest.mock import MagicMock, Mock

import numpy as np
import polars as pl
import pytest

from ert.config import CircleShapeConfig, ErtConfig, GenKwConfig, ShapeRegistry
from ert.config._observations import GeneralObservation
from ert.ensemble_evaluator import EndEvent, EvaluatorServerConfig
from ert.mode_definitions import ES_MDA_MODE
from ert.run_models import MultipleDataAssimilation as mda
from ert.run_models import create_model
from ert.run_models.multiple_data_assimilation import MultipleDataAssimilation
from ert.run_models.run_model import ErtRunError
from ert.run_models.update_run_model import UpdateRunModel
from ert.storage import Ensemble, Storage, open_storage
from ert.storage.blob_data import BlobType
from ert.storage.local_experiment import ExperimentConfig


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ("2, 2, 2, 2", [4] * 4),
        ("1, 2, 4, ", [1.75, 3.5, 7.0]),
        ("1.414213562373095, 1.414213562373095", [2, 2]),
    ],
)
def test_that_parse_weights_returns_expected_values(weights, expected):
    weights = mda.parse_weights(weights)
    assert weights == expected
    assert math.isclose(np.reciprocal(weights).sum(), 1.0)


def test_that_non_numeric_weight_raises_value_error():
    with pytest.raises(ValueError, match="could not convert string to float: 'error'"):
        mda.parse_weights("2, error, 2, 2")


@pytest.mark.parametrize(
    "weights",
    [
        "2, -1, 2, 2",
        "2.0, 0.0, 2, 2",
        "-1, -1, -1, 0",
        "0, 0, 0, 0",
        "0.0,1.0, 2.0, 3.0",
    ],
)
def test_that_zero_or_negative_weights_raise_value_error(weights):
    with pytest.raises(
        ValueError,
        match=f"Invalid weights: {weights}. Weights must be positive non zero numbers.",
    ):
        mda.parse_weights(weights)


def test_that_mda_rejects_non_updatable_prior_before_creating_experiment(
    storage: Storage,
):
    parameter = GenKwConfig(
        name="PARAMETER",
        distribution={"name": "uniform", "min": 0.8, "max": 1.2},
        update_strategy=None,
    )
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [parameter.model_dump(mode="json")]
        }
    )
    prior = storage.create_ensemble(experiment, name="prior", ensemble_size=1)

    model = MagicMock(spec=MultipleDataAssimilation)
    model.prior_ensemble_id = str(prior.id)
    model._start_iteration = prior.iteration + 1
    model.analysis_settings = MagicMock()
    model.analysis_settings.weights = "1"
    model._storage = MagicMock()
    model._storage.get_ensemble.return_value = prior
    model._validate_has_updatable_parameter = (
        UpdateRunModel._validate_has_updatable_parameter
    )

    with pytest.raises(ErtRunError, match="No parameters to update"):
        MultipleDataAssimilation.run_experiment(
            model, MagicMock(spec=EvaluatorServerConfig)
        )

    model._storage.create_experiment.assert_not_called()
    model.update.assert_not_called()


def test_that_creating_experiment_from_prior_preserves_shape_registry():
    shape_registry = ShapeRegistry()
    shape_registry.register(CircleShapeConfig(east=1, north=2, radius=3))
    original_experiment: ExperimentConfig = {
        "observations": [],
        "shape_registry": shape_registry.model_dump(mode="json"),
    }
    run_model = Mock()
    run_model.to_experiment_config.return_value = {}

    new_experiment = mda._create_experiment_from_prior(run_model, original_experiment)

    assert new_experiment["shape_registry"] == original_experiment["shape_registry"]


@pytest.mark.parametrize("reuse_prior", [False, True], ids=["fresh", "stored-prior"])
def test_drogon_cap_is_applied_in_every_update(tmp_path, monkeypatch, reuse_prior):
    ensemble_size = 8
    amplitudes_per_horizon = 16
    horizons = ("AMP_2020_2018_BASE", "AMP_2020_2018_TOP")
    observations = [
        GeneralObservation(
            name=key, data="AMPLITUDE", restart=0, index=index, value=0.25, error=0.5
        )
        for key in horizons
        for index in range(amplitudes_per_horizon)
    ]
    observations.append(
        GeneralObservation(
            name="PRESSURE", data="AMPLITUDE", restart=0, index=0, value=0.25, error=0.5
        )
    )
    parameter = GenKwConfig(
        name="PARAMETER", distribution={"name": "normal", "mean": 0, "std": 1}
    )
    config = ErtConfig.from_file_contents(
        f"""\
        NUM_REALIZATIONS {ensemble_size}
        RANDOM_SEED 123456
        ENSPATH {tmp_path / "storage"}
        GEN_DATA AMPLITUDE RESULT_FILE:simulated.txt
        ANALYSIS_SET_VAR STD_ENKF WEIGHTS 4, 2, 1
        ANALYSIS_SET_VAR OBSERVATIONS AUTO_SCALE AMP*
        """,
        config_file_name=str(tmp_path / "drogon.ert"),
    )

    def save_responses(ensemble: Ensemble) -> None:
        parameters = ensemble.load_parameters(parameter.name).sort("realization")
        for realization, value in parameters.iter_rows():
            ensemble.save_response(
                "gen_data",
                pl.DataFrame(
                    {
                        "response_key": "AMPLITUDE",
                        "report_step": 0,
                        "index": np.arange(amplitudes_per_horizon, dtype=np.uint16),
                        "values": np.full(
                            amplitudes_per_horizon, value, dtype=np.float32
                        ),
                    },
                    schema_overrides={"report_step": pl.UInt16},
                ),
                realization,
            )
        ensemble.refresh_ensemble_state()

    def evaluate(_model, _run_args, ensemble, _evaluator_server_config):
        save_responses(ensemble)

    monkeypatch.setattr(MultipleDataAssimilation, "_evaluate_and_postprocess", evaluate)
    experiment_name = "capped-drogon"
    prior_id = None
    if reuse_prior:
        with open_storage(config.ens_path, mode="w") as storage:
            uncapped = storage.create_experiment(
                experiment_config={
                    "parameter_configuration": [parameter.model_dump(mode="json")],
                    "response_configuration": [
                        response.model_dump(mode="json")
                        for response in config.ensemble_config.response_configuration
                    ],
                    "observations": [
                        obs.model_dump(mode="json") for obs in observations
                    ],
                },
                name="uncapped-drogon",
            )
            prior = storage.create_ensemble(
                uncapped, name="iter-0", ensemble_size=ensemble_size
            )
            prior.save_parameters(
                pl.DataFrame(
                    {
                        "realization": np.arange(ensemble_size),
                        parameter.name: np.linspace(-1, 1, ensemble_size),
                    }
                )
            )
            save_responses(prior)
            prior_id = str(prior.id)
        experiment_name = "Run from iter-0"
    else:
        config.observation_declarations = observations

    assert config.analysis_config.observation_settings.auto_scale_variance_cap is None
    status_queue = SimpleQueue()
    model = create_model(
        config,
        Namespace(
            mode=ES_MDA_MODE,
            experiment_name=experiment_name,
            target_ensemble="iter-%d",
            realizations=None,
            prior_ensemble_id=prior_id,
            weights=None,
            parameter_configuration=[parameter],
        ),
        status_queue,
    )
    model.start_simulations_thread(EvaluatorServerConfig())
    event = status_queue.get_nowait()
    while not isinstance(event, EndEvent):
        event = status_queue.get_nowait()
    assert not event.failed, event.msg

    with open_storage(config.ens_path) as storage:
        experiment = storage.get_experiment_by_name(experiment_name)
        settings = experiment.experiment_config["update_settings"]
        assert settings["auto_scale_variance_cap"] == pytest.approx(24.81)
        for iteration, weight in enumerate((7.0, 3.5, 1.75), start=1):
            ensemble = experiment.get_ensemble_by_name(f"iter-{iteration}")
            (scaling_table,) = ensemble.load_blob_metadata(BlobType.UPDATE_DATA_TABLE)
            assert scaling_table.blob_info.summary["Clipped observations"] == "32"
            assert scaling_table.blob_info.summary["Variance cap"] == "24.81"
            (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)
            assert report.blob_info.summary["Global scaling"] == str(weight)
            applied = pl.read_parquet(io.BytesIO(ensemble.load_blob(report.uri)))
            scaling = (applied["scaled_obs_error"] / applied["std"]).to_numpy()
            variance = scaling**2 / weight
            seismic = applied["observation_key"].is_in(horizons).to_numpy()
            np.testing.assert_allclose(variance[seismic], 24.81)
            np.testing.assert_allclose(variance[~seismic], 1.0)
