
import pytest

from cv_engine.automl import CVAutoML


@pytest.fixture
def automl():
    return CVAutoML()


def test_initial_workflow_status(automl):
    report = automl.get_workflow_status()

    assert report["total_steps"] == 15
    assert report["completed_steps"] == 0
    assert report["progress_percentage"] == 0


def test_register_step(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: {"files": 10}
    )

    assert "dataset_loading" in automl.get_registered_steps()


def test_invalid_stage_registration(automl):
    with pytest.raises(ValueError):
        automl.register_step("invalid_stage", lambda context: None)


def test_non_callable_handler(automl):
    with pytest.raises(TypeError):
        automl.register_step("dataset_loading", "invalid")


def test_run_single_step(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: {"files": 5}
    )

    result = automl.run_step("dataset_loading")

    assert result == {"files": 5}
    assert automl.status["dataset_loading"] == "completed"


def test_results_are_shared_with_next_step(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: {"file_count": 10}
    )

    automl.register_step(
        "dataset_analysis",
        lambda context: context["dataset_loading"]["file_count"] * 2
    )

    result = automl.run_workflow(
        stages=["dataset_loading", "dataset_analysis"]
    )

    assert result["results"]["dataset_analysis"] == 20


def test_workflow_skips_unregistered_steps(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: "loaded"
    )

    result = automl.run_workflow(
        stages=["dataset_loading", "dataset_analysis"]
    )

    assert result["results"]["dataset_loading"] == "loaded"
    assert automl.status["dataset_analysis"] == "pending"


def test_workflow_stops_on_error(automl):
    def failing_handler(context):
        raise RuntimeError("Training failed")

    automl.register_step("dataset_loading", failing_handler)

    automl.register_step(
        "dataset_analysis",
        lambda context: "analyzed"
    )

    result = automl.run_workflow(
        stages=["dataset_loading", "dataset_analysis"]
    )

    assert "dataset_loading" in result["errors"]
    assert automl.status["dataset_analysis"] == "pending"


def test_workflow_continues_on_error(automl):
    def failing_handler(context):
        raise RuntimeError("Test error")

    automl.register_step("dataset_loading", failing_handler)

    automl.register_step(
        "dataset_analysis",
        lambda context: "analyzed"
    )

    result = automl.run_workflow(
        stages=["dataset_loading", "dataset_analysis"],
        stop_on_error=False
    )

    assert automl.status["dataset_loading"] == "failed"
    assert automl.status["dataset_analysis"] == "completed"


def test_reset_workflow(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: "loaded"
    )

    automl.run_step("dataset_loading")
    automl.reset()

    assert automl.results == {}
    assert automl.status["dataset_loading"] == "pending"
    assert "dataset_loading" in automl.get_registered_steps()


def test_get_result(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: "dataset"
    )

    automl.run_step("dataset_loading")

    assert automl.get_result("dataset_loading") == "dataset"


def test_unregister_step(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: None
    )

    automl.unregister_step("dataset_loading")

    assert "dataset_loading" not in automl.get_registered_steps()


def test_unknown_stage_execution(automl):
    with pytest.raises(ValueError):
        automl.run_step("unknown")


def test_workflow_history(automl):
    automl.register_step(
        "dataset_loading",
        lambda context: "loaded"
    )

    automl.run_step("dataset_loading")

    history = automl.get_history()

    assert len(history) == 1
    assert history[0]["status"] == "completed"
