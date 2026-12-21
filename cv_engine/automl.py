
"""
Universal AI Studio - Computer Vision AutoML Controller

Coordinates the CV workflow:
1. Dataset loading
2. Dataset analysis
3. Dataset validation
4. Task detection
5. Annotation
6. Preprocessing
7. Augmentation
8. Model selection
9. Model training
10. Hyperparameter tuning
11. Evaluation
12. Model comparison
13. Model export
14. Prediction
15. Package export

Each stage is connected through a callable handler. This keeps
the controller independent of individual module signatures.
"""

from datetime import datetime
from typing import Callable, Dict, Any, Optional


class CVAutoML:
    """Manage and execute the Computer Vision AutoML workflow."""

    WORKFLOW_STAGES = [
        "dataset_loading",
        "dataset_analysis",
        "dataset_validation",
        "task_detection",
        "annotation",
        "preprocessing",
        "augmentation",
        "model_selection",
        "model_training",
        "hyperparameter_tuning",
        "evaluation",
        "model_comparison",
        "model_export",
        "prediction",
        "package_export",
    ]

    def __init__(self):
        self.handlers: Dict[str, Callable] = {}
        self.results: Dict[str, Any] = {}
        self.status: Dict[str, str] = {
            stage: "pending" for stage in self.WORKFLOW_STAGES
        }
        self.history = []
        self.errors = {}

    def register_step(
        self,
        stage: str,
        handler: Callable
    ) -> None:
        """Register a function to execute a workflow stage."""

        if stage not in self.WORKFLOW_STAGES:
            raise ValueError(f"Unknown workflow stage: {stage}")

        if not callable(handler):
            raise TypeError("Handler must be callable.")

        self.handlers[stage] = handler

    def unregister_step(self, stage: str) -> None:
        """Remove a registered workflow handler."""

        if stage not in self.WORKFLOW_STAGES:
            raise ValueError(f"Unknown workflow stage: {stage}")

        self.handlers.pop(stage, None)

    def get_registered_steps(self):
        """Return all registered workflow stages."""

        return list(self.handlers.keys())

    def get_pending_steps(self):
        """Return stages that have not completed."""

        return [
            stage
            for stage in self.WORKFLOW_STAGES
            if self.status[stage] == "pending"
        ]

    def get_workflow_status(self):
        """Return a complete workflow status report."""

        completed = sum(
            1 for value in self.status.values()
            if value == "completed"
        )

        failed = sum(
            1 for value in self.status.values()
            if value == "failed"
        )

        return {
            "total_steps": len(self.WORKFLOW_STAGES),
            "completed_steps": completed,
            "failed_steps": failed,
            "pending_steps": len(self.WORKFLOW_STAGES) - completed - failed,
            "status": dict(self.status),
            "progress_percentage": round(
                completed / len(self.WORKFLOW_STAGES) * 100, 2
            ),
        }

    def run_step(
        self,
        stage: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Any:
        """Execute one registered workflow stage."""

        if stage not in self.WORKFLOW_STAGES:
            raise ValueError(f"Unknown workflow stage: {stage}")

        if stage not in self.handlers:
            raise ValueError(
                f"No handler registered for workflow stage: {stage}"
            )

        handler = self.handlers[stage]

        if not callable(handler):
            raise TypeError(f"Invalid handler for stage: {stage}")

        execution_context = dict(context or {})
        execution_context.update(self.results)

        self.status[stage] = "running"
        started_at = datetime.now().isoformat()

        try:
            result = handler(execution_context)

            self.results[stage] = result
            self.status[stage] = "completed"

            self.history.append({
                "stage": stage,
                "status": "completed",
                "started_at": started_at,
                "completed_at": datetime.now().isoformat(),
            })

            return result

        except Exception as error:
            self.status[stage] = "failed"
            self.errors[stage] = str(error)

            self.history.append({
                "stage": stage,
                "status": "failed",
                "started_at": started_at,
                "failed_at": datetime.now().isoformat(),
                "error": str(error),
            })

            raise

    def run_workflow(
        self,
        stages=None,
        context: Optional[Dict[str, Any]] = None,
        stop_on_error: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute registered stages in workflow order.

        Each handler receives a dictionary containing the initial
        context and results from previously completed stages.
        """

        selected_stages = (
            list(stages) if stages is not None
            else list(self.WORKFLOW_STAGES)
        )

        for stage in selected_stages:
            if stage not in self.WORKFLOW_STAGES:
                raise ValueError(f"Unknown workflow stage: {stage}")

        workflow_context = dict(context or {})
        execution_errors = {}

        for stage in selected_stages:
            if stage not in self.handlers:
                continue

            if self.status[stage] == "completed":
                continue

            try:
                result = self.run_step(
                    stage,
                    context=workflow_context
                )
                workflow_context[stage] = result

            except Exception as error:
                execution_errors[stage] = str(error)

                if stop_on_error:
                    break

        return {
            "results": dict(self.results),
            "errors": execution_errors,
            "history": list(self.history),
            "workflow_status": self.get_workflow_status(),
        }

    def get_result(self, stage: str) -> Any:
        """Get the saved result of a workflow stage."""

        if stage not in self.WORKFLOW_STAGES:
            raise ValueError(f"Unknown workflow stage: {stage}")

        return self.results.get(stage)

    def reset(self) -> None:
        """Reset workflow execution data without removing handlers."""

        self.results.clear()
        self.history.clear()
        self.errors.clear()

        self.status = {
            stage: "pending" for stage in self.WORKFLOW_STAGES
        }

    def get_history(self):
        """Return workflow execution history."""

        return list(self.history)
