from __future__ import annotations
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal
from psyki.utils import model_deep_copy
from tensorflow.keras import Model
from tensorflow.keras.utils import custom_object_scope
from psyki.logic import Theory
from pathlib import Path

if TYPE_CHECKING:
    from psyki.ski.output_constraints import MaxConstraint


PATH = Path(__file__).parents[0]
KILLFormula = Literal["additive", "legacy"]


class Injector:
    """
    An ski allows a sub-symbolic predictor to exploit prior symbolic knowledge.
    The knowledge is provided via symbolic representation (e.g., logic knowledge).
    Usually, after the injection, the predictor must be trained like in a standard ML workflow.
    """

    _predictor: Any  # Any class that has methods fit and predict

    @abstractmethod
    def inject(self, theory: Theory) -> Any:
        """
        @param theory: the theory to inject.
        """
        pass

    @staticmethod
    def kill(
        model: Model,
        fuzzifier: str = "lukasiewicz",
        *,
        formula: KILLFormula = "additive",
    ) -> Injector:
        """Add rule penalties to training scores.

        Use formula="legacy" to reproduce the multiplicative layer of PSyKI
        0.6.0. Call remove_constraints() on the trained model for inference.
        """
        from psyki.ski.kill import KILL

        return KILL(model, fuzzifier, formula=formula)

    @staticmethod
    def kins(
        model: Model, fuzzifier: str = "netbuilder", injection_layer: int = 0
    ) -> Injector:
        from psyki.ski.kins import KINS

        return KINS(model, fuzzifier, injection_layer)

    @staticmethod
    def kbann(
        model: Model, fuzzifier: str = "towell", omega: float = 4.0, gamma: float = 0.0
    ) -> Injector:
        from psyki.ski.kbann import KBANN

        return KBANN(model, fuzzifier, omega, gamma)

    @staticmethod
    def semantic_loss(model: Model, weight: float = 1.0) -> Injector:
        """Penalize the negative log probability of satisfying the output rules."""
        from psyki.ski.output_constraints import SemanticLoss

        return SemanticLoss(model, weight)

    @staticmethod
    def max_constraint(model: Model) -> MaxConstraint:
        """Enforce child-to-parent implications on multi-label probabilities."""
        from psyki.ski.output_constraints import MaxConstraint

        return MaxConstraint(model)


class EnrichedModel(Model):
    """Functional predictor with the custom objects needed to clone its layers."""

    def __init__(self, original_predictor: Model, custom_objects: dict):
        super().__init__(original_predictor.input, original_predictor.output)
        self.custom_objects = custom_objects

    def _copy_graph(self) -> Model:
        with custom_object_scope(self.custom_objects):
            return model_deep_copy(Model(self.input, self.output))

    def copy(self) -> EnrichedModel:
        return EnrichedModel(self._copy_graph(), self.custom_objects)
