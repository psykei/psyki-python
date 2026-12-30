from __future__ import annotations
from typing import Iterable, Callable
from tensorflow import Tensor, stack
from tensorflow.keras import Model
from tensorflow.keras.layers import Concatenate, Lambda
from tensorflow.keras.utils import custom_object_scope
from psyki.ski import Injector, EnrichedModel, KILLFormula
from psyki.logic import Theory
from psyki.fuzzifiers import Fuzzifier
from psyki.utils import model_deep_copy


class KILL(Injector):
    def __init__(
        self, predictor: Model, fuzzifier: str, *, formula: KILLFormula = "additive"
    ):
        """
        @param predictor: the predictor.
        @param fuzzifier: the fuzzifier used to map the knowledge.
        @param formula: additive penalty or the legacy 0.6.0 multiplier.
        """
        if formula not in ("additive", "legacy"):
            raise ValueError("KILL formula must be 'additive' or 'legacy'")
        self._formula = formula
        self._predictor: Model = model_deep_copy(predictor)
        self._fuzzifier_name = fuzzifier

    class ConstrainedModel(EnrichedModel):
        def __init__(
            self,
            original_predictor: Model,
            constraints: Iterable[Callable],
            custom_objects: dict,
            *,
            formula: KILLFormula = "additive",
        ):
            self._formula = formula
            self._constraints = tuple(constraints)
            self._input_shape = original_predictor.input_shape
            predictor_output = original_predictor.outputs[0]
            x = Concatenate(axis=1)([original_predictor.inputs[0], predictor_output])
            x = Lambda(self._cost, original_predictor.output_shape[1:])(x)
            model = Model(original_predictor.inputs[0], x)
            super().__init__(model, custom_objects)
            self._unconstrained_output = predictor_output

        def remove_constraints(self) -> Model:
            """
            Remove the lambda layer obtained by the injected knowledge.
            """
            return Model(self.input, self._unconstrained_output)

        def copy(self) -> EnrichedModel:
            with custom_object_scope(self.custom_objects):
                model = model_deep_copy(self.remove_constraints())
                return KILL.ConstrainedModel(
                    model, self._constraints, self.custom_objects, formula=self._formula
                )

        def _cost(self, output_layer: Tensor) -> Tensor:
            input_len = self._input_shape[1]
            x, y = output_layer[:, :input_len], output_layer[:, input_len:]
            if self._formula == "legacy":
                cost = stack(
                    [function(x, 1 - y) for function in self._constraints], axis=1
                )
                return y * (1 + cost)
            # With softmax and binary rule bodies, a violated class costs
            # exactly its probability. Use the prediction itself, as in 0.1.13.dev7.
            cost = stack([function(x, y) for function in self._constraints], axis=1)
            return y + cost

    def inject(self, theory: Theory) -> Model:
        fuzzifier = Fuzzifier.get(self._fuzzifier_name)(
            [theory.class_mapping, theory.feature_mapping]
        )
        dict_functions = fuzzifier.visit(theory.formulae)
        # To ensure that every function refers to the right class we check the associated class name.
        sorted_class_mapping = sorted(theory.class_mapping.items(), key=lambda i: i[1])
        fuzzy_functions = [dict_functions[name] for name, _ in sorted_class_mapping]
        return self.ConstrainedModel(
            model_deep_copy(self._predictor),
            fuzzy_functions,
            fuzzifier.custom_objects,
            formula=self._formula,
        )
