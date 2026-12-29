from __future__ import annotations
from tensorflow.keras import Model
from tensorflow.keras.layers import Concatenate, InputLayer
from psyki.ski import Injector
from psyki.logic import Theory
from psyki.fuzzifiers import Fuzzifier
from psyki.utils import model_deep_copy


class KINS(Injector):
    """
    This injector builds a set of moduls, aka ad-hoc layers, and inserts them into the predictor (a neural network).
    In this way the predictor can exploit the knowledge via these modules which mimic the logic formulae.
    With the default fuzzifier this is the implementation of KINS: Knowledge injection via network structuring.
    """

    def __init__(self, predictor: Model, fuzzifier: str, layer: int = 0):
        """
        @param predictor: the predictor.
        @param layer: the level of the layer where to perform the injection.
        @param fuzzifier: the fuzzifier used to map the knowledge (by default it is SubNetworkBuilder).
        """
        self._predictor = model_deep_copy(predictor)
        self._layers = [
            layer
            for layer in self._predictor.layers
            if not isinstance(layer, InputLayer)
        ]
        if not 0 <= layer < len(self._layers):
            raise ValueError(f"Injection layer must be in [0, {len(self._layers) - 1}]")
        self._layer = layer
        self._fuzzifier_name = fuzzifier

    def inject(self, theory: Theory) -> Model:
        """Insert modules in a single chain of layers, retaining pretrained weights."""
        inputs = self._predictor.inputs[0]
        fuzzifier = Fuzzifier.get(self._fuzzifier_name)(
            [inputs, theory.feature_mapping]
        )
        modules = fuzzifier.visit(theory.formulae)
        x = inputs
        for index, original in enumerate(self._layers):
            if index == self._layer:
                x = Concatenate(axis=1)([x, *modules])
            # Keras 3 locks the state of built layers. Rebuild before transferring
            # weights so repeated injections never modify the original graph.
            layer = type(original).from_config(original.get_config())
            x = layer(x)
            weights = layer.get_weights()
            for i, old in enumerate(original.get_weights()):
                if weights[i].shape == old.shape:
                    weights[i] = old
                elif (
                    old.shape[1:] == weights[i].shape[1:]
                    and old.shape[0] < weights[i].shape[0]
                ):
                    weights[i][: old.shape[0]] = old
                else:
                    raise ValueError(f"Cannot expand weights for layer {original.name}")
            layer.set_weights(weights)
        return fuzzifier.enriched_model(Model(inputs, x))
