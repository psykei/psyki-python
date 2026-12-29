from typing import Callable
import tensorflow as tf
from tensorflow.keras.layers import Maximum
from tensorflow.keras import Model
from psyki.logic import *
from tensorflow.keras.layers import Dense, Concatenate
from tensorflow import Tensor
from tensorflow.keras.initializers import constant, Zeros
from psyki.fuzzifiers import StructuringFuzzifier
from psyki.logic.operators import (
    Disjunction,
    Conjunction,
    Equal,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
)
from psyki.ski import EnrichedModel
from psyki.utils import eta_one_abs, eta, concat, match_case


class Towell(StructuringFuzzifier):
    """
    Fuzzifier that implements the mapping from crispy logic knowledge into neural networks proposed by Geoffrey Towell.
    The fuzzifier is extended to support the logic assignment operator 'is' and the equality logic operator.
    The equality operator should be used only as a syntactic sugar to deal directly with categorical features.
    """

    name = "towell"
    custom_objects: dict[str:Callable] = {"eta_one_abs": eta_one_abs, "eta": eta}
    special_predicates: list[str] = ["m_of_n"]

    def __init__(
        self, predictor_input: Tensor, feature_mapping: dict[str, int], omega: float = 4
    ):
        super().__init__()
        self.predictor_input = predictor_input
        self.feature_mapping = feature_mapping
        self.omega = omega
        self.classes: dict[str, Tensor] = {}
        self.class_call: dict[str, Tensor] = {}
        self._class_calls: dict[str, list[Tensor]] = {}
        self._trainable = False

    @staticmethod
    def CustomDense(kernel_initializer, trainable, bias_initializer):
        # Keep the threshold fixed even when the incoming weights are trainable.
        return tf.keras.Sequential(
            [
                Dense(
                    1,
                    kernel_initializer=kernel_initializer,
                    trainable=trainable,
                    use_bias=False,
                ),
                tf.keras.layers.Rescaling(scale=1.0, offset=-bias_initializer.value),
                tf.keras.layers.Activation("sigmoid"),
            ]
        )

    @staticmethod
    def enriched_model(model: Model) -> EnrichedModel:
        return EnrichedModel(model, Towell.custom_objects)

    def _compute_bias(self, w: Iterable) -> Constant:
        p = len([u for u in w if u > 0])
        return constant((p - 0.5) * self.omega)

    def _visit_formula(self, node: DefinitionFormula, local_mapping, substitutions):
        self._trainable = node.trainable
        self._visit_definition_clause(node.lhs, node.rhs, local_mapping, substitutions)

    # All the following _visit* functions should return a neuron and the weights to initialise it.
    def _visit_definition_clause(
        self, lhs: DefinitionClause, rhs: Clause, local_mapping, substitutions
    ):
        predicate_name = lhs.predication
        output_value = str(lhs.args.last)
        output_value = None if output_value[0].isupper() else str(lhs.args.last)

        # If it is a classification rule
        if output_value is not None:
            # Populate variable matching with features
            for arg in lhs.args.unfolded:
                if isinstance(arg, Variable):
                    if str(arg) in self.feature_mapping.keys():
                        local_mapping[arg] = arg
                    else:
                        raise Exception(
                            "Variable " + str(arg) + " does not match any feature"
                        )
            net: Tensor = self._visit(rhs, local_mapping, substitutions)[0]
            if output_value is not None and not output_value[0].isupper():
                if output_value not in self.classes.keys():
                    # New predicate
                    self.classes[output_value] = net
                    self.class_call[output_value] = net
                    self._class_calls[output_value] = [net]
                else:
                    # Already encountered predicate, this means that it should come in disjunction.
                    # Therefore, a new unit must be created with bias omega / 2.
                    incomplete_functions = self._class_calls[output_value]
                    incomplete_functions.append(net)
                    self._class_calls[output_value] = incomplete_functions
                    # new weights
                    w = len(self._class_calls[output_value]) * [self.omega]
                    neuron = Towell.CustomDense(
                        kernel_initializer=constant([[weight] for weight in w]),
                        trainable=self._trainable,
                        bias_initializer=constant(0.5 * self.omega),
                    )
                    neuron = neuron(concat(self._class_calls[output_value]))
                    self.class_call[output_value] = neuron
                    self.classes[output_value] = neuron
        else:
            # All variables are considered not ground.
            not_grounded: list[Variable] = [
                arg for arg in lhs.args.unfolded if isinstance(arg, Variable)
            ]
            # Map variables that are not matching features with their substitutions
            if len(not_grounded) > 0:
                sub_dict = {v: rhs.get_substitution(v) for v in not_grounded}
                body = rhs.copy()  # rhs.remove_variable_assignment(not_grounded)
                subs: tuple[Clause, dict[Variable, Clause]] = (body, sub_dict)
                if predicate_name not in self.assignment_mapping.keys():
                    self.assignment_mapping[predicate_name] = [subs]
                else:
                    self.assignment_mapping[predicate_name] = self.assignment_mapping[
                        predicate_name
                    ] + [subs]
            if predicate_name not in self.predicate_call_mapping.keys():
                local_args = [
                    var for var in lhs.args.unfolded if isinstance(var, Variable)
                ]
                predicate: Callable = lambda m: lambda s: self._visit(rhs, m, s)[0]
                self.predicate_call_mapping[predicate_name] = predicate, local_args
                self._class_calls[predicate_name] = [predicate]
            else:
                incomplete_functions, local_args = self.predicate_call_mapping[
                    predicate_name
                ]
                new_predicate: Callable = lambda m: lambda s: self._visit(rhs, m, s)[0]
                new_rhs = self._class_calls[predicate_name]
                new_rhs.append(new_predicate)
                self._class_calls[predicate_name] = new_rhs
                w = len(self._class_calls[predicate_name]) * [self.omega]
                layers = lambda m: lambda s: Concatenate(axis=1)(
                    [l(m)(s) for l in self._class_calls[predicate_name]]
                )
                predicate: Callable = lambda m: lambda s: Towell.CustomDense(
                    kernel_initializer=constant([[weight] for weight in w]),
                    trainable=self._trainable,
                    bias_initializer=constant(0.5 * self.omega),
                )(layers(m)(s))
                self.predicate_call_mapping[predicate_name] = predicate, local_args

    def _visit_expression(
        self, node: Expression, local_mapping, substitutions
    ) -> tuple[any, float]:
        """
        @return the corresponding antecedent network and the omega weight
        """
        o = self.omega
        if node.is_optimized and node.op.is_optimizable:
            children = [
                self._visit(child, local_mapping, substitutions)
                for child in node.unfolded_arguments
            ]
            previous_layer, w = [child[0] for child in children], [
                child[1] for child in children
            ]
        else:
            lhs, lhs_w = self._visit(node.lhs, local_mapping, substitutions)
            rhs, rhs_w = self._visit(node.rhs, local_mapping, substitutions)
            previous_layer = [lhs, rhs]
            w = [lhs_w, rhs_w]
        cases = [
            (
                Disjunction.symbol,
                Towell.CustomDense(
                    kernel_initializer=constant([[weight] for weight in w]),
                    trainable=self._trainable,
                    bias_initializer=constant(0.5 * o),
                ),
            ),
            (
                Conjunction.symbol,
                Towell.CustomDense(
                    kernel_initializer=constant([[weight] for weight in w]),
                    trainable=self._trainable,
                    bias_initializer=self._compute_bias(w),
                ),
            ),
            (
                Equal.symbol,
                Dense(
                    1,
                    kernel_initializer=constant([[1], [-1]]),
                    trainable=self._trainable,
                    activation=eta_one_abs,
                ),
            ),
            (
                Less.symbol,
                Dense(
                    1,
                    kernel_initializer=constant([[-1], [1]]),
                    trainable=self._trainable,
                    bias_initializer=constant([0.5]),
                    activation=eta,
                ),
            ),
            (
                LessEqual.symbol,
                Dense(
                    1,
                    kernel_initializer=constant([[-1], [1]]),
                    trainable=self._trainable,
                    bias_initializer=constant([1.0]),
                    activation=eta,
                ),
            ),
            (
                Greater.symbol,
                Dense(
                    1,
                    kernel_initializer=constant([[1], [-1]]),
                    trainable=self._trainable,
                    bias_initializer=constant([0.5]),
                    activation=eta,
                ),
            ),
            (
                GreaterEqual.symbol,
                Dense(
                    1,
                    kernel_initializer=constant([[1], [-1]]),
                    trainable=self._trainable,
                    bias_initializer=constant([1.0]),
                    activation=eta,
                ),
            ),
            (node.op.symbol, None),
        ]
        matched = match_case(node.op.symbol, cases)
        if matched is not None:
            return matched(concat(previous_layer)), o
        else:
            raise Exception("Unexpected symbol " + node.op.symbol)

    def _assign_variables(self, mappings, local_mapping, substitutions) -> Any:
        sub_copy = substitutions
        loc_copy = local_mapping
        subs: dict[Variable, tuple[list[Clause], list[Clause]]] = {}
        layers = []
        for element in mappings:
            body, mapping = element
            layers.append(self._visit(body, loc_copy, sub_copy)[0])
            for k, v in mapping.items():
                if k in subs.keys():
                    subs[k] = (subs[k][0] + [body], subs[k][1] + [v])
                else:
                    subs[k] = ([body], [v])
        for variable, (bodies, values) in subs.items():
            scores = Concatenate(axis=1)(
                [self._visit(body, loc_copy, sub_copy)[0] for body in bodies]
            )
            choices = Concatenate(axis=1)(
                [self._visit(value, loc_copy, sub_copy)[0] for value in values]
            )
            index = tf.keras.ops.argmax(scores, axis=1, keepdims=True)
            substitutions[variable] = tf.keras.ops.take_along_axis(
                choices, index, axis=1
            )
        return Maximum()(layers)

    def _visit_variable(
        self, node: Variable, local_mapping, substitutions
    ) -> tuple[any, float]:
        """
        @return the corresponding antecedent network and the omega weight
        """
        if node in substitutions.keys():
            return substitutions[node], self.omega  # (self.predictor_input)
        else:
            grounding = local_mapping[node]
            if isinstance(grounding, Variable):
                if grounding.name in self.feature_mapping.keys():
                    return (
                        tf.keras.ops.take(
                            self.predictor_input,
                            [self.feature_mapping[grounding.name]],
                            axis=1,
                        ),
                        self.omega,
                    )
                else:
                    return (
                        self._visit_variable(grounding, local_mapping, substitutions),
                        self.omega,
                    )
            else:
                return (
                    self._visit(local_mapping[node], local_mapping, substitutions),
                    self.omega,
                )

    def _visit_boolean(self, node: Boolean):
        return (
            Dense(
                1,
                kernel_initializer=Zeros,
                bias_initializer=constant(1.0 if node.is_true else 0.0),
                trainable=True,
                activation=None,
            )(self.predictor_input),
            self.omega,
        )

    def _visit_number(self, node: Number):
        # This fuzzifier deals only with integers that represent categorical features values.
        # It cannot operate real numbers!
        assert node.value.is_integer()
        return (
            Dense(
                1,
                kernel_initializer=Zeros,
                bias_initializer=constant(node.value),
                trainable=True,
                activation=None,
            )(self.predictor_input),
            self.omega,
        )

    def _visit_unary(self, node: Unary) -> tuple[any, float]:
        """
        @return the corresponding antecedent network and the omega weight
        """
        return self.predicate_call_mapping[node.predicate][1]({}), self.omega

    def _visit_negation(
        self, node: Negation, local_mapping, substitutions
    ) -> tuple[any, float]:
        """
        @return the corresponding antecedent network and its weight with negative symbol
        """
        layer, w = self._visit(node.predicate, local_mapping, substitutions)
        return layer, -w

    def _visit_nary(self, formula: Nary, local_mapping, substitutions):
        # Handle special predicates
        if formula.predicate in self.special_predicates:
            if formula.predicate == "m_of_n":
                return self._visit_m_of_n(formula, local_mapping, substitutions)
            else:
                raise Exception("Unexpected special predicate")
        else:
            return (
                super(Towell, self)._visit_nary(formula, local_mapping, substitutions),
                self.omega,
            )

    def _visit_m_of_n(self, formula: Nary, local_mapping, substitutions):
        args = formula.args.unfolded
        m = args[0]
        assert isinstance(m, Number)
        threshold = int(m.value)
        assert threshold <= len(args) - 1
        previous_layers = [
            self._visit(arg, local_mapping, substitutions) for arg in args[1:]
        ]
        new_previous_layers = []
        w = (len(args) - 1) * [self.omega]
        for i, element in enumerate(previous_layers):
            if hasattr(element, "__len__"):
                new_element, new_w = element
                new_previous_layers.append(new_element)
                w[i] = new_w
            else:
                new_previous_layers.append(element)
        bias_initializer = constant(int(m.value) - 0.5 * self.omega)
        layer = Towell.CustomDense(
            kernel_initializer=constant([[weight] for weight in w]),
            trainable=self._trainable,
            bias_initializer=bias_initializer,
        )(concat(new_previous_layers))
        return layer, self.omega

    def _clear(self):
        self.classes = {}
        self.class_call = {}
        self._class_calls = {}
        self.assignment_mapping = {}
        self.predicate_call_mapping = {}
        self._trainable = False
