"""Small train-only ARX baseline to compare against the offline recurrent ensemble."""
from dataclasses import dataclass

import numpy as np

from .evaluation import EgoLayout, PredictorInput, _integrate_body_velocity

EGO = EgoLayout(0, 1, 2, 3, 4, 5)


@dataclass(frozen=True)
class DriveBaseline:
    coefficients: tuple[tuple[float, ...], ...]
    step_ns: int

    @classmethod
    def fit(cls, training_windows):
        """One transition per training cutoff. Avoid overweighting overlapping futures."""
        if not training_windows:
            raise ValueError("training windows required")
        dt = training_windows[0].timestep_ns
        gram = np.eye(13, dtype=np.float64) * 1e-3
        cross = np.zeros((13, 3), dtype=np.float64)
        for window in training_windows:
            if (window.timestep_ns != dt or len(window.history) < 2
                    or not window.history_actions or len(window.initial_state) != 6):
                raise ValueError("fixed timestep and two swerve states required")
            x = np.asarray((*window.initial_state[3:], *window.history[-2].values[3:],
                            *window.actions[0].values, *window.history_actions[-1].values, 1.))
            y = np.asarray(window.targets[0].values[3:])
            gram += np.outer(x, x)
            cross += np.outer(x, y)
        weights = np.linalg.solve(gram, cross)
        if not np.isfinite(weights).all():
            raise ValueError("nonfinite linear response")
        return cls(tuple(map(tuple, weights.tolist())), dt)

    def __call__(self, inputs: PredictorInput):
        if inputs.timestep_ns != self.step_ns or len(inputs.history) < 2 or not inputs.history_actions:
            raise ValueError("missing swerve history")
        previous = inputs.history[-2][3:]
        previous_command = inputs.history_actions[-1]
        state = list(inputs.history[-1])
        forecast = []
        weights = np.asarray(self.coefficients)
        for command in inputs.actions:
            prior = state[3:]
            response = np.asarray((*prior, *previous, *command, *previous_command, 1.)) @ weights
            velocity = response.tolist()
            average = [(a+b)*.5 for a, b in zip(prior, velocity)]
            _integrate_body_velocity(state, EGO, *average, self.step_ns / 1e9)
            state[3:] = velocity
            forecast.append(tuple(state))
            previous, previous_command = prior, command
        return tuple(forecast)
