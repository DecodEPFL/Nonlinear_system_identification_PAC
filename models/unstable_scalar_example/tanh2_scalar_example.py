"""Compliant scalar example, STRONGER instability. Same structure as tanh_scalar_example
(global Theorem-1 hypotheses) but with a faster open-loop escape, so that the free-run
training of the direct strategies and the closed-loop training of CLOE are genuinely
explosive, as in the quadratic example.

    plant:       x+ = 3 x + tanh(x) + u      slope 3 + sech^2(x) in (3, 4]  -> escape ~3.5x/step
    controller:  K(y) = -3.5 y + 0.3 tanh(y) global incremental gain 3.5, K(0) = 0

True closed loop (u = K(y) + r, y = x + v):
    d/dx = 3 + sech^2(x) - 3.5 + 0.3 sech^2(x+v) in [-0.5, 0.8]   for EVERY x and v
i.e. uniform contraction with margin 0.2, independent of the noise truncation, and the
true S (r -> y) is genuinely nonlinear.
"""
import torch

from .unstable_scalar_example_plant import NonLinearModel
from .unstable_scalar_example_controller import NonLinearController


class Tanh2UnstablePlant(NonLinearModel):
    def forward(self, u):
        if self.x is None:
            raise ValueError("State not initialized. Call `reset()` before using forward().")
        self.x = 3.0 * self.x + torch.tanh(self.x) + u
        return self.x


class Tanh2Controller(NonLinearController):
    @staticmethod
    def forward(y):
        return -3.5 * y + 0.3 * torch.tanh(y)
