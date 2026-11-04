"""
models/closed_loop_model.py — ICI closed-loop model wrapper.

Implements the model architecture from Figure 2 / Eq. 5 of the paper:
    ŷ° = Ŝ(û − K(ŷ°))

Structurally, this is equivalent to the closed-loop system of Ŝ and K,
where Ŝ is the trainable stable operator (ContractiveREN) and K is the
known stabilizing controller.

Two roles in the codebase:

1. Indirect ICI training (Strategy 3 / SVGD):
   The `system_model` is a ContractiveREN (i.e., Ŝ). The ICI formula
   simplifies to Ŝ(r) at high SNR (Remark 3), so the training loop feeds
   the excitation r directly to Ŝ — `ClosedLoopSystem` is not used for the
   loss itself, only for inference.

2. Closed-loop evaluation (Strategy 3 OL evaluation):
   `ClosedLoopSystem(REN, controller, negative=True)` simulates Ĝ's
   open-loop response by negating the controller, effectively cancelling the
   feedback loop:  u = −K(y) + r  recovers the open-loop drive.
   This allows computing the OL MSE for a model trained indirectly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ClosedLoopSystem(nn.Module):
    """
    Simulates the closed-loop interconnection of a system model and a controller.

    Forward dynamics at each step t:
        control_u = ±K(y_{t-1})       (sign depends on `negative`)
        u_t       = control_u + r_t    (r_t is the external excitation)
        y_t       = system_model(u_t) + v_t
    """

    def __init__(self, system_model, controller, negative: bool = False):
        super().__init__()
        self.system_model = system_model
        self.controller = controller
        self.negative = negative
        self.output_dim = self.system_model.output_dim
        self.input_dim = self.system_model.input_dim
        self.state_dim = self.system_model.state_dim

        self.register_buffer('x', None)
        self.register_buffer('y_prev', None)

    def reset(self, x0=None, batch_size=1):
        """
        Reset the internal state.

        Args:
            x0 (torch.Tensor, optional): Initial state, shape = (batch_size, 1, state_dim).
            batch_size (int): Batch size for initialization.
        """

        self.system_model.reset(x0, batch_size)
        self.x = self.system_model.x
        y0 = self.y0_from_x0(self.system_model.x)
        self.y_prev = y0
        if hasattr(self.controller, 'pos_controller'):
            self.controller.pos_controller.reset(x0)

        if hasattr(self.controller, 'angle_controller'):
            self.controller.angle_controller.reset(x0)

    def y0_from_x0(self, x0):
        y0 = self.system_model.y0_from_x0(x0)
        return y0

    def forward(self, u_ext):
        """
        Compute the next output of the system.

        Args:
            u_ext (torch.Tensor): external input at t. shape = (batch_size, 1, input_dim)

        Returns:
            torch.Tensor: Next output at t+1. shape = (batch_size, 1, output_dim)
        """

        #Compute next state and output
        control_u = self.controller.forward(self.y_prev)  # Compute control input
        # minus sign for the control input
        if self.negative:
            control_u = -control_u
        u = control_u + u_ext
        y = self.system_model.forward(u)
        self.y_prev = y
        return y


    def run(self, x0, u_ext, output_noise=None):
        """
        Simulates the closed-loop system for a given initial condition.

        Args:
            x0 (torch.Tensor): Initial state. Shape = (batch_size, 1, state_dim)
            u_ext (torch.Tensor): External input signal. Shape = (batch_size, horizon, input_dim)
            output_noise: realizations of output noise

        Returns:
            torch.Tensor: Trajectories of outputs (batch_size, horizon, output_dim) [y0, ..., y_T-1]
        """

        batch_size = u_ext.shape[0]
        horizon = u_ext.shape[1]

        # Storage for trajectories
        y_traj = []
        u_traj = []
        if output_noise is None:
            output_noise = torch.zeros(batch_size, horizon, self.output_dim)
        self.system_model.reset(x0, batch_size)
        if hasattr(self.controller, 'pos_controller'):
            self.controller.pos_controller.reset(x0)

        if hasattr(self.controller, 'angle_controller'):
            self.controller.angle_controller.reset(x0)

        # Use pre-generated noise
        y0 = self.y0_from_x0(self.system_model.x)
        y = y0 + output_noise[:, 0:1, :]  # First noise realization
        self.y_prev = y

        for t in range(horizon):
            y_traj.append(y)  # Store output
            control_u = self.controller.forward(self.y_prev)  # Compute control input
            if self.negative:
                control_u = -control_u
            u = control_u + u_ext[:, t:t + 1, :]  # Compute total input to plant
            u_traj.append(u)  # Store input trajectory

            # Use pre-generated noise
            y = self.system_model.forward(u) + output_noise[:, t + 1:t + 2, :]
            self.y_prev = y

        # Convert lists to tensors
        y_traj = torch.cat(y_traj, dim=1)  # Shape: (batch_size, horizon, output_dim)
        u_traj = torch.cat(u_traj, dim=1)  # Shape: (batch_size, horizon, input_dim)

        return u_traj, y_traj

    def __call__(self, x0, u_ext, output_noise):
        """

        Args:
            x0 (torch.Tensor): Initial state. Shape = (batch_size, 1, state_dim)
            u_ext (torch.Tensor): External input signal. Shape = (batch_size, horizon, input_dim)
            output_noise_std: standard deviation of output noise

        Returns:
            torch.Tensor: Trajectories of outputs (batch_size, horizon, output_dim) [y0, ..., y_T-1]
        """
        return self.run(x0, u_ext, output_noise)