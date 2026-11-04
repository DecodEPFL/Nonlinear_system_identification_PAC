import torch
import torch.nn as nn
import torch.nn.functional as F

class NonLinearModel(nn.Module):
    def __init__(self, state_dim, input_dim, output_dim):
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Initialize internal state to None by default
        self.register_buffer('x', None)

    def reset(self, x0=None, batch_size=1):
        """
        Reset the internal state.

        Args:
            x0 (torch.Tensor, optional): Initial state, shape = (batch_size, 1, state_dim).
            batch_size (int): Batch size for initialization.
        """
        if x0 is None:
            x0 = torch.zeros(batch_size, 1, self.state_dim)  # Default to zeros
        else:
            # Ensure x0 has the correct shape
            x0 = x0.view(-1, 1, self.state_dim)  # Ensure shape (batch_size, 1, state_dim)
            x0 = x0.expand(batch_size, -1, -1)  # Expand if needed

        self.x = x0

    @staticmethod
    def y0_from_x0(x0):
        y0 = x0
        return y0

    def forward(self, u):
        """
        Compute the next output of the system.

        Args:
            u (torch.Tensor): Plant's input at t. Shape = (batch_size, 1, input_dim)

        Returns:
            torch.Tensor: Output of the system at t+1. Shape = (batch_size, 1, output_dim)
        """
        if self.x is None:
            raise ValueError("State not initialized. Call `reset()` before using forward().")

        # Compute next state and update internal state
        self.x = self.x**2 + 1 + u
        y = self.x  # Output is the updated state

        return y

    def run(self, x0, u_ext, output_noise=None):
        """
        Simulates the open-loop system for a given initial condition and external signal.

        Args:
            x0 (torch.Tensor): Initial state.
            u_ext (torch.Tensor): External input signal. Shape = (batch_size, horizon, input_dim) [u0,...,u_T-1]
            output_noise_std: standard deviation of output noise

        Returns:
            torch.Tensor: Trajectories of outputs (batch_size, horizon, output_dim) [y0, ..., y_T-1]
        """
        horizon = u_ext.shape[1]
        batch_size = u_ext.shape[0]

        # Storage for trajectories
        y_traj = []

        self.reset(x0=x0, batch_size=batch_size)

        if output_noise is None:
            output_noise = torch.zeros(batch_size, horizon, self.output_dim)

        # Compute initial output with noisy measurements
        y0 = self.y0_from_x0(self.x)
        y = y0 + output_noise[:, 0:1, :]

        for t in range(horizon):
            y_traj.append(y) # Store output
            #noisy forward
            y = self.forward(u_ext[:, t:t+1, :])  + output_noise[:, t + 1:t + 2, :]

        y_traj = torch.cat(y_traj, dim=1)  # Shape: (batch_size, horizon, output_dim)

        return y_traj

    def __call__(self, x0, u_ext, output_noise):
        """

        Args:
            x0 (torch.Tensor): Initial state. Shape = (batch_size, 1, state_dim)
            u_ext (torch.Tensor): External input signal. Shape = (batch_size, horizon, input_dim)

        Returns:
            torch.Tensor: Trajectories of outputs (batch_size, horizon, output_dim) [y0, ..., y_T-1]
        """
        return self.run(x0, u_ext, output_noise)