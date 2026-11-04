"""
models/robot/robot_plant.py — True point-mass robot dynamics (ground truth).

Implements the planar robot system from Section 7.1 of the paper:

    x_{1,t+1} = x_{1,t} + Ts · x_{2,t}
    x_{2,t+1} = x_{2,t} + Ts · [u_t/m − C(x_{2,t})]
    y_t        = x_{1,t} + v_t,   v_t ~ N(0, 0.1·I)

where state x = [position (2D), velocity (2D)], input u is a 2D force,
and C(v) = b1·v + b2·‖v‖₂·v is the nonlinear drag (BOTH terms oppose motion,
so −C(v) is dissipative; a minus on the quadratic term would make it propulsive).

This class represents the TRUE system G — it is used only to generate
training/test data, not as the learned model. The identified model Ĝ
is a ContractiveREN + ICI structure in closed_loop_model.py.

Optional extensions (not used in the paper experiments):
  - `spatial_friction`: position-dependent friction field (sum of Gaussians).
  - `local_wind`: position-dependent wind forcing field.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RobotsSystem(torch.nn.Module):
    def __init__(self, m: float = 1.0, ts: float = 0.05,
                 b: float = 1, b2: float = 0.1,
                 n_agents: int = 1, state_dim_agent: int = 4, input_dim_agent: int = 2,
                 output_dim_agent: int = 4, linearize: bool = False, spatial_friction = False, local_wind = False,
                 spatial_centers = None, spatial_weights = None, spatial_sigmas = None, spatial_scale: float = 1.0):
        """
        Initializes the robot system model.

        Args:
            m (float): Mass of each agent (robot).
            ts (float): Discrete time step used for system updates.
            b (float): Linear drag coefficient (used in both linear and nonlinear models).
            b2 (float): Nonlinear drag coefficient (used only in nonlinear models).
            n_agents (int): Number of agents (robots) in the system.
            state_dim_agent (int): Number of state variables per agent. Default is 4 (position and velocity on both x and y axes).
            input_dim_agent (int): Number of control input variables per agent. Default is 2 (forces applied to the agent along x and y axes).
            output_dim_agent (int): Number of observable output variables per agent.
                                    Defines what part of the state is measurable. Default is 2 (positions along x and y axes only).
            linearize (bool): If True, uses a linearized model of the system.
                              Otherwise, a nonlinear model is used where friction depends on speed.
            spatial_friction (bool): If True, the drag C(v) is scaled by a position-dependent
                              factor (1 + spatial_scale * field(p)), where field(p) is a sum of
                              Gaussians centred at `spatial_centers`. This makes friction depend on
                              the region of the state space the robot is in (sticky patches where the
                              weight is positive, slippery patches where it is negative).
            spatial_centers (tensor-like or None): (n_centers, 2) patch centres in (x, y).
            spatial_weights (tensor-like or None): (n_centers,) patch strengths (>0 = more friction).
            spatial_sigmas  (tensor-like or None): (n_centers,) patch radii (Gaussian std).
            spatial_scale (float): global multiplier on the friction field.

        """
        super().__init__()
        self.m = m  # Mass of the vehicle
        self.ts = ts  # Sampling time
        self.b = b  # Drag coefficient 1
        self.b2 = b2  # Drag coefficient 2
        self.n_agents = n_agents
        self.state_dim_agent = state_dim_agent
        self.input_dim_agent = input_dim_agent
        self.output_dim_agent = output_dim_agent
        self.linearize = linearize
        self.spatial_friction = spatial_friction
        self.local_wind = local_wind

        self.state_dim = self.state_dim_agent * self.n_agents
        self.input_dim = self.input_dim_agent * self.n_agents
        self.output_dim = self.output_dim_agent * self.n_agents


        self.tanh_nonlinearity = False

        #shape of B is (state_dim, input_dim)
        Bi = torch.tensor([[0, 0],[0, 0],[1/m, 0], [0, 1/m]]) * self.ts
        B = torch.kron(torch.eye(self.n_agents), Bi)
        assert B.shape == (self.state_dim, self.input_dim)
        self.register_buffer('B', B)

        Ai = torch.eye(self.state_dim_agent)
        Ai[0, 2] = self.ts
        Ai[1, 3] = self.ts

        A = torch.kron(torch.eye(self.n_agents), Ai)

        assert A.shape == (self.state_dim, self.state_dim)
        self.register_buffer('A', A)

        # Initialize internal state to None by default
        self.register_buffer('x', None)

        if self.spatial_friction:
            # Region-dependent friction field: a sum of Gaussians in position.
            # Defaults give a single sticky patch at (5, 5); override via constructor args.
            def _as_buf(val, default):
                t = torch.as_tensor(default if val is None else val, dtype=torch.float32)
                return t
            centers = _as_buf(spatial_centers, [[5.0, 5.0]])   # (n_centers, 2) patch centres
            weights = _as_buf(spatial_weights, [12.0])         # (n_centers,) >0 stickier, <0 slippier
            sigmas  = _as_buf(spatial_sigmas,  [3.0])          # (n_centers,) patch radii

            # register them as buffers so they move to the right device/dtype with the module
            self.register_buffer('spatial_centers', centers)  # (n_centers, 2)
            self.register_buffer('spatial_weights', weights)  # (n_centers,)
            self.register_buffer('spatial_sigmas', sigmas)  # (n_centers,)

            # global multiplier on the spatial friction field
            self.spatial_scale = float(spatial_scale)
        if self.local_wind:
            # --- wind patch params: default single Gaussian pushing right ---
            # centers: (n_wind, 2); weights: scalar amplitude per center; sigmas: (n_wind,)
            self.register_buffer('wind_centers', torch.tensor([[5.0, 5.0], [-7.0, -7.0]]))  # example center(s)
            self.register_buffer('wind_weights', torch.tensor([3.0, 10]))  # positive pushes in direction
            self.register_buffer('wind_sigmas', torch.tensor([0.5, 3]))  # spread of wind patch(s)

            # wind direction per center (n_wind, 2) as unit vectors; default rightwards
            wind_dirs = torch.tensor([[1.0, 0.0]])  # rightwards
            wind_dirs = wind_dirs / torch.norm(wind_dirs, dim=1, keepdim=True)
            self.register_buffer('wind_dirs', wind_dirs)

            # optional global scale (force magnitude multiplier)
            self.wind_scale = 1.0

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

    def _state_to_output(self, x):
        """Map the full state to the measured output. When output_dim_agent ==
        state_dim_agent (default) the whole state is observed (identity). When
        output_dim_agent < state_dim_agent (e.g. position-only, =2), select the
        first output_dim_agent components of each agent's state."""
        if self.output_dim_agent == self.state_dim_agent:
            return x
        xr = x.view(*x.shape[:-1], self.n_agents, self.state_dim_agent)
        return xr[..., :self.output_dim_agent].reshape(*x.shape[:-1], self.output_dim)

    def y0_from_x0(self, x0):
        return self._state_to_output(x0)

    def drag_force(self, x):
        """
        Compute the drag force given the state including a position-dependent field
        built as a sum of Gaussians in (p_x, p_y).

        x: (batch_size, 1, state_dim)
        returns: (batch_size, 1, state_dim) same shape as before
        """
        batch_size, _, state_dim = x.shape
        x_reshaped = x.view(batch_size, 1, self.n_agents, self.state_dim_agent)
        # velocities q: shape (batch, 1, n_agents, 2)
        q = x_reshaped[..., 2:]
        q_norm = torch.norm(q, dim=-1, keepdim=True)  # (batch,1,n_agents,1)

        # --- nominal velocity drag C(v) ---
        if self.linearize:
            q_new = -self.ts / self.m * self.b * q
        elif self.tanh_nonlinearity:
            q_new = -self.ts / self.m * self.b * q - self.ts / self.m * self.b2 * torch.tanh(q)
        else:
            q_new = -self.ts / self.m * self.b * q - self.ts / self.m * self.b2 * q_norm * q

        if self.spatial_friction:
            # Region-dependent friction: scale the WHOLE drag C(v) by (1 + scale * field(p)),
            # where field(p) is a sum of Gaussians in position. The robot therefore experiences
            # stronger (or weaker) drag depending on which region of the state space it is in.
            p = x_reshaped[..., :2]                              # (batch,1,n_agents,2)
            centers = self.spatial_centers.view(1, 1, 1, -1, 2)  # (1,1,1,n_centers,2)
            diff = p.unsqueeze(-2) - centers                     # (batch,1,n_agents,n_centers,2)
            dist2 = (diff ** 2).sum(dim=-1)                      # (batch,1,n_agents,n_centers)
            sigmas = self.spatial_sigmas.view(1, 1, 1, -1)
            weights = self.spatial_weights.view(1, 1, 1, -1)
            field = (weights * torch.exp(-0.5 * dist2 / (sigmas ** 2))).sum(dim=-1, keepdim=True)
            scale = 1.0 + self.spatial_scale * field             # (batch,1,n_agents,1)
            q_new = scale * q_new                                # scales both b1 and b2 terms

        if self.local_wind:
            p = x_reshaped[..., :2]  # (batch,1,n_agents,2)

            # Evaluate Gaussian wind amplitude at each robot position
            # wind_centers: (n_wind,2) -> reshape for broadcasting
            centers = self.wind_centers.view(1, 1, 1, -1, 2)  # (1,1,1,n_wind,2)
            p_exp = p.unsqueeze(-2)  # (batch,1,n_agents,1,2)
            diff = p_exp - centers  # (batch,1,n_agents,n_wind,2)
            dist2 = (diff ** 2).sum(dim=-1)  # (batch,1,n_agents,n_wind)

            sigmas = self.wind_sigmas.view(1, 1, 1, -1)  # (1,1,1,n_wind)
            weights = self.wind_weights.view(1, 1, 1, -1)  # (1,1,1,n_wind)

            amplitudes = weights * torch.exp(-0.5 * dist2 / (sigmas ** 2))  # (batch,1,n_agents,n_wind)
            amp_sum = amplitudes.sum(dim=-1, keepdim=True)  # (batch,1,n_agents,1)

            # wind_dirs: (n_wind,2) -> here we assume all centers share same dir or we use average
            # simplest: take a single wind direction per center and compute vector sum:
            dirs = self.wind_dirs.view(1, 1, 1, -1, 2)  # (1,1,1,n_wind,2)
            wind_vecs_per_center = (amplitudes[..., None] * dirs).sum(dim=-2)  # (batch,1,n_agents,2)

            # apply global scale
            wind_vecs = wind_vecs_per_center * getattr(self, 'wind_scale', 1.0)  # (batch,1,n_agents,2)

            # convert to acceleration contribution for velocity update: (Ts / m) * wind_vecs
            wind_acc = (self.ts / self.m) * wind_vecs  # (batch,1,n_agents,2)
            # Then when computing q_new (velocity increment), add wind_acc:
            q_new = q_new + wind_acc


        p = torch.zeros_like(x_reshaped[..., :2])  # shape: (batch_size, 1, n_agents, 2)
        # Concatenate the unchanged p and updated q
        drag = torch.cat((p, q_new), dim=-1)  # shape: (batch_size, 1, n_agents, 4)

        # Reshape back to (batch_size, 1, state_dim)
        drag = drag.view(batch_size, 1, state_dim)

        return drag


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
        self.x = F.linear(self.x, self.A) + F.linear(u, self.B) + self.drag_force(self.x)
        y = self._state_to_output(self.x)  # output = measured part of the state (full state, or position only)

        return y

    def run(self, x0, u_ext, output_noise=None):
        """
        Simulates the open-loop system for a given initial condition and external signal.

        Args:
            x0 (torch.Tensor): Initial state.
            u_ext (torch.Tensor): External input signal. Shape = (batch_size, horizon, input_dim) [u0,...,u_T-1]
            output_noise: realization of output noise

        Returns:
            torch.Tensor: Trajectories of outputs (batch_size, horizon, output_dim) [y0, ..., y_T-1]
        """
        horizon = u_ext.shape[1]
        batch_size = u_ext.shape[0]

        self.reset(x0=x0, batch_size=batch_size)

        if output_noise is None:
            output_noise = torch.zeros(batch_size, horizon, self.output_dim, device=u_ext.device)

        # Compute initial output with noisy measurements
        y0 = self.y0_from_x0(self.x)
        y = y0 + output_noise[:, 0:1, :]  # First noise realization

        y_traj = torch.empty(batch_size, horizon, self.output_dim, device=u_ext.device, dtype=u_ext.dtype)
        for t in range(horizon):
            y_traj[:, t:t + 1, :] = y
            y = self.forward(u_ext[:, t:t + 1, :]) + output_noise[:, t + 1:t + 2, :]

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