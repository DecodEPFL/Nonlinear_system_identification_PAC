"""
models/contractive_REN.py — Contractive Recurrent Equilibrium Network (REN).

Implements the operator Ŝ_θ from Section 3.2 of the paper, following:
    Revay, Wang & Manchester, "Recurrent Equilibrium Networks: Flexible
    Dynamic Models with Guaranteed Stability and Robustness", IEEE TAC 2023.

The REN provides a parametric family of strictly causal, ℓ₂-stable operators
(i.e., Ŝ ∈ L^SC_p for all θ) by construction. This makes it suitable as the
trainable operator in the ICI framework without requiring explicit stability
constraints during optimization.

Stability mechanism:
    The trainable parameters {X, Y} define a free matrix from which the
    dependent matrices {F, B1, E, Λ, D11, C1} are derived via a positive-definite
    construction (H = Xᵀ X + εI, split into blocks). This parameterization
    guarantees that E is invertible and that the resulting state transition
    satisfies a contraction condition with rate ≥ contraction_rate_lb.

For SVGD training, the REN is operated in 'SVGD' mode: its parameters are
NOT stored as nn.Parameters (they would conflict with the particle-based
optimizer). Instead they are stored as buffers and overwritten transiently
by `set_parameters_as_vector(θ)` for each particle evaluation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import OrderedDict


class ContractiveREN(nn.Module):
    """
    Acyclic contractive recurrent equilibrium network, following the paper:
    "Recurrent equilibrium networks: Flexible dynamic models with guaranteed
    stability and robustness, Revay M et al. ."

    The mathematical model of RENs relies on an implicit layer embedded in a recurrent layer.
    The model is described as,

                    [  E . x_t+1 ]  =  [ F    B_1  B_2   ]   [  x_t ]   +   [  b_x ]
                    [  Λ . v_t   ]  =  [ C_1  D_11  D_12 ]   [  w_t ]   +   [  b_w ]
                    [  y_t       ]  =  [ C_2  D_21  D_22 ]   [  u_t ]   +   [  b_u ]

    where E is an invertible matrix and Λ is a positive-definite diagonal matrix. The model parameters
    are then {E, Λ , F, B_i, C_i, D_ij, b} which form a convex set according to the paper.

    NOTE: REN has input "u", output "y", and internal state "x". When used in closed-loop,
          the REN input "u" would be the noise reconstruction ("w") and the REN output ("y")
          would be the input to the plant. The internal state of the REN ("x") should not be mistaken
          with the internal state of the plant.
    """

    def __init__(
        self, input_dim: int, output_dim: int, state_dim: int,
        dim_nl: int, initialization_std: float = 0.5, pos_def_tol: float = 0.001, contraction_rate_lb: float = 1.0, train_method = 'empirical'
    ):
        """
        Args:
            input_dim (int): Input (u) dimension.
            output_dim (int): Output (y) dimension.
            state_dim (int): Internal state (x) dimension. This state evolves with contraction properties.
            dim_nl (int): Dimension of the input ("v") and ouput ("w") of the nonlinear static block.
            initialization_std (float, optional): Weight initialization. Set to 0.1 by default.
            epsilon (float, optional): Positive and negligible scalar to force positive definite matrices.
            contraction_rate_lb (float, optional): Lower bound on the contraction rate. Defaults to 1.
        """
        super().__init__()

        self.train_method = train_method
        # set dimensions
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.state_dim = state_dim
        self.dim_nl = dim_nl

        # set functionalities
        self.contraction_rate_lb = contraction_rate_lb

        # auxiliary elements
        self.epsilon = pos_def_tol

        # define matrices shapes
        # auxiliary matrices
        self.X_shape = (2 * self.state_dim + self.dim_nl, 2 * self.state_dim + self.dim_nl)
        self.Y_shape = (self.state_dim, self.state_dim)
        # nn state dynamics
        self.B2_shape = (self.state_dim, self.input_dim)
        # nn output
        self.C2_shape = (self.output_dim, self.state_dim)
        self.D21_shape = (self.output_dim, self.dim_nl)
        self.D22_shape = (self.output_dim, self.input_dim)
        # v signal
        self.D12_shape = (self.dim_nl, self.input_dim)

        # define trainable params
        self.training_param_names = ['X', 'Y', 'B2', 'C2', 'D21', 'D22', 'D12']
        self._init_trainable_params(initialization_std)

        self.num_params = sum([getattr(self, p_name).nelement() for p_name in self.training_param_names])

        # mask
        self.register_buffer('eye_mask_H', torch.eye(2 * self.state_dim + self.dim_nl))
        self.register_buffer('eye_mask_w', torch.eye(self.dim_nl))

        # Initialize internal state to None by default
        self.register_buffer('x', None)

        self.num_params = sum([getattr(self, p_name).nelement() for p_name in self.training_param_names])

        # # initialize internal state
        # if internal_state_init is None:
        #     if y_init is None:
        #         self.x = torch.zeros(1, 1, self.state_dim)
        #     else:
        #         y_init = y_init.reshape(1, -1)
        #         self.x = torch.linalg.lstsq(self.C2, y_init.to(self.C2.device).squeeze(1).T)[0].T
        # else:
        #     assert isinstance(internal_state_init, torch.Tensor)
        #     self.x = internal_state_init.reshape(1, 1, self.state_dim)
        # self.register_buffer('x_init', self.x.detach().clone())
        # self.register_buffer('y_init', F.linear(self.x_init, self.C2))

    def _update_model_param(self):
        """
        Update non-trainable matrices according to the REN formulation to preserve contraction.
        """
        # dependent params
        H = torch.matmul(self.X.T, self.X) + self.epsilon * self.eye_mask_H
        h1, h2, h3 = torch.split(H, [self.state_dim, self.dim_nl, self.state_dim], dim=0)
        H11, H12, H13 = torch.split(h1, [self.state_dim, self.dim_nl, self.state_dim], dim=1)
        H21, H22, _ = torch.split(h2, [self.state_dim, self.dim_nl, self.state_dim], dim=1)
        H31, H32, H33 = torch.split(h3, [self.state_dim, self.dim_nl, self.state_dim], dim=1)
        P = H33

        # nn state dynamics
        self.F = H31
        self.B1 = H32

        # nn output
        self.E = 0.5 * (H11 + self.contraction_rate_lb * P + self.Y - self.Y.T)
        self.E_inv = self.E.inverse()

        # v signal for strictly acyclic REN
        self.Lambda = 0.5 * torch.diag(H22)
        self.D11 = -torch.tril(H22, diagonal=-1)
        self.C1 = -H21

    def forward(self, u_in):
        """
        Forward pass of REN.

        Args:
            u_in (torch.Tensor): Input with the size of (batch_size, 1, self.input_dim).

        Return:
            y_out (torch.Tensor): Output with (batch_size, 1, self.output_dim).
        """
        # update non-trainable model params
        self._update_model_param()

        batch_size = u_in.shape[0]

        w = torch.zeros(batch_size, 1, self.dim_nl, device=u_in.device)

        # update each row of w using Eq. (8) with a lower triangular D11
        for i in range(self.dim_nl):
            #  v is element i of v with dim (batch_size, 1)
            v = F.linear(self.x, self.C1[i, :]) + F.linear(w, self.D11[i, :]) + F.linear(u_in, self.D12[i,:])
            w = w + (self.eye_mask_w[i, :] * torch.tanh(v / self.Lambda[i])).reshape(batch_size, 1, self.dim_nl)

        # compute next state using Eq. 18
        self.x = F.linear(F.linear(self.x, self.F) + F.linear(w, self.B1) + F.linear(u_in, self.B2), self.E_inv)

        # compute output
        y_out = F.linear(self.x, self.C2) + F.linear(w, self.D21) + F.linear(u_in, self.D22)
        return y_out

    def compute_x0_to_match_sys_output(self, x0_sys):
        # If x0_sys is the full state but only part of it is observed (output_dim <
        # state dim, e.g. position-only output), match the initial OUTPUT, not the
        # full state: use the first output_dim components. No-op when output == state.
        if x0_sys.shape[-1] > self.output_dim:
            x0_sys = x0_sys[..., :self.output_dim]
        # lstsq is not supported on MPS — compute on CPU and move result back
        dev = self.C2.device
        x0 = torch.linalg.lstsq(
            self.C2.cpu(), x0_sys.cpu().squeeze(1).T
        )[0].T.unsqueeze(1).to(dev)
        return x0

    def reset(self, x0_sys=None, batch_size=1):
        """
        Reset the internal state.

        Args:
            x0_sys (torch.Tensor, optional): Initial state of the real plant, shape = (batch_size, 1, state_dim).
            batch_size (int): Batch size for initialization.
        """

        sys_state_dim = x0_sys.shape[-1]

        if x0_sys is None:
            x0_sys = torch.zeros(1, 1, sys_state_dim)  # Default to zeros
        else:
            if x0_sys.shape == (batch_size, 1, sys_state_dim):
                x0_sys = x0_sys
            elif x0_sys.shape == (1, 1, sys_state_dim):
                x0_sys = x0_sys.expand(batch_size, 1, sys_state_dim)
            elif x0_sys.shape == torch.Size([sys_state_dim]):
                x0_sys = x0_sys.view(1, 1, -1).expand(batch_size, 1, sys_state_dim)
            #x0_sys = x0_sys.view(-1, 1, sys_state_dim)  # Ensure shape (batch_size, 1, state_dim)
            #x0_sys = x0_sys.expand(batch_size, -1, -1)  # Expand if needed
            # x0_sys = x0_sys.view(-1, 1, sys_state_dim)  # Ensure shape (batch_size, 1, sys_state_dim)
            # if x0_sys.shape[0] == 1:  # If it's a single sample, expand it for batch processing
            #     x0_sys = x0_sys.expand(batch_size, 1, sys_state_dim)
        x0 = self.compute_x0_to_match_sys_output(x0_sys)
        self.x = x0

    def y0_from_x0(self, x0):
        y0 = F.linear(x0, self.C2)
        return y0


    def _step(self, u_in):
        """Single REN step without recomputing model params (used inside run())."""
        batch_size = u_in.shape[0]
        w = torch.zeros(batch_size, 1, self.dim_nl, device=u_in.device)
        for i in range(self.dim_nl):
            v = F.linear(self.x, self.C1[i, :]) + F.linear(w, self.D11[i, :]) + F.linear(u_in, self.D12[i, :])
            w = w + (self.eye_mask_w[i, :] * torch.tanh(v / self.Lambda[i])).reshape(batch_size, 1, self.dim_nl)
        self.x = F.linear(F.linear(self.x, self.F) + F.linear(w, self.B1) + F.linear(u_in, self.B2), self.E_inv)
        return F.linear(self.x, self.C2) + F.linear(w, self.D21) + F.linear(u_in, self.D22)

    def run(self, x0_sys, u_in):
        """
        Runs the forward pass of REN for a whole input sequence of length horizon.

        Args:
            x0_sys: initial condition of the real plant
            u_in (torch.Tensor): Input with the size of (batch_size, horizon, self.input_dim).

        Return:
            y_out (torch.Tensor): Output with (batch_size, horizon, self.output_dim).
        """
        horizon = u_in.shape[1]
        batch_size = u_in.shape[0]

        self.reset(x0_sys=x0_sys, batch_size=batch_size)
        # compute model params once for the full sequence (E.inverse() is the bottleneck)
        self._update_model_param()

        y = self.y0_from_x0(self.x)
        y_traj = torch.empty(batch_size, horizon, self.output_dim, device=u_in.device, dtype=u_in.dtype)
        for t in range(horizon):
            y_traj[:, t:t + 1, :] = y
            y = self._step(u_in[:, t:t + 1, :])

        return y_traj

    # init trainable params
    def _init_trainable_params(self, initialization_std):
        for training_param_name in self.training_param_names:  # name of one of the training params, e.g., X
            # read the defined shapes of the selected training param, e.g., X_shape
            shape = getattr(self, training_param_name + '_shape')
            # define the selected param (e.g., self.X) as nn.Parameter
            param_val = torch.randn(*shape) * initialization_std
            if self.train_method=='empirical':
                # register as parameter
                setattr(self, training_param_name, nn.Parameter(param_val))
            else:
                # register as buffer
                self.register_buffer(training_param_name, param_val)

    # setters and getters
    def get_parameter_shapes(self):
        param_dict = OrderedDict(
            (name, getattr(self, name).shape) for name in self.training_param_names
        )
        return param_dict

    def get_named_parameters(self):
        param_dict = OrderedDict(
            (name, getattr(self, name)) for name in self.training_param_names
        )
        return param_dict

    def set_parameter(self, name, value, _update=True):
        param_shape = getattr(self, name+'_shape')
        if torch.empty(param_shape).nelement()==value.nelement():
            value = value.reshape(param_shape)
        else:
            value = value.reshape(value.shape[0], *param_shape)
        if self.train_method=='empirical':
            value = torch.nn.Parameter(value)
        setattr(self, name, value)
        if _update:
            self._update_model_param()

    def set_parameters(self, param_dict):
        for name, value in param_dict.items():
            self.set_parameter(name, value, _update=False)
        self._update_model_param()

    def set_parameters_as_vector(self, value):
        # flatten vec if not batched
        if value.nelement()==self.num_params:
            value = value.flatten()
        idx = 0
        for name, shape in self.get_parameter_shapes().items():
            if len(shape) == 1:
                dim = shape
            else:
                dim = shape[-1]*shape[-2]
            idx_next = idx + dim
            if value.ndim == 1:
                value_tmp = value[idx:idx_next]
            elif value.ndim == 2:
                value_tmp = value[:, idx:idx_next]
            elif value.ndim == 3:
                value_tmp = value[:, :, idx:idx_next]
            else:
                raise AssertionError
            # set without triggering _update_model_param on each param
            if self.train_method in ['SVGD', 'normflow']:
                self.set_parameter(name, value_tmp, _update=False)
            elif self.train_method=='empirical':
                with torch.no_grad():
                    self.set_parameter(name, value_tmp, _update=False)
            idx = idx_next
        assert idx_next == value.shape[-1]
        # single update after all params are assigned (was 7 calls, now 1)
        self._update_model_param()

    def __call__(self, x0_sys, u_in):
        return self.run(x0_sys, u_in)