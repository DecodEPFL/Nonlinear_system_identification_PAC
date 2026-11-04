import torch
import torch.nn as nn
import torch.nn.functional as F

class Proportional_Controller(nn.Module):
    def __init__(self, input_k_dim = 4, output_k_dim = 2, n_agents = 1, kp=None, y_target = None):
        super().__init__()
        self.input_k_dim = input_k_dim #=output_dim of sys
        self.output_k_dim = output_k_dim #=input_dim of sys
        self.n_agents = n_agents

        if y_target is None:
            # Step 1: Define target as a 1D tensor
            self.y_target = torch.zeros(input_k_dim)  # shape: (input_k_dim,)
        else:
            self.y_target = y_target

        if kp is None:
            self.kp = torch.kron(torch.eye(self.n_agents), torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float32))
        else:
            self.kp = kp

    def forward(self, y):
        """
        Args:
            y (torch.Tensor): plant's output (controller's input) at t. shape = (batch_size, 1, input_K_dim)

        Returns:
            torch.Tensor, torch.Tensor: Next control input at t. shape = (batch_size, 1, output_K_dim)
        """
        batch_size = y.shape[0]
        y_target = self.y_target.view(1, 1, self.input_k_dim).expand(batch_size, 1, self.input_k_dim)
        error = y_target - y
        u = F.linear(error, self.kp)
        return u