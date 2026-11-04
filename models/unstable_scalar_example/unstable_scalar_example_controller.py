import torch
import torch.nn as nn
import torch.nn.functional as F

class NonLinearController(nn.Module):
    def __init__(self, input_k_dim, output_k_dim):
        super().__init__()
        self.input_k_dim = input_k_dim #=output_dim of sys
        self.output_k_dim = output_k_dim #=input_dim of sys

    @staticmethod
    def forward(y):
        """
        Args:
            y (torch.Tensor): plant's output (controller's input) at t. shape = (batch_size, 1, input_K_dim)

        Returns:
            torch.Tensor, torch.Tensor: Next control input at t. shape = (batch_size, 1, output_K_dim)
        """
        u = -y**2 - 1 + 0.5*y
        return u