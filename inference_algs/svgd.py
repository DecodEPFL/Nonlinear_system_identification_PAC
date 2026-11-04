"""
inference_algs/svgd.py — Stein Variational Gradient Descent (SVGD).

Implements the SVGD algorithm from:
    Liu & Wang, "Stein Variational Gradient Descent: A General Purpose
    Bayesian Inference Algorithm", NeurIPS 2016.

SVGD represents a target distribution p(θ) as a set of k particles
{φ₁,...,φₖ} and iteratively transports them to approximate p by applying
a kernelized steepest descent in the space of probability distributions.

The transport direction (SVGD gradient) for each particle φ_i is:
    φ(φ_i) = (1/k) Σ_j [ K(φ_j, φ_i)·∇_{φ_j} log p(φ_j)   ← consensus
                         + ∇_{φ_j} K(φ_j, φ_i) ]              ← repulsion

  - The consensus term pulls each particle toward high-probability regions,
    weighted by its similarity (kernel value) to all other particles.
  - The repulsion term pushes particles apart to maintain diversity,
    preventing collapse to a single MAP point.

In this codebase, p is the Gibbs posterior (GibbsPosterior in distributions.py)
and the particles are flat vectors of REN parameters θ ∈ ℝ^dθ.
"""
import math, torch


class SVGD:
    """
    SVGD driver. Holds a reference to the target distribution and kernel,
    and exposes a single `step()` method that updates particles in-place.
    """
    def __init__(self, target, kernel, optimizer):
        """
        Args:
            target: unnormalized target distribution — must implement log_prob(params, data).
            kernel: a callable K(X, Y) → (N, N) kernel matrix (RBF_Kernel or IMQSteinKernel).
            optimizer: a torch.optim optimizer whose parameter group is the particle tensor.
        """
        self.target = target
        self.K = kernel
        self.optim = optimizer

    def phi(self, particles, data):
        """
        Compute the SVGD transport direction for all particles.

        Args:
            particles: (k, dθ) tensor with requires_grad=True.
            data: batch from the dataloader passed to target.log_prob.

        Returns:
            (k, dθ) tensor — the SVGD gradient (positive = ascent direction).

        Implementation notes:
          - K_XY is computed with particles.detach() in the second argument so
            that the kernel gradient dX_K only flows through the first argument.
          - log_prob is accumulated in a Python loop (one forward pass per
            particle). The resulting scalar has a grad_fn connected to particles,
            so autograd gives d(Σ log_prob_i)/d(particles) = row-wise gradients.
        """
        # kernel matrix K ∈ ℝ^{k×k} and its gradient w.r.t. the first argument
        K_XY = self.K(particles, particles.detach())
        # repulsive force: -∂/∂X sum K(X,Y)
        dX_K_XY = - torch.autograd.grad(K_XY.sum(), particles)[0]

        # compute sum of log posteriors; loop keeps each particle's graph separate
        num_particles = particles.shape[0]
        for particle_num in range(num_particles):
            log_prob_particle = self.target.log_prob(
                particles[particle_num, :], data
            )
            if particle_num == 0:
                log_prob_particles = log_prob_particle
            else:
                log_prob_particles += log_prob_particle
        # store detached scalar for logging in the training loop
        self.log_prob_particles = log_prob_particles.detach()

        # ∂(Σ_i log p(φ_i))/∂particles  — shape (k, dθ)
        # row i = ∂ log p(φ_i)/∂φ_i;  other rows are zero (each term only depends on its own row)
        dX_log_prob_particles = torch.autograd.grad(
            log_prob_particles, particles
        )[0]

        # SVGD direction: (K · ∇log p + ∇K) / k
        res = (K_XY.detach().matmul(dX_log_prob_particles) + dX_K_XY) / particles.size(0)
        return res

    def step(self, particles, data):
        """
        Perform one SVGD update step: compute phi, set as negative gradient,
        and call the optimizer.

        Note: grad is assigned directly rather than backpropagating a scalar
        loss, because SVGD's update direction is not the gradient of any
        single objective — it is a functional gradient in Stein space.
        """
        self.optim.zero_grad()
        # negative because Adam minimizes, but SVGD phi points in the ascent direction
        particles.grad = -self.phi(particles, data)
        self.optim.step()


class RBF_Kernel(torch.nn.Module):
    """
    Radial Basis Function (Gaussian) kernel:
        K(x, y) = exp(-‖x - y‖² / (2h))

    Bandwidth h is set by the median heuristic (if not fixed):
        h = median(‖φ_i - φ_j‖²) / (2 log(k+1))
    This adapts the kernel width to the current particle spread,
    preventing the kernel from becoming too narrow (no repulsion) or
    too wide (too much repulsion, slow convergence).
    """

    def __init__(self, bandwidth=None):
        """
        Args:
            bandwidth: fixed bandwidth h. If None, median heuristic is used each step.
        """
        super().__init__()
        self.bandwidth = bandwidth

    def _bandwidth(self, norm_sq):
        if self.bandwidth is None:
            n = norm_sq.shape[0]
            # median heuristic: h = median(‖x-y‖²) / (2 log(n+1))
            h = norm_sq.detach().median() / (2 * math.log(n + 1))
            return h.sqrt().item()
        else:
            return self.bandwidth

    def forward(self, X, Y):
        dnorm2 = norm_sq(X, Y)
        bandwidth = self._bandwidth(dnorm2)
        gamma = 1.0 / (1e-8 + 2 * bandwidth ** 2)
        K_XY = (-gamma * dnorm2).exp()
        return K_XY


class IMQSteinKernel(torch.nn.Module):
    """
    Inverse Multi-Quadratic (IMQ) kernel:
        K(x, y) = (α + ‖x - y‖² / h)^β,  α > 0, β < 0

    Heavier tails than RBF — particles farther apart still exert non-negligible
    repulsion, which helps prevent mode collapse in high-dimensional spaces
    (Gorham & Mackey 2017 recommend IMQ for Stein discrepancy).

    Per-dimension bandwidth h_d is set by the median of pairwise squared
    differences along each dimension, divided by log(k+1).
    """

    def __init__(self, alpha=0.5, beta=-0.5, bandwidth=None):
        """
        Args:
            alpha: stability constant (> 0). Prevents division by zero when ‖x-y‖=0.
            beta:  exponent (< 0). Controls tail heaviness.
            bandwidth: per-dimension bandwidth. If None, median heuristic is used.
        """
        super(IMQSteinKernel, self).__init__()
        assert alpha > 0.0, "alpha must be positive."
        assert beta < 0.0, "beta must be negative."
        self.alpha = alpha
        self.beta = beta
        self.bandwidth = bandwidth

    def _bandwidth(self, norm_sq):
        """Per-dimension median bandwidth: h_d = median_ij(φ_id - φ_jd)² / log(k+1)."""
        if self.bandwidth is None:
            num_particles = norm_sq.size(0)
            index = torch.arange(num_particles)
            # select off-diagonal elements (upper triangle)
            norm_sq = norm_sq[index > index.unsqueeze(-1), ...]
            median = norm_sq.median(dim=0)[0]
            assert median.shape == norm_sq.shape[-1:]
            return median / math.log(num_particles + 1)
        else:
            return self.bandwidth

    def forward(self, X, Y):
        norm_sq = (X.unsqueeze(0) - Y.unsqueeze(1))**2  # (N, N, D)
        assert norm_sq.dim() == 3
        bandwidth = self._bandwidth(norm_sq)             # (D,)
        base_term = self.alpha + torch.sum(norm_sq / bandwidth, dim=-1)  # (N, N)
        log_kernel = self.beta * torch.log(base_term)
        return log_kernel.exp()


# --- helpers ---

def norm_sq(X, Y):
    """Squared Euclidean pairwise distances between rows of X and Y. Shape: (N, M)."""
    return torch.cdist(X, Y, p=2.0) ** 2
