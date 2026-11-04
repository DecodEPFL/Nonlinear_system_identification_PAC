"""
inference_algs/distributions.py — Gibbs posterior and supporting distributions.

Defines the unnormalized target distribution that SVGD approximates.

The Gibbs posterior (Corollary 2 / Eq. 20 in the paper) is:
    Q*(θ) ∝ P(θ) · exp(-λ · L̂(θ, S))

where:
  P(θ)        — prior: product of independent Gaussians over REN parameters
                 (flat prior: zero mean, or informative prior: ERM-trained weights as mean)
  λ           — Gibbs temperature = sqrt(8N·log(1/δ)) / C  (Proposition 2)
  L̂(θ, S)    — bounded empirical loss over the training dataset

In log space (used by SVGD):
    log Q*(θ) ∝ log P(θ) − λ · L̂(θ, S)
              = log_prior(θ) − λ · loss(model(θ), y)

The prior P is a CatDist — a product of independent per-parameter distributions
concatenated into a single joint distribution over the full θ ∈ ℝ^dθ.
"""
import torch, sys, os
from collections import OrderedDict
from torch.distributions import Normal, Uniform, Independent
from torch.distributions import Distribution
from collections.abc import Iterable
from utils import plot_functions as pf


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, BASE_DIR)

from utils.config import device
from utils.assistive_functions import to_tensor, WrapLogger

class GibbsPosterior():
    """
    Unnormalized Gibbs posterior Q*(θ) ∝ P(θ)·exp(-λ·L̂(θ, S)).

    Exposes `log_prob(params, data)` which SVGD queries to compute the
    transport direction. The model's weights are set transiently from the
    particle vector before each forward pass — they are NOT stored as
    nn.Parameters, so no PyTorch autograd graph is created through the
    model's parameter buffer.
    """

    def __init__(
        self, loss_fn, lambda_, prior_dict,
        model,
        logger=None
    ):
        """
        Args:
            loss_fn:     bounded loss ℓ̃(θ, z) — maps (y_hat, y) to a scalar in [0, C).
            lambda_:     Gibbs temperature λ* = sqrt(8N·log(1/δ)) / C (Proposition 2).
            prior_dict:  dict specifying the prior type and per-parameter loc/scale.
                         Keys: 'type' ('Gaussian'), '{name}_loc', '{name}_scale'.
            model:       ContractiveREN instance — its parameters are set transiently
                         from the particle vector during each log_prob evaluation.
            logger:      optional Python logger.
        """
        self.lambda_ = to_tensor(lambda_)
        self.loss_fn = loss_fn
        self.logger = WrapLogger(logger)

        # The REN whose weights are temporarily overwritten by each particle during training.
        self.model = model

        # Build the joint prior P(θ) over all REN parameters.
        self._set_prior(prior_dict)


    def _log_prob_likelihood(self, params, train_data):
        """
        Compute the bounded loss L̂(θ, batch) for the given parameter vector(s).

        Implements the indirect ICI loss: the model Ŝ_θ receives the excitation
        signal r (u_ext_data) as input, not the closed-loop input u (Eq. 16).

        Args:
            params:     (1, dθ) or (L, dθ) — one or more parameter vectors.
            train_data: batch tuple (u_ext, u, y, x0, y_OL, v).

        Returns:
            Scalar (L=1) or (L,) tensor of bounded losses with grad_fn.
        """
        u_ext_data, _, y_data, x0, _, _ = train_data
        if params.ndim==1:
            params = params.reshape(1, -1)
        elif params.ndim==2 and params.shape[0]>1:
            # expand data along particle dimension for potential batched forward pass
            u_ext_data = u_ext_data.unsqueeze(1).expand(-1, params.shape[0], -1, -1)
            y_data = y_data.unsqueeze(1).expand(-1, params.shape[0], -1, -1)

        # inject particle weights into the REN (transient — no permanent state change)
        self.model.set_parameters_as_vector(params)

        y_hat = self.model(x0, u_ext_data)
        loss = self.loss_fn(y_hat, y_data)

        return loss

    def log_prob(self, params, train_data):
        """
        Unnormalized log posterior: log Q*(θ) ∝ log P(θ) − λ · L̂(θ, data).

        Args:
            params: (dθ,) or (L, dθ) — particle(s). Must have grad_fn for SVGD.

        Returns:
            Scalar or (L,) tensor — higher = more posterior mass.

        Note: to debug without the prior (MAP-only), return -lpl instead.
        """
        if len(params.shape)==1:
            params = params.reshape(1, -1)
        L = params.shape[0]
        lpl = self._log_prob_likelihood(params, train_data)
        lpl = lpl.reshape(L)
        lpp = self._log_prob_prior(params)
        lpp = lpp.reshape(L)
        # Gibbs posterior: prior pulls θ toward P, likelihood pulls θ toward low loss
        #return -lpl  # debug: disable prior
        return lpp - self.lambda_ * lpl

    def sample_params_from_prior(self, shape):
        # shape is torch.Size()
        return self.prior.sample(shape)

    def _log_prob_prior(self, params):
        return self.prior.log_prob(params)

    def _param_dist(self, name, dist):
        assert type(name) == str
        assert isinstance(dist, torch.distributions.Distribution)
        if isinstance(dist.base_dist, Normal):
            dist.base_dist.loc = dist.base_dist.loc.to(device)
            dist.base_dist.scale = dist.base_dist.scale.to(device)
        elif isinstance(dist.base_dist, Uniform):
            dist.base_dist.low = dist.base_dist.low.to(device)
            dist.base_dist.high = dist.base_dist.high.to(device)
        if name in list(self._param_dists.keys()):
            self.logger.info('[WARNING] name ' + name + 'was already in param dists')
        # assert name not in list(self._param_dists.keys())
        assert hasattr(dist, 'rsample')
        self._param_dists[name] = dist

        return dist

    def parameter_shapes(self):
        param_shapes_dict = OrderedDict()
        for name, dist in self._param_dists.items():
            param_shapes_dict[name] = dist.event_shape
        return param_shapes_dict

    def get_model(self, params):
        model = self.model
        model.set_parameters_as_vector(params)
        return model

    def _set_prior(self, prior_dict):
        self._params = OrderedDict()
        self._param_dists = OrderedDict()
        # ------- set prior -------
        # set prior for REN model
        for name, shape in self.model.get_parameter_shapes().items():
            nelement = torch.empty(*shape).nelement()   # number of total elements in the tensor
            # Gaussian prior
            if prior_dict['type'] == 'Gaussian':
                if not (name+'_loc' in prior_dict.keys() or name+'_scale' in prior_dict.keys()):
                    self.logger.info('[WARNING]: prior for ' + name + ' was not provided. Replaced by default.')
                # prepare loc
                loc_val = prior_dict.get(name+'_loc', 0)    # default value is 0
                if isinstance(loc_val, Iterable):
                    loc_val = loc_val.flatten().to(device)
                else:
                    loc_val = loc_val*torch.ones(nelement, device=device)
                # prepare scale
                scale_val = prior_dict.get(name+'_scale', 1)    # default value is 1
                if isinstance(scale_val, Iterable):
                    scale_val = scale_val.flatten().to(device)
                else:
                    scale_val = scale_val*torch.ones(nelement, device=device)
                # define distribution
                dist = Normal(loc=loc_val, scale=scale_val)
            # Uniform prior
            elif prior_dict['type'] == 'Uniform':
                raise NotImplementedError
            else:
                raise NotImplementedError

            # set dist
            self._param_dist(name, Independent(dist, 1))
        for param_name_model, param_name_prior in zip(self.model.get_named_parameters().keys(),
                                                     self._param_dists.keys()):
            assert param_name_model == param_name_prior, param_name_model + 'in controller did not match ' + param_name_prior + ' in prior'
        self.prior = CatDist(self._param_dists.values())

# -------------------------
# -------------------------


# -------------------------
# -------------------------

class CatDist(Distribution):

    def __init__(self, dists, reduce_event_dim=True):
        assert all([len(dist.event_shape) == 1 for dist in dists])
        assert all([len(dist.batch_shape) == 0 for dist in dists])
        self.reduce_event_dim = reduce_event_dim
        self.dists = dists
        self._event_shape = torch.Size((sum([dist.event_shape[0] for dist in self.dists]),))

    def sample(self, sample_shape=torch.Size()):
        return self._sample(sample_shape, sample_fn='sample')

    def rsample(self, sample_shape=torch.Size()):
        return self._sample(sample_shape, sample_fn='rsample')

    def log_prob(self, value):
        idx = 0
        log_probs = []
        for dist in self.dists:
            n = dist.event_shape[0]
            if value.ndim == 1:
                val = value[idx:idx+n]
            elif value.ndim == 2:
                val = value[:, idx:idx + n]
            elif value.ndim == 3:
                val = value[:, :, idx:idx + n]
            else:
                raise NotImplementedError('Can only handle values up to 3 dimensions')
            log_probs.append(dist.log_prob(val))
            idx += n

        for i in range(len(log_probs)):
            if log_probs[i].ndim == 0:
                log_probs[i] = log_probs[i].reshape((1,))

        if self.reduce_event_dim:
            return torch.sum(torch.stack(log_probs, dim=0), dim=0)
        return torch.stack(log_probs, dim=0)

    def mean(self):
        means = []
        for dist in self.dists:
            means.append(dist.mean.flatten())
        return torch.cat(means, dim=0)

    def stddev(self):
        stddevs = []
        for dist in self.dists:
            stddevs.append(dist.stddev.flatten())
        return torch.cat(stddevs, dim=0)

    def _sample(self, sample_shape, sample_fn='sample'):
        return torch.cat([getattr(d, sample_fn)(sample_shape).to(device) for d in self.dists], dim=-1)


class BlockwiseDist(Distribution):
    def __init__(self, priors):
        assert isinstance(priors, list)
        for prior in priors:
            assert isinstance(prior, Distribution)
        self.priors = priors
        self.num_priors = len(priors)

    def sample(self):
        return torch.stack([p.sample() for p in self.priors])
