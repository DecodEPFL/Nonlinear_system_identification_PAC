"""
models/svgd_model.py — PAC-Bayes training manager via SVGD.

Implements the `SVGDCont` class, which wraps a `GibbsPosterior` and a particle
ensemble to perform PAC-Bayes posterior approximation via Stein Variational
Gradient Descent (SVGD, Liu & Wang 2016).

Training loop (`fit`):
  - Maintains k particles {φ₁,...,φₖ}, each a flat θ ∈ ℝᵈ vector of REN parameters.
  - Each epoch iterates over mini-batches:
      1. Injects each particle into the REN via `set_parameters_as_vector`.
      2. Evaluates the Gibbs log-posterior gradient ∇_φ log Q*(φ).
      3. Computes the SVGD direction: consensus (pull toward high-density) +
         repulsion (push particles apart via kernel gradient).
      4. Updates all particles simultaneously via Adam (gradient = −SVGD direction).
  - Validation loss is computed every `log_period` epochs; best particles are
    checkpointed if `return_best=True`.

After training:
  - `self.particles` holds the final (or best) particle tensor.
  - Call `posterior.get_model(particles[i])` to extract a single model for inference.
  - The ensemble approximates the optimal Gibbs posterior Q* ∝ P(θ)·exp(−λ·L̂(θ,S))
    (Proposition 2 of the paper), which minimizes the PAC-Bayes bound (Theorem 2).
"""
import torch, time, os
import matplotlib.pyplot as plt

from inference_algs.svgd import SVGD, RBF_Kernel, IMQSteinKernel


class SVGDCont():
    def __init__(
            self, gibbs_posterior, num_particles, logger,
            optimizer, lr, lr_decay=None,
            initial_particles=None, kernel='RBF', bandwidth=None
    ):
        """
        Initializes the SVGDController.

        Args:
            gibbs_posterior: The Gibbs posterior object. Must expose:
                - sample_params_from_prior(shape=(num_particles,)) -> torch.Tensor
                - get_model(particle) -> callable model(x0, u_ext) -> y_hat
                - loss_fn(y_hat, y) -> scalar loss (used if eval loss_fn is None)
            num_particles: Number of particles (ensemble size).
            logger: Logger with .info(...) method.
            optimizer: String identifier for optimizer ('Adam' or 'SGD').
            lr: Learning rate for the optimizer.
            lr_decay: (Unused here) Placeholder for learning rate schedules.
            initial_particles: Optional tensor to initialize particles.
                If None, will sample from prior defined in the posterior.
            kernel: 'RBF' or 'IMQ' — which SVGD kernel to use.
            bandwidth: Kernel bandwidth; None/-1 may trigger heuristic inside kernel.
        """
        # --- init bookkeeping ---
        self.logger = logger
        self.posterior = gibbs_posterior
        self.num_particles = num_particles

        self.best_particles = None  # snapshot of best-performing particles (by val)
        self.fitted = False  # training-done flag
        self.unknown_err = False  # external flag checked during training loop

        # --- initialize the particle tensor ---
        if initial_particles is not None:
            # user-provided initial particles
            assert initial_particles.shape[0] == self.num_particles
            initial_sampled_particles = initial_particles.float()
            self.logger.info('[INFO] initialized particles with given value.')
        else:
            # sample from prior defined by the posterior object
            initial_sampled_particles = self.posterior.sample_params_from_prior(shape=(self.num_particles,))
            self.logger.info('[INFO] initialized particles by sampling from the prior.')

        self.initial_particles = initial_sampled_particles
        self.particles = self.initial_particles.detach().clone()
        self.particles.requires_grad = True  # SVGD updates require gradients

        # --- optimizer over the particle tensor itself ---
        self._setup_optimizer(optimizer, lr, lr_decay)

        # --- choose SVGD kernel and bind SVGD driver ---
        if kernel == 'RBF':
            kernel = RBF_Kernel(bandwidth=bandwidth)
        elif kernel == 'IMQ':
            kernel = IMQSteinKernel(bandwidth=bandwidth)
        else:
            raise NotImplementedError

        # SVGD object needs posterior, kernel, and the torch optimizer to step particles
        self.svgd = SVGD(self.posterior, kernel, optimizer=self.optimizer)

    def sample_particle(self, generator=None):
        """Draw a uniform-random particle from the ensemble — Q ≈ Uniform({φ_1,…,φ_K}).

        This is the canonical 'deploy a sample from Q' draw for which Theorem 2.7 holds verbatim.
        The bound on this single sample's true risk J(θ, D) holds w.p. 1-δ over (S, θ ~ Q).

        Returns:
            (particle_tensor, index): the parameter vector and its position in self.particles.
        """
        K = self.num_particles
        if generator is None:
            idx = int(torch.randint(0, K, (1,)).item())
        else:
            idx = int(torch.randint(0, K, (1,), generator=generator).item())
        return self.particles[idx].detach().clone(), idx

    def _setup_optimizer(self, optimizer, lr, lr_decay):
        # sanity checks: particles must exist and require grad
        assert hasattr(self, 'particles'), "SVGD must be initialized before setting up optimizer"
        assert self.particles.requires_grad

        # create a torch optimizer on the particle tensor
        if optimizer == 'Adam':
            self.optimizer = torch.optim.Adam([self.particles], lr=lr)
        elif optimizer == 'SGD':
            self.optimizer = torch.optim.SGD([self.particles], lr=lr)
        else:
            raise NotImplementedError('Optimizer must be Adam or SGD')
        # TODO: lr_decay arg is not used here

    def rollout(self, data):
        """
        Roll out the model for each particle on a single batch `data`.
        Tracks grads, since SVGD needs gradients through posterior log-prob evaluations.

        Args:
            data: tuple from dataloader:
                  (u_ext_data, _, _, x0, _, _) — only u_ext_data and x0 are used here.

        Returns:
            res_ys: list of predicted outputs per particle (length num_particles),
                    each element has same shape as model(x0, u_ext_data) output.
        """

        u_ext_data, _, _, x0, _, _ = data  # Only u_ext_data and x0 are used
        res_y_pred = []
        for particle_num in range(self.num_particles):
            particle = self.particles[particle_num, :]  # pick particle params
            model = self.posterior.get_model(particle)  # get model instance
            y_pred = model(x0, u_ext_data)  # rollout prediction
            res_y_pred.append(y_pred)
        return res_y_pred

    def eval_rollouts(self, dataloader, get_full_list=False, loss_fn=None):
        """
        Evaluate average loss over a dataloader for all particles.

        Args:
            dataloader: yields batches shaped like in `rollout`.
            get_full_list (bool): if True, return list with one loss per particle.
                                  else return average across particles.
            loss_fn: optional external loss. If None, uses self.posterior.loss_fn.

        Returns:
            float or list[float]: mean loss over dataset (and particles) or list of per-particle means.
        """
        with torch.no_grad():  # evaluation only; no grads
            losses = [0.0 for _ in range(self.num_particles)]  # running sums per particle
            for batch in dataloader:
                u_ext_data, _, y_data, x0, _, _ = batch
                y_hat = self.rollout(batch)  # list of predictions per particle
                for particle_num in range(self.num_particles):
                    if loss_fn is None:
                        # use bounded loss tied to the Gibbs posterior by default
                        losses[particle_num] += self.posterior.loss_fn(
                            y_hat[particle_num], y_data
                        ).item()
                    else:
                        # external loss (e.g., unbounded/original loss)
                        losses[particle_num] += loss_fn(
                            y_hat[particle_num], y_data
                        ).item()
            # average over number of batches
            losses = [loss / len(dataloader) for loss in losses]
            if get_full_list:
                return losses
            else:
                # average across particles
                return sum(losses) / self.num_particles

    #---------- FIT ----------
    def fit(self, train_dataloader, epochs,
            early_stopping, tol_percentage=None, n_logs_no_change=None,
            return_best=True, val_dataloader=None, log_period=500, loss_fn=None, save_folder=None, plot_results=True,
            strategy_name='strategy_3'):
        """
        Train (fit) the particle ensemble with SVGD.

        Args:
            train_dataloader: DataLoader for training batches.
            epochs (int): number of epochs.
            early_stopping (bool): enable early stopping on validation stagnation.
            tol_percentage (float): threshold (%) for improvement to count.
            n_logs_no_change (int): number of checks with < tol to trigger stop.
            return_best (bool): set particles to best validation snapshot at end.
            val_dataloader: DataLoader for validation (required if early_stopping or return_best).
            log_period (int): log every `log_period` epochs.
            loss_fn: optional external validation loss function.
            save_folder (str|None): where to save plots/model; if None, skip saving.
            plot_results (bool): plot training (and optionally validation) losses.

        Notes:
            - This loop validates every epoch (expects val_dataloader when early_stopping or return_best).
            - Uses posterior.log_prob through self.svgd to compute a loss-like scalar.
        """

        # best tracking & early-stopping guards
        # `min_valid_res` is also referenced below to compute the `imp` percentage for early stopping,
        # so always initialize it (was previously gated on return_best — bug surfaced when return_best=False).
        self.best_particles = None
        min_valid_res = 1e6  # start high; will be replaced by first val
        if early_stopping:
            assert not tol_percentage is None, 'Tolerance percentage must be provided for early stopping'
            assert not n_logs_no_change is None, 'Number of logs with no change must be provided for early stopping'
            assert tol_percentage >= 0 and tol_percentage < 1, 'Tolerance percentage must be in [0, 1)'
        if early_stopping or return_best:
            assert not val_dataloader is None, 'Validation data must be provided for early stopping or return_best'

        # queue storing last N val-check improvements for early stopping
        if early_stopping:
            valid_imp_queue = [100] * n_logs_no_change  # prime with large improvements (prevents premature stop)

        last_params = self.particles.detach().clone()  # rollback copy if unknown_err trips

        t = time.time()
        svgd_train_loss_hist = []   # one entry per epoch
        svgd_val_loss_hist = []     # one entry per validation check
        val_epochs = []             # epoch indices at which validation was run

        epoch_val_loss = None       # may not be set if log_period > 1

        self.logger.info(f"========== Training SVGD ==========")

        for epoch in range(epochs):
            svgd_epoch_train_loss = 0.0
            for train_data_batch in train_dataloader:
                # one SVGD step on current batch; updates self.particles via self.optimizer
                self.svgd.step(self.particles, train_data_batch)
                # accumulate negative log prob as a loss proxy
                svgd_epoch_train_loss -= self.svgd.log_prob_particles.item()

            last_params = self.particles.detach().clone()
            svgd_train_loss_hist.append(svgd_epoch_train_loss / len(train_dataloader))

            # --- validate + log every log_period epochs, and always on the last epoch ---
            if (epoch + 1) % log_period == 0 or epoch == epochs - 1:
                epoch_val_loss = self.eval_rollouts(val_dataloader, loss_fn=loss_fn)
                svgd_val_loss_hist.append(epoch_val_loss)
                val_epochs.append(epoch + 1)

                # percentage improvement relative to best so far
                imp = 100 * (min_valid_res - epoch_val_loss) / min_valid_res

                # track best validation loss (always — needed for early-stopping `imp` to be meaningful);
                # snapshot particles only if return_best (otherwise we deploy the final particles).
                if epoch_val_loss < min_valid_res:
                    min_valid_res = epoch_val_loss
                    if return_best:
                        self.best_particles = self.particles.detach().clone()
                        self.logger.info(f"========== Best model updated at epoch {epoch + 1} ==========")

                # --- early stopping check ---
                if early_stopping:
                    valid_imp_queue.pop(0)
                    valid_imp_queue.append(imp)
                    # stop when all last N val-check improvements are below tol_percentage
                    if all([valid_imp_queue[i] < tol_percentage for i in range(n_logs_no_change)]):
                        self.logger.info(f"========== Early stopping at epoch {epoch + 1} ==========")
                        break

                # --- logging ---
                if not self.unknown_err:
                    elapsed_time = time.time() - t
                    self.logger.info(
                        f"Epoch: {epoch + 1}/{epochs} "
                        f"|| Train Loss: {svgd_epoch_train_loss / len(train_dataloader):.6f} "
                        f"|| Val Loss: {epoch_val_loss:.6f} "
                        f"|| Time Elapsed: {elapsed_time:.2f} sec"
                    )

            # --- rollback if an external flag says we hit an unknown issue ---
            if self.unknown_err:
                self.logger.info('Going back one iteration due to unknown error.')
                self.particles = last_params.detach().clone()  # restore previous particles
                break

        self.fitted = True

        # restore best snapshot if requested and one was recorded
        if return_best and (not self.best_particles is None):
            self.particles = self.best_particles

        if plot_results:
            # Train loss = -log_prob of Gibbs posterior (prior + λ·loss, summed over batches).
            # Val loss   = per-batch averaged (bounded) MSE.
            # The two live on different scales, so plot on twin y-axes.
            actual_epochs = len(svgd_train_loss_hist)
            fig, ax_train = plt.subplots(figsize=(10, 6))
            l1, = ax_train.plot(range(1, actual_epochs + 1), svgd_train_loss_hist,
                                color='green', label='Training loss (-log p)')
            ax_train.set_xlabel('Epochs')
            ax_train.set_ylabel('Training loss (-log p)', color='green')
            ax_train.tick_params(axis='y', labelcolor='green')
            ax_train.grid(True)

            lines = [l1]
            if svgd_val_loss_hist:
                ax_val = ax_train.twinx()
                l2, = ax_val.plot(val_epochs, svgd_val_loss_hist,
                                  color='orange', label='Validation loss (MSE)')
                ax_val.set_ylabel('Validation loss (MSE)', color='orange')
                ax_val.tick_params(axis='y', labelcolor='orange')
                lines.append(l2)

            ax_train.legend(lines, [l.get_label() for l in lines], loc='best')
            ax_train.set_title('SVGD Training & Validation Loss Across Epochs')
            plt.tight_layout()
            if save_folder is not None:
                plot_path = os.path.join(save_folder, f"loss_{strategy_name}_SVGD.pdf")
                plt.savefig(plot_path, bbox_inches="tight")
            plt.show()

        # ------ Save trained model ------
        if save_folder is not None:
            # Save current particles (best if return_best=True and best existed)
            filename = os.path.join(save_folder, f'{strategy_name}_SVGD_best_particles' + '.pt')
            torch.save(self.particles.detach().clone(), filename)

        return epoch_val_loss




