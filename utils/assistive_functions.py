"""
utils/assistive_functions.py — Shared training, evaluation and logging utilities.

Contains the standard ERM training loop (`train_model`), OL/CL evaluation
(`test_model`, `test_SVGD`), metrics (`compute_r_squared`, `get_conf_interval`),
and miscellaneous helpers used across all experiments.

Identification strategies routed through `_apply_strategy`:
    Strategy 1 — Direct baseline: feed closed-loop input u to Ĝ directly
                  (no ICI structure, not guaranteed stabilized by K).
    Strategy 2 — Direct ICI: simulate Ĝ = CL(Ŝ, K) driven by closed-loop u.
    Strategy 3 — Indirect ICI (ERM): feed excitation r to Ŝ directly
                  (leverages open-loop equivalence, Remark 3 in paper).
    Strategy 4 — Indirect ICI variant: simulate full CL with r as external input.

Evaluation metrics (OL and CL MSE, R²) follow Section 7.1 of the paper.
"""
import torch
import os, time
import numpy as np
from utils.config import device
import matplotlib.pyplot as plt
from math import sqrt
from scipy.stats import t
from sklearn.metrics import r2_score
from utils import plot_functions as pf

def to_tensor(x):
    return torch.from_numpy(x).contiguous().float().to(device) if isinstance(x, np.ndarray) else x


class WrapLogger():
    def __init__(self, logger, verbose=True):
        self.can_log = (logger is not None)
        self.logger = logger
        self.verbose = verbose

    def info(self, msg):
        if self.can_log:
            self.logger.info(msg)
        if self.verbose:
            print(msg)

    def close(self):
        if not self.can_log:
            return
        while len(self.logger.handlers):
            h = self.logger.handlers[0]
            h.close()
            self.logger.removeHandler(h)


def sample_2d_dist(dist, num_samples):
    if not isinstance(dist, np.ndarray):
        dist = dist.detach().cpu().numpy()
    assert len(dist.shape)==2

    # Create a flat copy of the distribution
    flat = dist.flatten()

    # Sample indices from the 1D array with the
    # probability distribution from the original array
    sample_index = np.random.choice(a=flat.size, p=flat, size=num_samples)

    # Take this index and adjust it so it matches the original array
    adjusted_index = np.unravel_index(sample_index, dist.shape)
    if num_samples>1:
        adjusted_index = np.array(list(zip(*adjusted_index)))

    return adjusted_index

def get_conf_interval(array, logger, name_strategy, confidence=95, n_digits=6, fmt='plus_minus',
                      dropna=True):
    arr = np.asarray(array, dtype=float).ravel()

    if dropna:
        arr = arr[np.isfinite(arr)]

    n = arr.size
    if n < 2:
        logger.info(f"Confidence interval for strategy {name_strategy}: need at least 2 samples (n={n}).")
        return None

    mean = arr.mean()
    s = arr.std(ddof=1)
    se = s / sqrt(n)

    alpha = 1 - confidence/100.0

    # Prefer Student-t; fall back to z if SciPy isn't available.
    if t is not None:
        crit = t.ppf(1 - alpha/2, df=n-1)
    else:
        # normal approx fallback (less accurate for small n)
        from math import erf, sqrt as msqrt
        # crude z via inverse error function is overkill; use common values for common confidences
        z_table = {90:1.644854, 95:1.959964, 97.5:2.241403, 99:2.575829}
        crit = z_table.get(confidence, 1.959964)

    half_width = crit * se
    lo, hi = mean - half_width, mean + half_width

    # Round for logging only
    mean_r = np.around(mean, n_digits)
    hw_r   = np.around(half_width, n_digits)
    lo_r   = np.around(lo, n_digits)
    hi_r   = np.around(hi, n_digits)

    if fmt == 'plus_minus':
        logger.info(f"Confidence interval for strategy {name_strategy}: {mean_r} +/- {hw_r} "
                    f"(n={n}, s={np.around(s, n_digits)})")
    else:
        logger.info(f"Confidence interval for strategy {name_strategy}: [{lo_r}, {hi_r}] "
                    f"(n={n}, s={np.around(s, n_digits)})")

    return lo, hi, mean, half_width, n, s


# def get_conf_interval(array, logger, name_strategy, confidence=95, n_digits=6, format='plus_minus'):
#     array = np.array(array).flatten()
#     num_samples = len(array)
#     sample_mean = np.mean(array)
#     sample_var = ((array - sample_mean)**2).sum() / (num_samples - 1)
#     sample_std = sample_var**0.5
#
#     if confidence == 95:
#         z = 1.96  # for 95% confidence interval
#     elif confidence == 99:
#         z = 2.576  # for 99% confidence interval
#     else:
#         raise NotImplementedError("Only 95 and 99 confidence intervals are implemented.")
#
#     if format == 'plus_minus':
#         logger.info(f"Confidence interval for strategy {name_strategy}: {np.around(sample_mean, decimals=n_digits)} +/- {np.around(z * sample_std / num_samples**0.5, decimals=n_digits)}")
#     else:
#         l_bound = sample_mean - z * sample_std / np.sqrt(num_samples)
#         u_bound = sample_mean + z * sample_std / np.sqrt(num_samples)
#         l_bound = np.around(l_bound, decimals=n_digits)
#         u_bound = np.around(u_bound, decimals=n_digits)
#         logger.info(f"Confidence interval for strategy {name_strategy}: [{l_bound:.6f}, {u_bound:.6f}]")

# def compute_r_squared(y_true, y_pred):
    #"""
    # ============================================================
    # Version 1: Global R² across all samples, horizons, and outputs
    # ------------------------------------------------------------
    # - Computes a single scalar R² value summarizing the overall fit.
    # - Takes the mean of y_true across axes (0,1) to get a baseline (mean prediction).
    # - Sums residuals and totals across all data points.
    # - Equivalent to flattening everything and computing one global metric.
    # - Pros: simple, overall measure.
    # - Cons: hides per-sample or per-horizon variability.
    # ============================================================
    #"""
#     y_true = y_true.cpu().numpy() if isinstance(y_true, torch.Tensor) else y_true
#     y_pred = y_pred.cpu().numpy() if isinstance(y_pred, torch.Tensor) else y_pred
#     # Compute the mean of the true values along test_size axis (to get a baseline model)
#     y_mean = np.mean(y_true, axis=(0, 1), keepdims=True)  # Shape (1, horizon, output_dim)
#
#     # Compute the sum of squared residuals
#     ss_res = np.sum((y_true - y_pred) ** 2)
#
#     # Compute the total sum of squares
#     ss_tot = np.sum((y_true - y_mean) ** 2)
#
#     # Compute R²
#     r_squared = 1 - (ss_res / ss_tot)
#     return r_squared

def compute_r_squared(y_true, y_pred):
    """PER-TRAJECTORY coefficient of determination R², averaged over trajectories.

    For each trajectory i and output channel j the variance reference is THAT
    trajectory's own time-mean:

        R²_{i,j} = 1 - SS_res_{i,j} / SS_tot_{i,j}
        SS_res_{i,j} = sum_t (y_true[i,t,j] - y_pred[i,t,j])²
        SS_tot_{i,j} = sum_t (y_true[i,t,j] - mean_t y_true[i,t,j])²
        R² = mean_i mean_j R²_{i,j}

    This measures how well each trajectory's *evolution* is tracked.

    WHY (changed June 2026): the previous version used the GLOBAL mean across all
    trajectories AND timesteps as the variance reference. Because robot positions
    span a large range across trajectories, that baseline variance is enormous, so
    "beating the global mean" is trivial and R² pinned near 1 even for visibly poor
    fits (e.g. a trajectory predicted +0.7 where the truth is −7.3 still scored
    R²≈0.47). The per-trajectory reference is far more honest and is the standard
    sysID tracking convention. Pair it with RMSE for an absolute (physical-unit) read.
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 2:                      # (horizon, output_dim) → single trajectory
        y_true = y_true[None]; y_pred = y_pred[None]
    eps = 1e-12
    r2_traj = []
    for i in range(y_true.shape[0]):
        yt, yp = y_true[i], y_pred[i]                          # (horizon, out_dim)
        ss_res = np.sum((yt - yp) ** 2, axis=0)                # per channel
        ss_tot = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2, axis=0)
        r2_c = np.where(ss_tot > eps,
                        1.0 - ss_res / np.maximum(ss_tot, eps),
                        np.where(ss_res <= eps, 1.0, 0.0))     # constant-channel guard
        r2_traj.append(float(np.mean(r2_c)))
    return float(np.mean(r2_traj))


def compute_fit_percent(y_true, y_pred):
    """System-identification fit percentage (a.k.a. NRMSE-based fit / VAF-root).

        fit_j = 100 · (1 - ||y_true[:,:,j] - y_pred[:,:,j]||₂
                          / ||y_true[:,:,j] - mean(y_true[:,:,j])||₂)
        fit   = mean_j(fit_j)

    100 % means perfect prediction; 0 % means no better than predicting the
    mean; negative values mean worse than predicting the mean. This is the
    canonical sysID metric (e.g., MATLAB `compare`).
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out_dim = y_true.shape[-1]
    y_true_f = y_true.reshape(-1, out_dim)
    y_pred_f = y_pred.reshape(-1, out_dim)
    fits = []
    for j in range(out_dim):
        ref = np.linalg.norm(y_true_f[:, j] - np.mean(y_true_f[:, j]))
        err = np.linalg.norm(y_true_f[:, j] - y_pred_f[:, j])
        fits.append(100.0 * (1.0 - err / ref) if ref > 1e-12 else 0.0)
    return float(np.mean(fits))


def compute_metrics(y_true, y_pred):
    """Bundle: returns dict with MSE, R², and fit% for a (y_true, y_pred) pair.

    All three use the convention `mean across output dims of the per-dim
    statistic`, with each dim's statistic computed over the flattened
    (batch × horizon) samples — i.e., the standard sklearn convention.
    """
    if isinstance(y_true, torch.Tensor):
        y_true_np = y_true.detach().cpu().numpy()
    else:
        y_true_np = np.asarray(y_true, dtype=float)
    if isinstance(y_pred, torch.Tensor):
        y_pred_np = y_pred.detach().cpu().numpy()
    else:
        y_pred_np = np.asarray(y_pred, dtype=float)
    mse = float(((y_true_np - y_pred_np) ** 2).mean())
    return {
        'mse': mse,
        'r2':  compute_r_squared(y_true_np, y_pred_np),
        'fit': compute_fit_percent(y_true_np, y_pred_np),
    }

# def compute_r_squared(y_true, y_pred):
    # """
    # ============================================================
    # Version 3: Flattened (scikit-learn style) R²
    # ------------------------------------------------------------
    # - Flattens all dimensions into a single vector.
    # - Computes one global R² value across the entire dataset.
    # - Equivalent to sklearn.metrics.r2_score(y_true.flatten(), y_pred.flatten()).
    # - Pros: simple, standard, consistent with sklearn.
    # - Cons: no per-sample or per-horizon insight.
    # ============================================================
    # """
#     if isinstance(y_true, torch.Tensor):
#         y_true = y_true.detach().cpu().numpy()
#     if isinstance(y_pred, torch.Tensor):
#         y_pred = y_pred.detach().cpu().numpy()
#
#     y_true = y_true.reshape(-1)
#     y_pred = y_pred.reshape(-1)
#     ss_res = np.sum((y_true - y_pred) ** 2)
#     ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
#     return 1 - ss_res / ss_tot

def denorm(d, mean, std):
    return d * std[None,None,:] + mean[None,None,:]

def _apply_strategy(model, strategy, x0_batch, u_batch, u_ext_batch):
    if strategy == 1:
        return model.run(x0_batch, u_batch)
    elif strategy == 2:
        _, y_hat = model(x0_batch, u_batch, output_noise=None)
        return y_hat
    elif strategy == 3:
        return model.system_model.run(x0_batch, u_ext_batch)
    elif strategy == 4:
        _, y_hat = model(x0_batch, u_ext_batch, output_noise=None)
        return y_hat


def train_model(model, train_loader, val_loader, optimizer, epochs, log_period, loss_fn, strategy, device, logger,
                save_folder=None, plot_results=True, norm_stats=None, strategy_name=None,
                return_best=True, early_stopping=False, tol_percentage=0.05, n_logs_no_change=5,
                plot_trajectories=True, grad_clip=None):
    """
    Train an empirical (ERM) REN model with optional best-val checkpointing and early stopping.

    Args:
        return_best (bool): if True (default), restore the model to the best-validation
            checkpoint at the end of training instead of leaving it at the final epoch.
            Match for SVGDCont.fit(return_best=...).
        early_stopping (bool): if True, stop training when the val-loss improvement
            (measured at log_period boundaries) is below tol_percentage for
            n_logs_no_change consecutive checks.
        tol_percentage (float): per-check improvement threshold below which we count as "no change".
        n_logs_no_change (int): how many consecutive sub-threshold checks trigger early stop.
    """
    model.to(device)
    train_losses = []
    val_losses = []  # Store validation losses across epochs
    start_time = time.time()  # mark the beginning of training

    _name = strategy_name if strategy_name is not None else f'strategy_{strategy}'
    logger.info(f"========== Training {_name} (strategy={strategy}) ==========")

    # --- best-checkpoint + early-stopping state ---
    min_valid_loss   = float('inf')
    best_state_dict  = None
    best_epoch       = None
    prev_log_min     = float('inf')   # running best at the PREVIOUS log point
    valid_imp_queue  = [100.0] * n_logs_no_change  # large initial values so early checks pass
    stopped_early    = False
    for epoch in range(epochs):
        y_hat_train_list = []
        y_true_train_list = []
        # ---------------- TRAINING ---------------- #
        model.train()
        loss_epoch = 0.0  # Accumulate training loss

        for u_ext_batch, u_batch, y_batch, x0_batch, _, _ in train_loader:
            u_ext_batch, u_batch, y_batch, x0_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device)

            optimizer.zero_grad()
            y_hat_train = _apply_strategy(model, strategy, x0_batch, u_batch, u_ext_batch)
            loss_batch = loss_fn(y_hat_train, y_batch)
            loss_batch.backward()
            if grad_clip is not None:
                # Clip gradient norm. Essential for direct ICI (strategy 2): its closed-loop
                # training rollout feeds errors back through K into the operator's input, which
                # otherwise produces exploding gradients and a diverging (non-decreasing) loss.
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g['params']], grad_clip)
            optimizer.step()

            loss_epoch += loss_batch.item()
            y_hat_train_list.append(y_hat_train.detach())
            y_true_train_list.append(y_batch.detach())

        y_hat_train_tot = torch.cat(y_hat_train_list, dim=0).cpu()
        y_true_train_tot = torch.cat(y_true_train_list, dim=0).cpu()

        loss_epoch /= len(train_loader)
        train_losses.append(loss_epoch)

        if norm_stats is not None:
            y_mean, y_std = norm_stats["y"]
            # Undo normalization (note the broadcasting)
            y_hat_train_tot = denorm(y_hat_train_tot, y_mean, y_std)
            y_true_train_tot = denorm(y_true_train_tot, y_mean, y_std)

        # ---------------- VALIDATION ---------------- #
        model.eval()
        loss_val_epoch = 0.0
        y_hat_val_list = []
        y_true_val_list = []
        with torch.no_grad():
            for u_ext_batch, u_batch, y_batch, x0_batch, _, _ in val_loader:
                u_ext_batch, u_batch, y_batch, x0_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device)

                y_hat_val = _apply_strategy(model, strategy, x0_batch, u_batch, u_ext_batch)
                loss_batch_val = loss_fn(y_hat_val, y_batch)

                loss_val_epoch += loss_batch_val.item()
                y_hat_val_list.append(y_hat_val)
                y_true_val_list.append(y_batch)

        y_hat_val_tot = torch.cat(y_hat_val_list, dim=0).cpu()
        y_true_val_tot = torch.cat(y_true_val_list, dim=0).cpu()

        loss_val_epoch /= len(val_loader)
        val_losses.append(loss_val_epoch)  # Store validation loss for plotting

        # ---------------- BEST CHECKPOINT (every epoch) ---------------- #
        if return_best and loss_val_epoch < min_valid_loss:
            min_valid_loss  = loss_val_epoch
            best_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch      = epoch + 1

        # ---------------- LOG + EARLY STOP (every log_period) ---------------- #
        if ((epoch+1) % log_period == 0):
            # % improvement of the running BEST between this log point and the previous one.
            # (Previously this incorrectly compared min_valid to loss_val_epoch, which gave imp≤0
            # always and triggered early-stop after exactly n_logs_no_change log periods.)
            if prev_log_min < float('inf') and prev_log_min > 0:
                imp = 100.0 * (prev_log_min - min_valid_loss) / prev_log_min
            else:
                imp = 100.0
            prev_log_min = min_valid_loss   # checkpoint best-so-far for next log's comparison
            # compute elapsed time
            elapsed_time = time.time() - start_time
            # Log experiment configuration
            logger.info(f"Epoch: {epoch + 1}/{epochs} "
                f"|| Training Loss: {loss_epoch:.6f} "
                f"|| Validation Loss: {loss_val_epoch:.6f} "
                f"|| Best Val: {min_valid_loss:.6f} (epoch {best_epoch}) "
                f"|| Time Elapsed: {elapsed_time:.2f} sec")

            if early_stopping:
                valid_imp_queue.pop(0)
                valid_imp_queue.append(imp)
                if all(v < tol_percentage for v in valid_imp_queue):
                    logger.info(f"========== Early stopping {_name} at epoch {epoch + 1} ==========")
                    stopped_early = True

        if stopped_early:
            break

    # --- restore best-validation weights ---
    if return_best and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        logger.info(f"[restored] {_name} weights restored to best-val checkpoint "
                    f"(epoch {best_epoch}, val={min_valid_loss:.6f})")

        # Refresh y_hat caches so the trajectory plots reflect the saved model,
        # not whatever the last epoch (possibly a loss-spike epoch) produced.
        model.eval()
        y_hat_train_list, y_true_train_list = [], []
        y_hat_val_list,   y_true_val_list   = [], []
        with torch.no_grad():
            for u_ext_batch, u_batch, y_batch, x0_batch, _, _ in train_loader:
                u_ext_batch, u_batch, y_batch, x0_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device)
                y_hat = _apply_strategy(model, strategy, x0_batch, u_batch, u_ext_batch)
                y_hat_train_list.append(y_hat.detach())
                y_true_train_list.append(y_batch.detach())
            for u_ext_batch, u_batch, y_batch, x0_batch, _, _ in val_loader:
                u_ext_batch, u_batch, y_batch, x0_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device)
                y_hat = _apply_strategy(model, strategy, x0_batch, u_batch, u_ext_batch)
                y_hat_val_list.append(y_hat.detach())
                y_true_val_list.append(y_batch.detach())
        y_hat_train_tot  = torch.cat(y_hat_train_list, dim=0).cpu()
        y_true_train_tot = torch.cat(y_true_train_list, dim=0).cpu()
        y_hat_val_tot    = torch.cat(y_hat_val_list, dim=0).cpu()
        y_true_val_tot   = torch.cat(y_true_val_list, dim=0).cpu()
        if norm_stats is not None:
            y_mean, y_std = norm_stats["y"]
            y_hat_train_tot  = denorm(y_hat_train_tot,  y_mean, y_std)
            y_true_train_tot = denorm(y_true_train_tot, y_mean, y_std)
            y_hat_val_tot    = denorm(y_hat_val_tot,    y_mean, y_std)
            y_true_val_tot   = denorm(y_true_val_tot,   y_mean, y_std)

    if save_folder is not None:
        # Save the trained model
        filename = os.path.join(save_folder, f'{_name}_trained_REN' + '.pt')
        if strategy == 1:
            torch.save(model.state_dict(), filename)
        elif strategy == 2 or strategy == 3:
            torch.save(model.system_model.state_dict(), filename)
        # for strategy 4 model should be the closed loop
        elif strategy == 4:
            torch.save(model.system_model.system_model.state_dict(), filename)

    if plot_results:
        # Training and Validation Loss Across Epochs (use actual length in case of early stop)
        actual_epochs = len(train_losses)
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, actual_epochs+1), train_losses, label='Training Loss', color='green')
        plt.plot(range(1, actual_epochs+1), val_losses, label='Validation Loss', color='orange')
        if return_best and best_epoch is not None:
            plt.axvline(best_epoch, color='gray', linestyle=':', alpha=0.7,
                        label=f'Best val @ epoch {best_epoch}')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss Across Epochs')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if save_folder is not None:
            plot_path = os.path.join(save_folder, f"loss_{_name}.pdf")
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.show()

        # Plot some trajectories in the list
        if norm_stats is not None:
            y_mean, y_std = norm_stats["y"]
            # Undo normalization (note the broadcasting)
            y_hat_val_tot = denorm(y_hat_val_tot, y_mean, y_std)
            y_true_val_tot = denorm(y_true_val_tot, y_mean, y_std)

        if plot_trajectories:
            pf.normal_plots(y_true_train_tot, y_hat_train_tot, strategy_num=strategy, OL_or_CL="Train", save_folder = save_folder, num_plots=min(10, y_true_train_tot.shape[0]), strategy_name=_name)
            pf.normal_plots(y_true_val_tot, y_hat_val_tot,  strategy_num=strategy, OL_or_CL="Validation", save_folder = save_folder, num_plots=min(10, y_true_val_tot.shape[0]), strategy_name=_name)

        logger.info("====================================================")

def test_SVGD(svgd_cont, train_loader, test_loader, original_loss_fn, logger):
    bounded_train_loss = svgd_cont.eval_rollouts(train_loader)
    original_train_loss = svgd_cont.eval_rollouts(train_loader, loss_fn=original_loss_fn)
    logger.info(
        'Final results on the train data: Bounded train loss = {:.6f}, original train loss = {:.6f}'.format(
            bounded_train_loss, original_train_loss
        ))
    bounded_test_loss = svgd_cont.eval_rollouts(test_loader)
    original_test_loss = svgd_cont.eval_rollouts(test_loader, loss_fn=original_loss_fn)
    logger.info(
        'Final results on the test data: Bounded test loss = {:.6f}, original test loss = {:.6f}'.format(
            bounded_test_loss, original_test_loss
        ))

def test_model(closed_loop, train_loader, test_loader, loss_fn, strategy, device, logger=None, SVGD = False, norm_stats=None, strategy_name=None):
    _name = strategy_name if strategy_name is not None else f'strategy_{strategy}'
    """
    Run the model on the test set and compute loss.

    Args:
        model: trained PyTorch model
        test_loader: DataLoader for test data
        loss_fn: loss function (e.g., MSE)
        strategy: strategy type (1, 2, 3, 4)
        device: 'cpu' or 'cuda'
        logger: optional logger for info

    Returns:
        y_true: list of ground truth outputs
        y_pred: list of model predictions
        test_loss: average test loss
    """
    #closed_loop.to(device)
    closed_loop.eval()
    #closed_loop.system_model.to(device)
    closed_loop.system_model.eval()

    #On the training set
    OL_train_loss = 0.0
    CL_train_loss = 0.0
    y_OL_train_true = []
    y_CL_train_true = []
    y_OL_train_pred = []
    y_CL_train_pred = []


    with torch.no_grad():
        for u_ext_batch, u_batch, y_batch, x0_batch, y_OL_batch, v_batch in train_loader:
            u_ext_batch, u_batch, y_batch, x0_batch, y_OL_batch, v_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device), y_OL_batch.to(device), v_batch.to(device)

            # Choose strategy
            if strategy == 1:
                y_OL_train = closed_loop.system_model.run(x0_batch, u_ext_batch)
                _, y_CL_train = closed_loop(x0=x0_batch, u_ext=u_ext_batch, output_noise=v_batch)
            else:
                _, y_OL_train = closed_loop.system_model(x0_batch, u_ext_batch, output_noise=None)
                _, y_CL_train = closed_loop(x0_batch, u_ext_batch, output_noise=v_batch)

            # Compute loss
            OL_loss_batch = loss_fn(y_OL_train, y_OL_batch)
            CL_loss_batch = loss_fn(y_CL_train, y_batch)
            OL_train_loss += OL_loss_batch.item()
            CL_train_loss += CL_loss_batch.item()

            y_OL_train_true.append(y_OL_batch)
            y_CL_train_true.append(y_batch)
            y_OL_train_pred.append(y_OL_train)
            y_CL_train_pred.append(y_CL_train)

    OL_train_loss /= len(train_loader)
    CL_train_loss /= len(train_loader)

    y_OL_train_true = torch.cat(y_OL_train_true, dim=0)
    y_CL_train_true = torch.cat(y_CL_train_true, dim=0)
    y_OL_train_pred = torch.cat(y_OL_train_pred, dim=0)
    y_CL_train_pred = torch.cat(y_CL_train_pred, dim=0)

    if norm_stats is not None:
        y_mean, y_std = norm_stats["y"]
        y_OL_train_true = denorm(y_OL_train_true, y_mean, y_std)
        y_CL_train_true = denorm(y_CL_train_true, y_mean, y_std)
        y_OL_train_pred = denorm(y_OL_train_pred, y_mean, y_std)
        y_CL_train_pred = denorm(y_CL_train_pred, y_mean, y_std)

    # On the test set
    OL_test_loss = 0.0
    CL_test_loss = 0.0
    y_OL_test_true = []
    y_CL_test_true = []
    y_OL_test_pred = []
    y_CL_test_pred = []

    with torch.no_grad():
        for u_ext_batch, u_batch, y_batch, x0_batch, y_OL_batch, v_batch in test_loader:
            u_ext_batch, u_batch, y_batch, x0_batch, y_OL_batch, v_batch = u_ext_batch.to(device), u_batch.to(device), y_batch.to(device), x0_batch.to(device), y_OL_batch.to(device), v_batch.to(device)

            # Choose strategy
            if strategy == 1:
                y_OL_test = closed_loop.system_model.run(x0_batch, u_ext_batch)
                _, y_CL_test = closed_loop(x0=x0_batch, u_ext=u_ext_batch, output_noise=v_batch)
            else:
                _, y_OL_test = closed_loop.system_model(x0_batch, u_ext_batch, output_noise=None)
                _, y_CL_test = closed_loop(x0_batch, u_ext_batch, output_noise=v_batch)


            # Compute loss
            OL_loss_batch = loss_fn(y_OL_test, y_OL_batch)
            CL_loss_batch = loss_fn(y_CL_test, y_batch)
            OL_test_loss += OL_loss_batch.item()
            CL_test_loss += CL_loss_batch.item()

            y_OL_test_true.append(y_OL_batch)
            y_CL_test_true.append(y_batch)
            y_OL_test_pred.append(y_OL_test)
            y_CL_test_pred.append(y_CL_test)

    OL_test_loss /= len(test_loader)
    CL_test_loss /= len(test_loader)

    y_OL_test_true = torch.cat(y_OL_test_true, dim=0)
    y_CL_test_true = torch.cat(y_CL_test_true, dim=0)
    y_OL_test_pred = torch.cat(y_OL_test_pred, dim=0)
    y_CL_test_pred = torch.cat(y_CL_test_pred, dim=0)

    if norm_stats is not None:
        y_mean, y_std = norm_stats["y"]
        y_OL_test_true = denorm(y_OL_test_true, y_mean, y_std)
        y_CL_test_true = denorm(y_CL_test_true, y_mean, y_std)
        y_OL_test_pred = denorm(y_OL_test_pred, y_mean, y_std)
        y_CL_test_pred = denorm(y_CL_test_pred, y_mean, y_std)

    OL_train_r_squared = compute_r_squared(y_OL_train_true, y_OL_train_pred)
    CL_train_r_squared = compute_r_squared(y_CL_train_true, y_CL_train_pred)
    OL_test_r_squared = compute_r_squared(y_OL_test_true, y_OL_test_pred)
    CL_test_r_squared = compute_r_squared(y_CL_test_true, y_CL_test_pred)


    _tag = _name + ('_SVGD' if SVGD else '')
    if not SVGD:
        # Optionally log
        logger.info(f"Final results on the train dataset with {_tag}: OL MSE {OL_train_loss:.6f}, CL MSE {CL_train_loss:.6f}")
        logger.info(f"Final results on the test dataset with {_tag}: OL MSE {OL_test_loss:.6f}, CL MSE {CL_test_loss:.6f}")
        logger.info(
            f"Final results on the train dataset with {_tag}: OL R-squared {OL_train_r_squared:.6f}, CL  R-squared {CL_train_r_squared:.6f}")
        logger.info(
            f"Final results on the test dataset with {_tag}: OL R-squared {OL_test_r_squared:.6f}, CL  R-squared {CL_test_r_squared:.6f}")
    else:
        logger.info(
            f"Final results on the train dataset with {_tag}: OL MSE {OL_train_loss:.6f}, CL MSE {CL_train_loss:.6f}")
        logger.info(
            f"Final results on the test dataset with {_tag}: OL MSE {OL_test_loss:.6f}, CL MSE {CL_test_loss:.6f}")
        logger.info(
            f"Final results on the train dataset with {_tag}: OL R-squared {OL_train_r_squared:.6f}, CL  R-squared {CL_train_r_squared:.6f}")
        logger.info(
            f"Final results on the test dataset with {_tag}: OL R-squared {OL_test_r_squared:.6f}, CL  R-squared {CL_test_r_squared:.6f}")

    return OL_train_loss, CL_train_loss, OL_test_loss, CL_test_loss, OL_train_r_squared, CL_train_r_squared, OL_test_r_squared, CL_test_r_squared