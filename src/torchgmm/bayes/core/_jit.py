# pylint: disable=missing-function-docstring
import math

import torch


def jit_log_normal(
    x: torch.Tensor,
    means: torch.Tensor,
    precisions_cholesky: torch.Tensor,
    covariance_type: str,
    use_expansion: bool = False,
    x2: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.size(1) != means.size(1):
        raise ValueError("Input feature count must match the fitted means.")
    # The fit loop can reuse matrix products when component locations are
    # small in standard deviation units. Otherwise, subtract before scaling.
    if use_expansion and covariance_type in ("diag", "spherical"):
        precision = precisions_cholesky.square()
        if covariance_type == "spherical":
            precision = precision[:, None].expand_as(means)
        weighted_means = means * precision
        squared = x.square() if x2 is None else x2
        log_prob = (means * weighted_means).sum(dim=1) + squared.matmul(precision.t())
        log_prob = torch.addmm(log_prob, x, weighted_means.t(), alpha=-2).clamp_min_(0.0)
    elif (
        use_expansion
        and covariance_type == "full"
        and x.numel() * means.size(0) * x.element_size() <= 128 * 1024 * 1024
    ):
        # Project all components in one matrix multiplication with bounded workspace.
        k, d = means.size()
        factors = precisions_cholesky.permute(1, 0, 2).reshape(d, k * d)
        projected = x.matmul(factors).reshape(x.size(0), k, d)
        projected.sub_(torch.bmm(means.unsqueeze(1), precisions_cholesky).squeeze(1))
        log_prob = projected.square_().sum(dim=-1)
    elif (
        covariance_type == "tied"
        # cdist does not support half precision.
        and x.dtype in (torch.float32, torch.float64)
        # MPS has no backward kernel for direct-mode cdist; use the residual path under autograd.
        and not (x.device.type == "mps" and torch.is_grad_enabled())
        and bool(((means - means[0]).abs() @ precisions_cholesky.abs()).amax() <= 16)
    ):
        # Center both projections on a common component when their spread is small
        # in whitened coordinates. Direct distances avoid an N x K x D temporary.
        projected_x = (x - means[0]).matmul(precisions_cholesky)
        projected_means = (means - means[0]).matmul(precisions_cholesky)
        log_prob = torch.cdist(projected_x, projected_means, compute_mode="donot_use_mm_for_euclid_dist").square()
    else:
        log_prob = x.new_empty((x.size(0), means.size(0)))
        for i in range(means.size(0)):
            residual = x - means[i]
            if covariance_type == "full":
                whitened = residual.matmul(precisions_cholesky[i])
            elif covariance_type == "tied":
                whitened = residual.matmul(precisions_cholesky)
            else:
                whitened = residual * precisions_cholesky[i]
            log_prob[:, i] = whitened.square().sum(dim=1)

    num_features = x.size(1)
    logdet = _cholesky_logdet(num_features, precisions_cholesky, covariance_type)
    constant = math.log(2 * math.pi) * num_features
    return logdet - 0.5 * (constant + log_prob)


def _cholesky_logdet(
    num_features: int,
    precisions_cholesky: torch.Tensor,
    covariance_type: str,
) -> torch.Tensor:
    if covariance_type == "full":
        return precisions_cholesky.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    if covariance_type == "tied":
        return precisions_cholesky.diagonal().log().sum(-1)
    if covariance_type == "diag":
        return precisions_cholesky.log().sum(1)
    # covariance_type == "spherical"
    return precisions_cholesky.log() * num_features


# -------------------------------------------------------------------------------------------------


def jit_sample_normal(
    num: int,
    mean: torch.Tensor,
    cholesky_precisions: torch.Tensor,
    covariance_type: str,
) -> torch.Tensor:
    samples = torch.randn(num, mean.size(0), dtype=mean.dtype, device=mean.device)
    chol_covariance = _cholesky_covariance(cholesky_precisions, covariance_type)

    if covariance_type in ("tied", "full"):
        scale = chol_covariance.matmul(samples.unsqueeze(-1)).squeeze(-1)
    else:
        scale = chol_covariance * samples

    return mean + scale


def _cholesky_covariance(chol_precision: torch.Tensor, covariance_type: str) -> torch.Tensor:
    # For complex covariance types, invert the
    if covariance_type in ("tied", "full"):
        num_features = chol_precision.size(-1)
        target = torch.eye(num_features, dtype=chol_precision.dtype, device=chol_precision.device)
        return torch.linalg.solve_triangular(chol_precision, target, upper=True).t()

    # Simple covariance type
    return chol_precision.reciprocal()
