"""Loss functions for discrete-time survival prediction."""

import torch
from torch import Tensor, nn


class DiscreteTimeNLLLoss(nn.Module):
    """Negative log-likelihood for discrete-time survival hazards.

    The censoring indicator must be 1 for censored samples and 0 for events.
    """

    def __init__(self, alpha: float = 0.4, eps: float = 1e-7) -> None:
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, hazards: Tensor, time_bin: Tensor, censored: Tensor) -> Tensor:
        time_bin = time_bin.to(dtype=torch.long).view(-1, 1)
        censored = censored.to(dtype=torch.long).view(-1, 1)

        if hazards.ndim != 2:
            raise ValueError("hazards must have shape [batch_size, num_time_bins].")
        if torch.any(time_bin < 0) or torch.any(time_bin >= hazards.shape[1]):
            raise ValueError("time_bin contains an index outside the hazard range.")

        survival = torch.cumprod(1 - hazards, dim=1)
        padded_survival = torch.cat([torch.ones_like(censored, dtype=hazards.dtype), survival], dim=1)

        survival_before = torch.gather(padded_survival, dim=1, index=time_bin).clamp_min(self.eps)
        hazard_at_event = torch.gather(hazards, dim=1, index=time_bin).clamp_min(self.eps)
        survival_after = torch.gather(padded_survival, dim=1, index=time_bin + 1).clamp_min(self.eps)

        event_loss = -(1 - censored) * (torch.log(survival_before) + torch.log(hazard_at_event))
        censor_loss = -censored * torch.log(survival_after)
        return ((1 - self.alpha) * (event_loss + censor_loss) + self.alpha * event_loss).mean()
