"""Training utilities for SurvMamba."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from sksurv.metrics import concordance_index_censored
from torch import nn


@dataclass(frozen=True)
class EpochMetrics:
    """Aggregate loss and concordance index for one epoch."""

    loss: float
    c_index: float


def set_seed(seed: int) -> None:
    """Configure deterministic random generators where supported."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(
    model: nn.Module,
    data_loader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> EpochMetrics:
    """Run one training or validation epoch."""

    is_training = optimizer is not None
    model.train(is_training)
    losses = []
    risks = []
    censoring = []
    event_times = []

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for sample in data_loader:
            wsi_regions = [region.to(device, non_blocking=True) for region in sample["wsi_regions"]]
            rna_functions = [function.to(device, non_blocking=True) for function in sample["rna_functions"]]
            time_bin = sample["time_bin"].to(device, non_blocking=True).view(1)
            censored = sample["censored"].to(device, non_blocking=True).view(1)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(wsi_regions, rna_functions)
            loss = loss_function(prediction["hazards"], time_bin, censored)
            if is_training:
                loss.backward()
                optimizer.step()

            losses.append(loss.detach().item())
            risks.append(-prediction["survival"].sum(dim=1).detach().cpu().item())
            censoring.append(censored.detach().cpu().item())
            event_times.append(sample["event_time"].item())

    if not losses:
        raise ValueError("The data loader did not yield any samples.")
    try:
        c_index = concordance_index_censored(
            (1 - np.asarray(censoring, dtype=np.int64)).astype(bool),
            np.asarray(event_times, dtype=np.float64),
            np.asarray(risks, dtype=np.float64),
            tied_tol=1e-8,
        )[0]
    except ValueError:
        c_index = float("nan")
    return EpochMetrics(loss=float(np.mean(losses)), c_index=float(c_index))
