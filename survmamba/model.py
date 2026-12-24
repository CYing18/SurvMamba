"""SurvMamba model definition."""

from __future__ import annotations

import math
from functools import partial
from typing import Optional, Sequence

import torch
from mamba_ssm.modules.mamba_simple import Mamba
from timm.layers import DropPath, trunc_normal_
from torch import Tensor, nn

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm = None
    layer_norm_fn = None
    rms_norm_fn = None


class MambaBlock(nn.Module):
    """Pre-normalized Mamba layer with a residual connection."""

    def __init__(
        self,
        dim: int,
        mixer_factory,
        norm_factory=nn.LayerNorm,
        drop_path: float = 0.0,
        residual_in_fp32: bool = False,
        fused_add_norm: bool = True,
    ) -> None:
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_factory(dim)
        self.norm = norm_factory(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        if fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("The custom mamba-ssm Triton layer-norm kernels are required.")
            if RMSNorm is None or not isinstance(self.norm, (nn.LayerNorm, RMSNorm)):
                raise TypeError("fused_add_norm requires LayerNorm or RMSNorm.")

    def forward(
        self,
        hidden_states: Tensor,
        residual: Optional[Tensor] = None,
        inference_params=None,
    ) -> tuple[Tensor, Tensor]:
        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + self.drop_path(hidden_states)
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.float()
        else:
            norm_function = rms_norm_fn if RMSNorm is not None and isinstance(self.norm, RMSNorm) else layer_norm_fn
            if residual is None:
                hidden_states, residual = norm_function(
                    hidden_states,
                    self.norm.weight,
                    self.norm.bias,
                    residual=None,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
            else:
                hidden_states, residual = norm_function(
                    self.drop_path(hidden_states),
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
        return self.mixer(hidden_states, inference_params=inference_params), residual


def _make_mamba_block(
    dim: int,
    layer_index: int,
    ssm_config: Optional[dict],
    norm_epsilon: float,
    drop_path: float,
    rms_norm: bool,
    residual_in_fp32: bool,
) -> MambaBlock:
    if rms_norm and RMSNorm is None:
        raise ImportError("RMSNorm is unavailable. Install the bundled custom mamba-ssm package.")
    mixer_factory = partial(Mamba, layer_idx=layer_index, bimamba_type="v2", **(ssm_config or {}))
    norm_factory = partial(nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon)
    return MambaBlock(
        dim=dim,
        mixer_factory=mixer_factory,
        norm_factory=norm_factory,
        drop_path=drop_path,
        residual_in_fp32=residual_in_fp32,
        fused_add_norm=True,
    )


def _initialize_module(module: nn.Module, depth: int, initializer_range: float = 0.02) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=initializer_range)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

    for name, parameter in module.named_parameters(recurse=False):
        if name in {"out_proj.weight", "fc2.weight"}:
            nn.init.kaiming_uniform_(parameter, a=math.sqrt(5))
            with torch.no_grad():
                parameter.div_(math.sqrt(depth))


class SurvMamba(nn.Module):
    """Multi-grained multimodal Mamba model for discrete survival prediction."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        num_pathway_in_function: Sequence[Sequence[int]],
        embed_dim: int = 512,
        depth: int = 1,
        drop_path_rate: float = 0.1,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = True,
        residual_in_fp32: bool = True,
        ssm_config: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if not num_pathway_in_function or any(not function for function in num_pathway_in_function):
            raise ValueError("num_pathway_in_function must contain at least one pathway for every function.")
        if any(size <= 0 for function in num_pathway_in_function for size in function):
            raise ValueError("Every pathway must contain at least one gene.")

        self.num_pathway_in_function = [list(function) for function in num_pathway_in_function]
        self.residual_in_fp32 = residual_in_fp32
        self.instance_projection = nn.Sequential(nn.Linear(input_size, embed_dim), nn.ReLU())
        self.output_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

        self.pathway_linear_layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.LayerNorm(pathway_size),
                            nn.Linear(pathway_size, embed_dim),
                            nn.ReLU(),
                            nn.Linear(embed_dim, embed_dim),
                            nn.LayerNorm(embed_dim),
                        )
                        for pathway_size in pathway_sizes
                    ]
                )
                for pathway_sizes in self.num_pathway_in_function
            ]
        )

        drop_path_schedule = torch.linspace(0, drop_path_rate, depth).tolist()
        self.layers = nn.ModuleList(
            [
                _make_mamba_block(
                    dim=embed_dim,
                    layer_index=layer_index,
                    ssm_config=ssm_config,
                    norm_epsilon=norm_epsilon,
                    drop_path=drop_path_schedule[layer_index],
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                )
                for layer_index in range(depth)
            ]
        )
        if rms_norm and RMSNorm is None:
            raise ImportError("RMSNorm is unavailable. Install the bundled custom mamba-ssm package.")
        self.final_norm = (nn.LayerNorm if not rms_norm else RMSNorm)(embed_dim, eps=norm_epsilon)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

        self.cross_mamba = Mamba(embed_dim, bimamba_type="v3")
        self.wsi_fusion_norm = nn.LayerNorm(embed_dim)
        self.rna_fusion_norm = nn.LayerNorm(embed_dim)
        self.fusion_weights = nn.Parameter(torch.ones(2))

        self.apply(partial(_initialize_module, depth=depth))

    def _encode_sequence(self, hidden_states: Tensor, inference_params=None) -> Tensor:
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual, inference_params=inference_params)

        norm_function = rms_norm_fn if RMSNorm is not None and isinstance(self.final_norm, RMSNorm) else layer_norm_fn
        return norm_function(
            self.drop_path(hidden_states),
            self.final_norm.weight,
            self.final_norm.bias,
            eps=self.final_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=self.residual_in_fp32,
        )

    def _encode_wsi_regions(self, regions: Sequence[Tensor], inference_params=None) -> tuple[Tensor, Tensor]:
        if not regions:
            raise ValueError("At least one WSI region is required.")

        region_embeddings = []
        for region in regions:
            if region.ndim != 2:
                raise ValueError("Each WSI region must have shape [num_patches, input_size].")
            patch_embeddings = self._encode_sequence(
                self.instance_projection(region.unsqueeze(0)), inference_params=inference_params
            ).mean(dim=1)
            region_embeddings.append(patch_embeddings)

        low_level = torch.cat(region_embeddings, dim=0).unsqueeze(0)
        high_level = self._encode_sequence(low_level, inference_params=inference_params) if low_level.shape[1] > 1 else low_level
        return low_level, self.output_norm(high_level)

    def _encode_rna_functions(self, functions: Sequence[Tensor], inference_params=None) -> tuple[Tensor, Tensor]:
        if len(functions) != len(self.pathway_linear_layers):
            raise ValueError("The number of RNA function groups does not match the pathway specification.")

        function_embeddings = []
        for rna_group, pathway_layers, pathway_sizes in zip(
            functions, self.pathway_linear_layers, self.num_pathway_in_function
        ):
            if rna_group.ndim == 1:
                rna_group = rna_group.unsqueeze(0)
            if rna_group.ndim != 2 or rna_group.shape[-1] != sum(pathway_sizes):
                raise ValueError("An RNA function group does not match its pathway feature dimensions.")

            pathway_tokens = torch.cat(
                [layer(segment) for layer, segment in zip(pathway_layers, torch.split(rna_group, pathway_sizes, dim=-1))],
                dim=1,
            )
            if pathway_tokens.shape[1] > 1:
                function_embeddings.append(self._encode_sequence(pathway_tokens, inference_params=inference_params).mean(dim=1))
            else:
                function_embeddings.append(pathway_tokens.squeeze(0))

        low_level = torch.cat(function_embeddings, dim=0).unsqueeze(0)
        high_level = self._encode_sequence(low_level, inference_params=inference_params)
        return low_level, self.output_norm(high_level)

    def forward(self, wsi_regions: Sequence[Tensor], rna_functions: Sequence[Tensor], inference_params=None) -> dict[str, Tensor]:
        low_wsi, high_wsi = self._encode_wsi_regions(wsi_regions, inference_params=inference_params)
        low_rna, high_rna = self._encode_rna_functions(rna_functions, inference_params=inference_params)

        low_wsi = self.wsi_fusion_norm(low_wsi)
        low_rna = self.rna_fusion_norm(low_rna)
        if low_wsi.shape[1] > 1 and low_rna.shape[1] > 1:
            low_fusion = self.cross_mamba(low_wsi, extra_emb=low_rna)
        else:
            low_fusion = torch.cat([low_wsi, low_rna], dim=1)

        high_wsi = self.wsi_fusion_norm(high_wsi)
        high_rna = self.rna_fusion_norm(high_rna)
        if high_wsi.shape[1] > 1 and high_rna.shape[1] > 1:
            high_fusion = self.cross_mamba(high_wsi, extra_emb=high_rna)
        else:
            high_fusion = torch.cat([high_wsi, high_rna], dim=1)

        weights = torch.softmax(self.fusion_weights, dim=0)
        fused_features = (weights[0] * low_fusion + weights[1] * high_fusion).mean(dim=1)
        hazards = torch.sigmoid(self.classifier(fused_features))
        survival = torch.cumprod(1 - hazards, dim=1)
        return {"hazards": hazards, "survival": survival}


MambaMIL = SurvMamba
