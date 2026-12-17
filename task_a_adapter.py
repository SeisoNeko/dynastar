"""Task-A inductive adapter, trajectory-local `S_proto`, and native 3-term loss for `E2: DynaSTar`.

Faithfully implements the official `DynaSTar` + `ST_WA` architecture from
`DynaSTar/DynaSTar.py`, `ST_WA/ST_WA.py`, `ST_WA/attention.py`, and `conf/DynaSTar/config.conf`
(commit `1cfe43026c104e9d88ec7f88ebf07c9d0f50a1ad`, `05` §4.5):
- `lag = 12` consecutive pre-opening calendar days `[d12 .. d1]` -> exact `12 -> 4 -> 2 -> 1`
  factorization (`L = 3` spatio-temporal attention blocks, 8-head dense `(N, N)` `SpatialAttention`
  and 8-head `TemporalAttention` imported directly from upstream `ST_WA/attention.py`);
- `channels = 32`, `embed_dim = 32`, `memory_num = 32`, `memory_dim = 32`, `condition_dim = 64`,
  `skip_layers` width `256` (`node_feat_dim = 3 * 32 = 96`), final readout
  `projections = Linear(256, 512) -> ReLU -> Linear(512, 192)` (`horizon = 96, output_dim = 2`);
- `momentum = 0.7`, `temperature_gumbel = 10.0` (training straight-through binary Gumbel-Softmax;
  inference deterministic `threshold = 0.5`), `temperature_contrastive = 1.0`;
- Minimal inductive projection (`05` §4.5.2): replaces transductive fixed-ID node tables
  (`proxies / mu / logvar`, `32` dims) with shared linear projections from each road's 44-dim
  physical parity vector `[x_static(G_k)(21), dx_base(21), has_pre_history(1), road_has_sensor(1)]`,
  and maintains `S_proto` strictly as a per-scenario 28-day trajectory-local variable (preserving
  top-left memory when a new stage adds road slots and keeping factual vs counterfactual
  Twin-Rollout `S_proto` states 100% isolated);
- Native three-term training objective (`conf/DynaSTar/config.conf` & `Trainer.py`):
  `L_total = L_pred (Masked MAE) + 0.01 * L_contrastive + 1.0 * L_irm`, `Adam(lr=1e-4)`,
  `max_grad_norm = 5.0`, supporting `micro_batch = 2` target days x `accum = 2` steps (`batch_size = 4`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.dynastar.ST_WA.ST_WA import ParameterGenerator
from baseline.dynastar.ST_WA.attention import SpatialAttention, TemporalAttention
from baseline.shared_12day_input import (
    LAG_DAYS_12,
    NUM_CHANNELS_DEFAULT,
    SHARED_12DAY_INPUT_DIM,
    SLOTS_PER_DAY_DEFAULT,
    STAGE_STATIC_PARITY_DIM,
    attach_target_day_conditioners,
    build_stage_node_12day_static_base,
    compute_runtime_stage_age,
    extract_12day_g0_base_tensors,
)


def _reparameterize_safe(mu: torch.Tensor, logvar: torch.Tensor, *, training: bool) -> torch.Tensor:
    """Reparameterize variational memory latent (`mu + eps * std` in `train()`, posterior mean `mu` in `eval()`)."""
    if not training:
        return mu
    std = torch.exp(0.5 * logvar.clamp(min=-10.0, max=10.0))
    return mu + torch.randn_like(std) * std


class InductiveSTWALayer(nn.Module):
    """Official `ST_WA.Layer` with fixed-ID `proxies/mu/logvar` replaced by inductive 44->32 projections (`05` §4.5.2)."""

    def __init__(
        self,
        *,
        input_dim: int = 32,
        cuts: int,
        cut_size: int,
        no_proxies: int = 2,
        memory_size: int = 32,
        dynamic: bool = True,
        static_feat_dim: int = STAGE_STATIC_PARITY_DIM,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.cuts = int(cuts)
        self.cut_size = int(cut_size)
        self.no_proxies = int(no_proxies)
        self.memory_size = int(memory_size)
        self.dynamic = bool(dynamic)

        # Shared inductive linear projections replacing transductive node-ID lookup tables (`05` §4.5.2).
        self.proxy_proj = nn.Linear(static_feat_dim, self.cuts * self.no_proxies * self.input_dim)
        if self.dynamic:
            self.mu_proj = nn.Linear(static_feat_dim, self.memory_size)
            self.logvar_proj = nn.Linear(static_feat_dim, self.memory_size)

        # Unmodified upstream `TemporalAttention`, `SpatialAttention`, `ParameterGenerator`, and `aggregator`.
        self.temporal_att = TemporalAttention(self.input_dim, num_nodes=None, cut_size=self.cut_size)
        self.spatial_att = SpatialAttention(self.input_dim, num_nodes=None)
        self.temporal_parameter_generators = nn.ModuleList(
            [
                ParameterGenerator(
                    memory_size=self.memory_size,
                    input_dim=self.input_dim,
                    output_dim=self.input_dim,
                    num_nodes=None,
                    dynamic=self.dynamic,
                )
                for _ in range(2)
            ]
        )
        self.spatial_parameter_generators = nn.ModuleList(
            [
                ParameterGenerator(
                    memory_size=self.memory_size,
                    input_dim=self.input_dim,
                    output_dim=self.input_dim,
                    num_nodes=None,
                    dynamic=self.dynamic,
                )
                for _ in range(2)
            ]
        )
        self.aggregator = nn.Sequential(
            nn.Linear(self.input_dim, self.input_dim),
            nn.ReLU(),
            nn.Linear(self.input_dim, self.input_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        z_data: torch.Tensor,
        static_44: torch.Tensor,
        *,
        adj_dyna: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, _, num_nodes, _ = x.shape

        if self.dynamic:
            mu_node = self.mu_proj(static_44)          # (N, 32)
            logvar_node = self.logvar_proj(static_44)  # (N, 32)
            z_sample = _reparameterize_safe(mu_node, logvar_node, training=self.training)
            z_eff = z_data + z_sample.unsqueeze(0)     # (B_micro, N, 32)
        else:
            z_eff = z_data

        temporal_parameters = [gen(x, z_eff) for gen in self.temporal_parameter_generators]
        spatial_parameters = [gen(x, z_eff) for gen in self.spatial_parameter_generators]

        # `(N, cuts * no_proxies * 32)` -> `(1, cuts * no_proxies, N, 32)` matching upstream `proxies`.
        proxies_all = (
            self.proxy_proj(static_44)
            .view(num_nodes, self.cuts * self.no_proxies, self.input_dim)
            .permute(1, 0, 2)
            .unsqueeze(0)
        )

        data_concat: List[torch.Tensor] = []
        out: Any = 0
        for i in range(self.cuts):
            t = x[:, i * self.cut_size : (i + 1) * self.cut_size, :, :]
            proxies = proxies_all[:, i * self.no_proxies : (i + 1) * self.no_proxies, :, :]
            proxies = proxies.repeat(batch_size, 1, 1, 1) + out
            t = torch.cat([proxies, t], dim=1)

            out = self.temporal_att(t[:, : self.no_proxies, :, :], t, t, temporal_parameters)
            out = self.spatial_att(out, spatial_parameters, adj_dyna=adj_dyna)
            out = (self.aggregator(out) * out).sum(1, keepdim=True)
            data_concat.append(out)

        return torch.cat(data_concat, dim=1)


class InductiveSTWABackbone(nn.Module):
    """Official `ST_WA` predictor (`lag=12 -> L=3` layers, `channels=32`, `skip=256`, `proj=512->192`)."""

    def __init__(
        self,
        *,
        input_dim: int = SHARED_12DAY_INPUT_DIM,
        output_dim: int = NUM_CHANNELS_DEFAULT,
        channels: int = 32,
        dynamic: bool = True,
        lag: int = LAG_DAYS_12,
        horizon: int = SLOTS_PER_DAY_DEFAULT,
        memory_size: int = 32,
        static_feat_dim: int = STAGE_STATIC_PARITY_DIM,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.channels = int(channels)
        self.dynamic = bool(dynamic)
        self.lag = int(lag)
        self.horizon = int(horizon)
        self.memory_size = int(memory_size)

        self.start_fc = nn.Linear(self.input_dim, self.channels)
        if self.input_dim != 1:
            self.eval_dimin = nn.Linear(self.input_dim, 1)

        # Exact upstream `ST_WA.py:29-46` lag factorization (`12 -> 4 -> 2 -> 1` => `L = 3` active layers).
        rem = self.lag
        cuts_list: List[int] = []
        cut_size_list: List[int] = []
        output_num_list: List[int] = []
        while rem % 5 == 0:
            cut_size_list.append(5)
            cuts_list.append(rem // 5)
            rem //= 5
            output_num_list.append(rem)
        while rem % 3 == 0:
            cut_size_list.append(3)
            cuts_list.append(rem // 3)
            rem //= 3
            output_num_list.append(rem)
        while rem % 2 == 0:
            cut_size_list.append(2)
            cuts_list.append(rem // 2)
            rem //= 2
            output_num_list.append(rem)

        self.layers = nn.ModuleList(
            [
                InductiveSTWALayer(
                    input_dim=self.channels,
                    cuts=cuts,
                    cut_size=cut_size,
                    no_proxies=2,
                    memory_size=self.memory_size,
                    dynamic=self.dynamic,
                    static_feat_dim=static_feat_dim,
                )
                for cuts, cut_size in zip(cuts_list, cut_size_list)
            ]
        )
        self.n_layers = len(self.layers)
        self.skip_layers = nn.ModuleList(
            [nn.Linear(output_num * self.channels, 256) for output_num in output_num_list]
        )
        self.n_skip_layers = len(self.skip_layers)
        self.dim_c_skip_layers = [256] * len(output_num_list)

        self.projections = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, self.horizon * self.output_dim),
        )

        if self.dynamic:
            self.mu_estimator = nn.Sequential(
                nn.Linear(self.lag, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, self.memory_size),
            )
            self.logvar_estimator = nn.Sequential(
                nn.Linear(self.lag, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, self.memory_size),
            )

    def forward(
        self,
        x: torch.Tensor,
        static_44: torch.Tensor,
        *,
        adj_dyna: Optional[torch.Tensor] = None,
        film_modulation: Optional[Tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run `ST_WA` forward returning `(out: (B_micro, 96, N, 2), skip_activations: List[(B_micro, N, 256)])`."""
        if self.dynamic:
            x_dm = self.eval_dimin(x) if x.shape[-1] != 1 else x  # (B_micro, 12, N, 1)
            x_lag = x_dm.transpose(3, 1).squeeze(1)               # (B_micro, N, 12)
            mu = self.mu_estimator(x_lag)
            logvar = self.logvar_estimator(x_lag)
            z_data: Any = _reparameterize_safe(mu, logvar, training=self.training)
        else:
            z_data = 0

        h = self.start_fc(x)  # (B_micro, 12, N, 32)
        batch_size = h.size(0)
        num_nodes = h.size(2)

        skip_sum: Any = 0
        skip_acts: List[torch.Tensor] = []
        for idx, (layer, skip_layer) in enumerate(zip(self.layers, self.skip_layers)):
            h = layer(h, z_data, static_44, adj_dyna=adj_dyna)
            skip_inp = h.transpose(2, 1).reshape(batch_size, num_nodes, -1)
            act = skip_layer(skip_inp)  # (B_micro, N, 256)
            if film_modulation is not None:
                gamma_i = film_modulation[0][idx]
                beta_i = film_modulation[1][idx]
                # Exact upstream `OutputHook._forward_hook` formula (`DynaSTar.py:41`).
                act = act + (gamma_i * act + beta_i)
            skip_acts.append(act)
            skip_sum = skip_sum + act

        out = self.projections(torch.relu(skip_sum))  # (B_micro, N, 192)
        out = out.view(batch_size, num_nodes, self.horizon, self.output_dim).transpose(2, 1).contiguous()
        return out, skip_acts


def compute_masked_irm_loss_from_chunks(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    micro_batch_days: int = 2,
) -> torch.Tensor:
    """Compute cross-step IRM risk variance across `micro_batch_days = 2` day environments (`DynaSTar.py:469`).

    Args:
        pred: `(D, 96, N, 2)` or `(B, K, 96, N, 2)` normalized predictions.
        target: matching target tensor.
        mask: matching observation mask (`1` = valid, `0` = masked).
    """
    dev = pred.device
    dt = pred.dtype
    zero = torch.zeros((), device=dev, dtype=dt)

    if pred.ndim == 4:
        pred_5d = pred.unsqueeze(0)
        tgt_5d = target.unsqueeze(0)
        msk_5d = mask.unsqueeze(0)
    else:
        pred_5d = pred
        tgt_5d = target
        msk_5d = mask

    bsz, k_days, _, _, _ = pred_5d.shape
    irm_terms: List[torch.Tensor] = []

    for b in range(bsz):
        for d0 in range(0, k_days, max(int(micro_batch_days), 1)):
            d1 = min(d0 + max(int(micro_batch_days), 1), k_days)
            if (d1 - d0) < 2:
                continue
            p_sub = pred_5d[b, d0:d1]  # (2, 96, N, 2)
            t_sub = tgt_5d[b, d0:d1]
            m_sub = msk_5d[b, d0:d1]
            m_bool = m_sub > 0.5
            m_f = torch.where(m_bool, m_sub, torch.zeros_like(m_sub))
            abs_err = torch.where(m_bool, (p_sub - t_sub).abs(), torch.zeros_like(p_sub))

            node_denom = m_f.sum(dim=(1, 3))  # (2, N)
            valid_nodes = (node_denom > 0.0).all(dim=0)
            if not bool(valid_nodes.any()):
                continue
            env_losses = (abs_err * m_f).sum(dim=(1, 3)) / node_denom.clamp(min=1.0)
            risk_var = torch.var(env_losses[:, valid_nodes], dim=0, unbiased=False).mean()
            irm_terms.append(risk_var)

    return torch.stack(irm_terms).mean() if irm_terms else zero


class E2DynaSTarNativeLoss(nn.Module):
    """Official three-term `DynaSTar` training loss (`conf/DynaSTar/config.conf` & `Trainer.py`):
    `L_total = L_pred (Masked MAE) + 0.01 * L_contrastive + 1.0 * L_irm`.
    """

    def __init__(
        self,
        *,
        w_contrastive: float = 0.01,
        w_irm: float = 1.0,
        micro_batch_days: int = 2,
    ) -> None:
        super().__init__()
        self.w_contrastive = float(w_contrastive)
        self.w_irm = float(w_irm)
        self.micro_batch_days = int(micro_batch_days)

    def forward(
        self,
        model_out: Mapping[str, Any],
        batch: Mapping[str, Any],
    ) -> Dict[str, torch.Tensor]:
        y_hat: torch.Tensor = model_out["y_hat_norm"]
        target: torch.Tensor = batch["post_target_norm"]
        mask: torch.Tensor = batch["post_mask"]

        dev = y_hat.device
        dt = y_hat.dtype
        zero = torch.zeros((), device=dev, dtype=dt)

        m_bool = mask > 0.5
        m_eff = torch.where(m_bool, mask, torch.zeros_like(mask))
        abs_err = torch.where(m_bool, (y_hat - target).abs(), torch.zeros_like(y_hat))
        denom = m_eff.sum()
        l_pred = (abs_err * m_eff).sum() / denom if float(denom.detach().item()) > 0.0 else zero

        raw_contrastive = model_out.get("contrastive_loss")
        l_contrastive = (
            raw_contrastive.to(device=dev, dtype=dt)
            if isinstance(raw_contrastive, torch.Tensor)
            else zero
        )
        l_irm = compute_masked_irm_loss_from_chunks(
            y_hat, target, mask, micro_batch_days=self.micro_batch_days
        )
        total = l_pred + self.w_contrastive * l_contrastive + self.w_irm * l_irm
        return {
            "loss": total,
            "l_pred": l_pred.detach(),
            "l_traj": l_pred.detach(),
            "contrastive_loss": l_contrastive.detach(),
            "irm_loss": l_irm.detach(),
        }


class DynaSTarTaskAModel(nn.Module):
    """Official `E2: DynaSTar` (`ST_WA` + Memory Prototype `S_proto` + FiLM + InfoNCE/IRM) (`05` §4.5)."""

    CHANNELS_NATIVE: int = 32
    EMBED_DIM_NATIVE: int = 32
    MEMORY_NUM_NATIVE: int = 32
    MEMORY_DIM_NATIVE: int = 32
    CONDITION_DIM_NATIVE: int = 64
    LAG_NATIVE: int = LAG_DAYS_12  # 12 -> L = 3 layers
    MOMENTUM_NATIVE: float = 0.7
    TEMPERATURE_GUMBEL_NATIVE: float = 10.0
    TEMPERATURE_CONTRASTIVE_NATIVE: float = 1.0
    THRESHOLD_NATIVE: float = 0.5
    MICRO_BATCH_DAYS_NATIVE: int = 2
    ACCUM_STEPS_NATIVE: int = 2
    LR_NATIVE: float = 1e-4
    MAX_GRAD_NORM_NATIVE: float = 5.0

    def __init__(
        self,
        *,
        input_dim: int = SHARED_12DAY_INPUT_DIM,
        slots_per_day: int = SLOTS_PER_DAY_DEFAULT,
        num_channels: int = NUM_CHANNELS_DEFAULT,
        micro_batch_days: int = MICRO_BATCH_DAYS_NATIVE,
        momentum: float = MOMENTUM_NATIVE,
        temperature_gumbel: float = TEMPERATURE_GUMBEL_NATIVE,
        temperature_contrastive: float = TEMPERATURE_CONTRASTIVE_NATIVE,
        threshold: float = THRESHOLD_NATIVE,
    ) -> None:
        super().__init__()
        if micro_batch_days < 1:
            raise ValueError(f"micro_batch_days must be >= 1, got {micro_batch_days}.")
        self.input_dim = int(input_dim)
        self.slots_per_day = int(slots_per_day)
        self.num_channels = int(num_channels)
        self.micro_batch_days = int(micro_batch_days)

        self.embed_dim = self.EMBED_DIM_NATIVE
        self.condition_dim = self.CONDITION_DIM_NATIVE
        self.memory_size = self.MEMORY_NUM_NATIVE
        self.memory_dim = self.MEMORY_DIM_NATIVE
        self.momentum = float(momentum)
        self.temperature_gumbel = float(temperature_gumbel)
        self.temperature_contrastive = float(temperature_contrastive)
        self.threshold = float(threshold)

        self.predictor = InductiveSTWABackbone(
            input_dim=self.input_dim,
            output_dim=self.num_channels,
            channels=self.CHANNELS_NATIVE,
            dynamic=True,
            lag=self.LAG_NATIVE,
            horizon=self.slots_per_day,
            memory_size=self.memory_size,
        )
        # Verify official `L = 3` active skip layers (`12 -> 4 -> 2 -> 1`).
        assert self.predictor.n_skip_layers == 3

        self.grad_norm = nn.ModuleList(
            [nn.LayerNorm(d) for d in self.predictor.dim_c_skip_layers]
        )
        self.grad_projector = nn.ModuleList(
            [nn.Linear(d, self.embed_dim) for d in self.predictor.dim_c_skip_layers]
        )
        self.film_gamma = nn.ModuleList(
            [nn.Linear(self.condition_dim, d) for d in self.predictor.dim_c_skip_layers]
        )
        self.film_beta = nn.ModuleList(
            [nn.Linear(self.condition_dim, d) for d in self.predictor.dim_c_skip_layers]
        )

        self.node_feat_dim = self.predictor.n_skip_layers * self.embed_dim  # 3 * 32 = 96

        # Exact upstream `DynaSTar.py:248-280` projections and `32 x 32` memory bank.
        self.condition_projection = nn.Sequential(
            nn.Linear(self.node_feat_dim, self.node_feat_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.node_feat_dim // 4, self.condition_dim),
        )
        self.env_projection = nn.Sequential(
            nn.Linear(self.condition_dim, self.condition_dim // 2),
            nn.ReLU(),
            nn.Linear(self.condition_dim // 2, self.condition_dim // 4),
        )
        self.memory = nn.Parameter(torch.randn(self.memory_size, self.memory_dim))
        self.query_proj = nn.Sequential(
            nn.Linear(self.node_feat_dim, self.node_feat_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.node_feat_dim // 4, self.memory_dim),
        )
        self.key_proj = nn.Linear(self.memory_dim, self.memory_dim)
        self.value_proj = nn.Linear(self.memory_dim, self.memory_dim)
        self.phi = nn.Linear(self.memory_dim, self.memory_dim)
        self.psi = nn.Linear(self.memory_dim, self.memory_dim)

        # Xavier initialization on predictor matching `DynaSTar.py:235-240` (preserving LayerNorm 1/0).
        for name, p in self.predictor.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)

        # Zero-init 1D diurnal waveform adapter + 4 locked city scalars unlocked strictly in `Adapt-Pre` (`01` 1-C).
        self.time_smooth = nn.Conv1d(
            in_channels=self.num_channels,
            out_channels=self.num_channels,
            kernel_size=3,
            padding=1,
        )
        nn.init.zeros_(self.time_smooth.weight)
        nn.init.zeros_(self.time_smooth.bias)

        init_raw_gain = math.log(math.expm1(1.0))
        self.city_scale_raw_gain = nn.Parameter(
            torch.full((self.num_channels,), init_raw_gain, dtype=torch.float32),
            requires_grad=False,
        )
        self.city_scale_bias = nn.Parameter(
            torch.zeros((self.num_channels,), dtype=torch.float32),
            requires_grad=False,
        )

        # Diagnostic trace of last trajectory's final `S_proto` shape/checksum (detached, read-only for tests).
        self.last_trajectory_s_proto_traces: List[torch.Tensor] = []

    def configure_train_freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
        self.city_scale_raw_gain.requires_grad = False
        self.city_scale_bias.requires_grad = False

    def configure_adapt_pre_freeze(self, scope: str = "standard") -> Dict[str, int]:
        """Symmetric `Adapt-Pre` freeze boundary for `E2`: locks `DynaSTar`, adapts waveform + 4 scalars."""
        del scope
        for p in self.parameters():
            p.requires_grad = False

        for _, p in self.named_adapt_pre_trainable_parameters():
            p.requires_grad = True

        for mod in (
            self.predictor.layers,
            self.predictor.skip_layers,
            self.grad_norm,
            self.grad_projector,
            self.film_gamma,
            self.film_beta,
            self.condition_projection,
            self.env_projection,
            self.query_proj,
            self.key_proj,
            self.value_proj,
            self.phi,
            self.psi,
        ):
            for p in mod.parameters():
                assert not p.requires_grad
        assert not self.memory.requires_grad

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}

    def named_adapt_pre_trainable_parameters(
        self, scope: str = "standard"
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        del scope
        if self.predictor.projections[2].bias is not None:
            yield "predictor.projections.2.bias", self.predictor.projections[2].bias
        for name, p in self.time_smooth.named_parameters():
            yield f"time_smooth.{name}", p
        yield "city_scale_raw_gain", self.city_scale_raw_gain
        yield "city_scale_bias", self.city_scale_bias

    def binary_gumbel_softmax(
        self,
        probs: torch.Tensor,
        *,
        temperature: float,
        hard: bool = True,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Official binary Gumbel-Softmax (`DynaSTar.py:505-524`) with clamped log safety."""
        if deterministic:
            return (probs >= self.threshold).to(dtype=probs.dtype)
        eps = 1e-6
        p_safe = probs.clamp(min=eps, max=1.0 - eps)
        binary_logits = torch.stack([torch.log(1.0 - p_safe), torch.log(p_safe)], dim=-1)
        u = torch.rand_like(binary_logits).clamp(min=1e-8, max=1.0 - 1e-6)
        gumbel_noise = -torch.log(-torch.log(u))
        y_soft = F.softmax((binary_logits + gumbel_noise) / max(float(temperature), 1e-3), dim=-1)
        if hard:
            y_hard = torch.argmax(y_soft, dim=-1).to(dtype=y_soft.dtype)
            return y_hard.detach() - y_soft[..., 1].detach() + y_soft[..., 1]
        return y_soft[..., 1]

    def compute_contrastive_loss(
        self,
        condition_vec: torch.Tensor,
        *,
        temperature: float = TEMPERATURE_CONTRASTIVE_NATIVE,
    ) -> torch.Tensor:
        """Official full-node InfoNCE contrastive loss (`DynaSTar.py:441-467`, zero node subsampling)."""
        b_micro, num_nodes, _ = condition_vec.shape
        proj_vec = self.env_projection(condition_vec)  # (B_micro, N, 16)
        proj_dim = proj_vec.shape[-1]
        proj_flat = proj_vec.reshape(b_micro * num_nodes, proj_dim)

        node_ids = torch.arange(num_nodes, device=proj_flat.device).unsqueeze(0).repeat(b_micro, 1)
        node_ids_flat = node_ids.reshape(-1)

        proj_norm = F.normalize(proj_flat, p=2, dim=1, eps=1e-6)
        sim_mat = torch.matmul(proj_norm, proj_norm.t()) / max(float(temperature), 1e-3)
        sim_mat = sim_mat - sim_mat.max(dim=1, keepdim=True).values.detach()

        pos_mask = (node_ids_flat.unsqueeze(1) == node_ids_flat.unsqueeze(0)).to(dtype=sim_mat.dtype)
        exp_sim = torch.exp(sim_mat)
        pos_sums = (exp_sim * pos_mask).sum(dim=1).clamp(min=1e-8)
        neg_sums = exp_sim.sum(dim=1).clamp(min=1e-8)
        return -torch.log(pos_sums / neg_sums).mean()

    @staticmethod
    def _advance_trajectory_s_proto(
        s_proto_prev: Optional[torch.Tensor],
        s_curr: torch.Tensor,
        *,
        momentum: float,
    ) -> torch.Tensor:
        """Update trajectory-local `S_proto` (`05` §4.5.2: expand newly added stage rows/cols from `s_curr`)."""
        if s_proto_prev is None:
            return s_curr
        n_prev = int(s_proto_prev.shape[0])
        n_curr = int(s_curr.shape[0])
        prev_det = s_proto_prev.detach()
        if n_curr == n_prev:
            return (1.0 - momentum) * prev_det + momentum * s_curr
        if n_curr > n_prev:
            blended_tl = (1.0 - momentum) * prev_det + momentum * s_curr[:n_prev, :n_prev]
            s_expanded = s_curr.clone()
            s_expanded[:n_prev, :n_prev] = blended_tl
            return s_expanded
        return (1.0 - momentum) * prev_det[:n_curr, :n_curr] + momentum * s_curr

    def _forward_micro_chunk(
        self,
        x_chunk: torch.Tensor,
        static_44: torch.Tensor,
        s_proto_prev: Optional[torch.Tensor],
        *,
        g_city: torch.Tensor,
        b_city: torch.Tensor,
        zero_norm_b: torch.Tensor,
        closed_sub_days: torch.Tensor,
        compute_contrastive: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Execute one `micro_batch` forward step (`1` or `2` target days within the same stage)."""
        dev = x_chunk.device
        dt = x_chunk.dtype
        d_sub, _, nk, _ = x_chunk.shape

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_f = x_chunk.float()
            s44_f = static_44.float()
            # Pass 1: unmodulated backbone pass to extract multi-scale skip activations.
            _, skip_acts = self.predictor(x_f, s44_f, adj_dyna=None, film_modulation=None)
            scale_embs = [
                self.grad_projector[i](self.grad_norm[i](act))
                for i, act in enumerate(skip_acts)
            ]
            fused_feat = torch.cat(scale_embs, dim=-1)  # (D_sub, N_k, 96)

            # Prototype memory query & dense `(N_k, N_k)` structure update (`DynaSTar.py:326-359`).
            q_mem = self.query_proj(fused_feat.mean(dim=0))  # (N_k, 32)
            k_mem = self.key_proj(self.memory)               # (32, 32)
            v_mem = self.value_proj(self.memory)             # (32, 32)
            attn_w = F.softmax(
                torch.matmul(q_mem, k_mem.transpose(-2, -1)) / math.sqrt(float(self.memory_dim)),
                dim=-1,
            )
            graph_emb = torch.matmul(attn_w, v_mem)          # (N_k, 32)
            s_curr = torch.matmul(
                self.phi(graph_emb), self.psi(graph_emb).transpose(-2, -1)
            )  # (N_k, N_k)

            s_proto = self._advance_trajectory_s_proto(
                s_proto_prev, s_curr, momentum=self.momentum
            )
            probs = torch.sigmoid(s_proto)
            if self.training:
                adj_dyna = self.binary_gumbel_softmax(
                    probs, temperature=self.temperature_gumbel, hard=True, deterministic=False
                )
            else:
                adj_dyna = self.binary_gumbel_softmax(
                    probs,
                    temperature=self.temperature_gumbel,
                    hard=False,
                    deterministic=True,
                )

            # Pass 2: node-specific FiLM modulation + dynamic adjacency `adj_dyna`.
            cond_vec = self.condition_projection(fused_feat)  # (D_sub, N_k, 64)
            gammas = [self.film_gamma[i](cond_vec) for i in range(self.predictor.n_skip_layers)]
            betas = [self.film_beta[i](cond_vec) for i in range(self.predictor.n_skip_layers)]
            out_stwa, _ = self.predictor(
                x_f, s44_f, adj_dyna=adj_dyna, film_modulation=(gammas, betas)
            )  # (D_sub, 96, N_k, 2)

            c_loss = (
                self.compute_contrastive_loss(cond_vec, temperature=self.temperature_contrastive)
                if compute_contrastive
                else None
            )

        # Post-readout zero-init waveform adapter + city affine calibration + §1.1 `V_closed` zeroing.
        raw_curve = out_stwa.to(dtype=dt).permute(0, 2, 1, 3).contiguous()  # (D_sub, N_k, 96, 2)
        flat = raw_curve.reshape(d_sub * nk, self.slots_per_day, self.num_channels).transpose(1, 2)
        smooth = (flat + self.time_smooth(flat)).transpose(1, 2).view(
            d_sub, nk, self.slots_per_day, self.num_channels
        )
        y_sub = smooth.permute(0, 2, 1, 3).contiguous()  # (D_sub, 96, N_k, 2)
        y_sub = (g_city * y_sub + b_city).to(dtype=dt)

        if bool(closed_sub_days.any()):
            closed_4d = closed_sub_days[:, None, :, None]  # (D_sub, 1, N_k, 1)
            z_exp = zero_norm_b.view(1, 1, 1, self.num_channels).expand_as(y_sub)
            y_sub = torch.where(closed_4d, z_exp, y_sub)

        return y_sub, s_proto, c_loss

    @staticmethod
    def _build_chronological_stage_chunks(
        stage_seq: Sequence[int], chunk_size: int
    ) -> List[Tuple[int, List[int]]]:
        """Partition days `0 .. K-1` in chronological order into same-stage chunks of size `<= chunk_size`."""
        chunks: List[Tuple[int, List[int]]] = []
        k_days = len(stage_seq)
        d = 0
        while d < k_days:
            s_id = int(stage_seq[d])
            sub: List[int] = [d]
            d += 1
            while d < k_days and int(stage_seq[d]) == s_id and len(sub) < chunk_size:
                sub.append(d)
                d += 1
            chunks.append((s_id, sub))
        return chunks

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        cache_stage_graphs: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Chronological 28-day rollout with trajectory-local `S_proto` (`05` §4.5.2, zero post-`t_0` leakage)."""
        g0_list = batch["g0_list"]
        stage_graphs_list = batch["stage_graphs_list"]
        stage_for_day = batch["stage_for_day"]
        is_step_shock = batch["is_step_shock"]
        post_dow = batch["post_dow"]

        bsz, k_days = int(stage_for_day.shape[0]), int(stage_for_day.shape[1])
        nmax_pad = int(batch["num_roads_max"].max().item())
        dev = batch["x_full_norm"].device
        dt = batch["x_full_norm"].dtype

        day_seq_g0_list, stats_14d_g0_list, g0_has_sensor = extract_12day_g0_base_tensors(
            batch, lag_days=self.LAG_NATIVE, slots_per_day=self.slots_per_day
        )
        stage_age = compute_runtime_stage_age(stage_for_day)
        stage_cpu = stage_for_day.detach().cpu().tolist()

        g_city = F.softplus(self.city_scale_raw_gain).view(1, 1, 1, self.num_channels).to(
            device=dev, dtype=dt
        )
        b_city = self.city_scale_bias.view(1, 1, 1, self.num_channels).to(device=dev, dtype=dt)
        norm_mean_f = batch["norm_mean"].to(device=dev, dtype=torch.float32)
        norm_std_f = batch["norm_std"].to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        zero_norm = ((-norm_mean_f) / norm_std_f).to(dtype=dt)
        post_closed = batch.get("post_closed_road_mask")

        batch_trajs: List[torch.Tensor] = []
        contrastive_terms: List[torch.Tensor] = []
        s_proto_traces: List[torch.Tensor] = []

        for b in range(bsz):
            day_preds_b: List[Optional[torch.Tensor]] = [None] * k_days
            s_proto_local: Optional[torch.Tensor] = None
            stage_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            chunks = self._build_chronological_stage_chunks(
                stage_cpu[b], self.micro_batch_days
            )

            for s_id, sub_days in chunks:
                if cache_stage_graphs and s_id in stage_cache:
                    base_12_nk, static_44, closed_s = stage_cache[s_id]
                else:
                    gk = stage_graphs_list[b][s_id]
                    base_12_nk, static_44 = build_stage_node_12day_static_base(
                        gk,
                        g0_list[b],
                        day_seq_g0_list[b],
                        stats_14d_g0_list[b],
                        g0_has_sensor[b],
                    )
                    if "is_closed_road" in gk:
                        closed_s = gk["is_closed_road"].to(device=dev) >= 0.5
                    else:
                        closed_s = gk["x_static"][:, 1].to(device=dev) <= 1e-6
                    if cache_stage_graphs:
                        stage_cache[s_id] = (base_12_nk, static_44, closed_s)

                nk = int(base_12_nk.shape[1])
                pad_n = nmax_pad - nk
                x_chunk = attach_target_day_conditioners(
                    base_12_nk,
                    day_indices=sub_days,
                    post_dow_b=post_dow[b],
                    stage_age_b=stage_age[b],
                    is_step_shock_b=is_step_shock[b],
                )
                if post_closed is not None:
                    d_t = torch.tensor(sub_days, device=dev, dtype=torch.long)
                    closed_sub = post_closed[b, d_t, :nk].to(device=dev, dtype=torch.bool)
                else:
                    closed_sub = closed_s.unsqueeze(0).expand(len(sub_days), nk)

                y_sub, s_proto_local, c_loss = self._forward_micro_chunk(
                    x_chunk,
                    static_44,
                    s_proto_local,
                    g_city=g_city,
                    b_city=b_city,
                    zero_norm_b=zero_norm[b],
                    closed_sub_days=closed_sub,
                    compute_contrastive=True,
                )
                if c_loss is not None:
                    contrastive_terms.append(c_loss)
                for idx_local, d_orig in enumerate(sub_days):
                    y_bd = y_sub[idx_local]
                    if pad_n > 0:
                        y_bd = F.pad(y_bd, (0, 0, 0, pad_n))
                    day_preds_b[d_orig] = y_bd

            if s_proto_local is not None:
                s_proto_traces.append(s_proto_local.detach().clone())
            batch_trajs.append(torch.stack([t for t in day_preds_b if t is not None], dim=0))

        y_hat = torch.stack(batch_trajs, dim=0)

        self.last_trajectory_s_proto_traces = s_proto_traces
        mean_contrastive = (
            torch.stack(contrastive_terms).mean().to(dtype=dt)
            if contrastive_terms
            else torch.zeros((), device=dev, dtype=dt)
        )
        return {
            "y_hat_norm": y_hat,
            "y_basis_norm": y_hat,
            "gated_res": torch.zeros_like(y_hat),
            "s_k": torch.ones((bsz, k_days, nmax_pad), device=dev, dtype=dt),
            "contrastive_loss": mean_contrastive,
        }

    def run_microbatch_accumulated_epoch_step(
        self,
        batch: Mapping[str, Any],
        optimizer: torch.optim.Optimizer,
        *,
        w_contrastive: float = 0.01,
        w_irm: float = 1.0,
        micro_batch_days: int = MICRO_BATCH_DAYS_NATIVE,
        accum_steps: int = ACCUM_STEPS_NATIVE,
        max_grad_norm: float = MAX_GRAD_NORM_NATIVE,
        grad_clip_fn: Optional[Callable[[Sequence[nn.Parameter], float], Tuple[bool, float]]] = None,
    ) -> Dict[str, float]:
        """Train on `batch` with `micro_batch = 2` target days x `accum = 2` backward steps (`05` §4.5.3).

        Frees dense `(N, N)` autograd graphs after each 2-day micro-batch while carrying detached
        trajectory-local `S_proto` forward chronologically (`DynaSTar.py:347`), keeping peak VRAM
        ~14x lower than 28-day simultaneous unrolling without any node subsampling or sparse approx.
        """
        self.train()
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        g0_list = batch["g0_list"]
        stage_graphs_list = batch["stage_graphs_list"]
        stage_for_day = batch["stage_for_day"]
        is_step_shock = batch["is_step_shock"]
        post_dow = batch["post_dow"]
        target_all = batch["post_target_norm"]
        mask_all = batch["post_mask"]
        post_closed = batch.get("post_closed_road_mask")

        bsz = int(stage_for_day.shape[0])
        dev = batch["x_full_norm"].device
        dt = batch["x_full_norm"].dtype
        norm_mean_f = batch["norm_mean"].to(device=dev, dtype=torch.float32)
        norm_std_f = batch["norm_std"].to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        zero_norm = ((-norm_mean_f) / norm_std_f).to(dtype=dt)

        stage_age = compute_runtime_stage_age(stage_for_day)
        stage_cpu = stage_for_day.detach().cpu().tolist()

        # Precompute total micro-chunks across the batch so tail remainder scales cleanly.
        plan_per_b: List[List[Tuple[int, List[int]]]] = [
            self._build_chronological_stage_chunks(stage_cpu[b], micro_batch_days)
            for b in range(bsz)
        ]
        total_micro_chunks = sum(len(ch_b) for ch_b in plan_per_b)

        optimizer.zero_grad(set_to_none=True)
        micro_counter = 0
        opt_steps = 0
        skipped_nf = 0
        max_gn = 0.0

        loss_sum = 0.0
        pred_sum = 0.0
        cont_sum = 0.0
        irm_sum = 0.0

        for b in range(bsz):
            s_proto_local: Optional[torch.Tensor] = None
            chunks_b = plan_per_b[b]
            for s_id, sub_days in chunks_b:
                micro_counter += 1
                # Re-extract clean pre-opening views inside each micro-step so autograd graphs stay freed.
                day_seq_g0_list, stats_14d_g0_list, g0_has_sensor = extract_12day_g0_base_tensors(
                    batch, lag_days=self.LAG_NATIVE, slots_per_day=self.slots_per_day
                )
                gk = stage_graphs_list[b][s_id]
                base_12_nk, static_44 = build_stage_node_12day_static_base(
                    gk,
                    g0_list[b],
                    day_seq_g0_list[b],
                    stats_14d_g0_list[b],
                    g0_has_sensor[b],
                )
                nk = int(base_12_nk.shape[1])
                x_chunk = attach_target_day_conditioners(
                    base_12_nk,
                    day_indices=sub_days,
                    post_dow_b=post_dow[b],
                    stage_age_b=stage_age[b],
                    is_step_shock_b=is_step_shock[b],
                )
                if post_closed is not None:
                    d_t = torch.tensor(sub_days, device=dev, dtype=torch.long)
                    closed_sub = post_closed[b, d_t, :nk].to(device=dev, dtype=torch.bool)
                else:
                    if "is_closed_road" in gk:
                        closed_s = gk["is_closed_road"].to(device=dev) >= 0.5
                    else:
                        closed_s = gk["x_static"][:, 1].to(device=dev) <= 1e-6
                    closed_sub = closed_s.unsqueeze(0).expand(len(sub_days), nk)

                g_city = F.softplus(self.city_scale_raw_gain).view(1, 1, 1, self.num_channels).to(
                    device=dev, dtype=dt
                )
                b_city = self.city_scale_bias.view(1, 1, 1, self.num_channels).to(
                    device=dev, dtype=dt
                )

                y_sub, s_proto_next, c_loss = self._forward_micro_chunk(
                    x_chunk,
                    static_44,
                    s_proto_local,
                    g_city=g_city,
                    b_city=b_city,
                    zero_norm_b=zero_norm[b],
                    closed_sub_days=closed_sub,
                    compute_contrastive=True,
                )
                s_proto_local = s_proto_next.detach()

                d_t = torch.tensor(sub_days, device=dev, dtype=torch.long)
                tgt_sub = target_all[b, d_t, :, :nk, :]
                msk_sub = mask_all[b, d_t, :, :nk, :]

                m_bool = msk_sub > 0.5
                m_eff = torch.where(m_bool, msk_sub, torch.zeros_like(msk_sub))
                abs_err = torch.where(m_bool, (y_sub - tgt_sub).abs(), torch.zeros_like(y_sub))
                denom = m_eff.sum()
                l_pred = (
                    (abs_err * m_eff).sum() / denom
                    if float(denom.detach().item()) > 0.0
                    else torch.zeros((), device=dev, dtype=dt)
                )
                l_cont = c_loss if c_loss is not None else torch.zeros((), device=dev, dtype=dt)
                l_irm = compute_masked_irm_loss_from_chunks(
                    y_sub, tgt_sub, msk_sub, micro_batch_days=len(sub_days)
                )
                loss_micro = l_pred + float(w_contrastive) * l_cont + float(w_irm) * l_irm

                # Determine current accumulation window size (`accum_steps`, or smaller tail window).
                rem_in_window = ((micro_counter - 1) % accum_steps) + 1
                is_boundary = (micro_counter % accum_steps == 0) or (
                    micro_counter == total_micro_chunks
                )
                window_denom = (
                    float(accum_steps)
                    if (micro_counter - rem_in_window + accum_steps) <= total_micro_chunks
                    else float(total_micro_chunks - (micro_counter - rem_in_window))
                )
                (loss_micro / max(window_denom, 1.0)).backward()

                loss_sum += float(loss_micro.detach().item())
                pred_sum += float(l_pred.detach().item())
                cont_sum += float(l_cont.detach().item())
                irm_sum += float(l_irm.detach().item())

                if is_boundary:
                    if grad_clip_fn is not None:
                        is_fin, gn = grad_clip_fn(trainable_params, float(max_grad_norm))
                    else:
                        gn = float(
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, float(max_grad_norm)
                            ).item()
                        )
                        is_fin = math.isfinite(gn)
                    if is_fin:
                        max_gn = max(max_gn, gn)
                        optimizer.step()
                        opt_steps += 1
                    else:
                        skipped_nf += 1
                    optimizer.zero_grad(set_to_none=True)

        div = float(max(total_micro_chunks, 1))
        return {
            "loss": loss_sum / div,
            "l_pred": pred_sum / div,
            "contrastive_loss": cont_sum / div,
            "irm_loss": irm_sum / div,
            "optimizer_steps": float(opt_steps),
            "skipped_nonfinite_steps": float(skipped_nf),
            "max_grad_norm": max_gn,
        }
