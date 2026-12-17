# Upstream Provenance — `E2: DynaSTar` (`DynaSTar` + `ST_WA`)

- **Baseline ID**: `E2` (`DynaSTar`)
- **Paper Reference**: Hao, S., Wan, H., Guo, S., Wang, H., & Lin, Y. (2026). *DynaSTar: Dynamic Spatio-Temporal Graph Invariant Learning for Out-of-Distribution Traffic Forecasting*. Proceedings of the 35th International Joint Conference on Artificial Intelligence (IJCAI-26), pp. 2662–2670. `DOI: 10.24963/ijcai.2026/296`
- **Official Upstream Repository (`upstream`)**: https://github.com/ShaunHao/dynastar.git
- **Submodule Fork Repository (`origin`)**: https://github.com/SeisoNeko/dynastar.git
- **Pinned Upstream Commit SHA**: `1cfe43026c104e9d88ec7f88ebf07c9d0f50a1ad` (`1cfe4302`)
- **Upstream Commit Date & Message**: `2026-10-25 18:31:29 +0800` — `Add files via upload`
- **Clone & Version-Control Policy**: Retains its own `.git/` directory descended directly from upstream commit `1cfe43026c104e9d88ec7f88ebf07c9d0f50a1ad` so all Task-A modifications and adapter files inside `baseline/dynastar/` are version-controlled independently within this baseline repository rather than flattened into the main repository.

## Preserved Official Architecture & Native Three-Term Loss

From `DynaSTar/DynaSTar.py`, `ST_WA/ST_WA.py`, `ST_WA/attention.py`, and `conf/DynaSTar/config.conf`:

1. **Official `ST_WA` + `DynaSTar` Dimensions**:
   - `lag = 12` consecutive pre-opening days -> exact `12 -> 4 -> 2 -> 1` factorization (`L = 3` active spatio-temporal attention layers with 8-head dense `(N, N)` `SpatialAttention` and 8-head `TemporalAttention`);
   - `channels = 32`, `embed_dim = 32`, `memory_num = 32`, `memory_dim = 32`, `condition_dim = 64`, `skip_layers` width `256` (`node_feat_dim = 3 * 32 = 96`), readout `projections = Linear(256, 512) -> ReLU -> Linear(512, 192)` (`horizon = 96, output_dim = 2`);
   - `momentum = 0.7`, `temperature_gumbel = 10.0` (training Gumbel-Softmax; inference deterministic `threshold = 0.5`), `temperature_contrastive = 1.0`;
   - Preserves 100% dense `(N, N)` prototype matrix `S_proto`, dense 8-head `(N, N)` `SpatialAttention`, and full-node `compute_contrastive_loss` (zero node subsampling or sparse approximation).
2. **Official Three-Term Native Training Objective & Gradient Accumulation**:
   - `L_total = L_pred (Masked MAE) + 0.01 * L_contrastive (InfoNCE) + 1.0 * L_irm (cross-step risk variance)`;
   - `Adam(lr=1e-4)`, `max_grad_norm = 5.0`;
   - Trained with `micro_batch = 2` target days per forward pass (so `len(env_losses) == 2 >= 2` produces non-zero `irm_loss`) x `2` gradient accumulation steps (`effective_batch = 4`, matching `conf/DynaSTar/config.conf` `batch_size = 4`).
   - Scheduled strictly **last (`Stage D`)** inside an isolated fault-tolerant block in the benchmark pipeline.

## Task-A Adaptation Boundary (`task_a_adapter.py`)

- Adds `task_a_adapter.py` implementing `DynaSTarTaskAModel`: replaces transductive fixed-ID node tables (`proxies / mu / logvar`) in `ST_WA` with shared inductive linear projections from `[x_static(G_k)(21), dx_base(21), has_pre_history(1), road_has_sensor(1)]` (`44 -> 32` dims), maintains `S_proto` as a trajectory-local state variable across the 28 post-opening days (expanding newly added stage nodes cleanly from current-step `s` and keeping factual vs counterfactual Twin-Rollout `S_proto` trajectories 100% isolated), and enforces full-closure physical zeroing (`(-norm_mean) / norm_std`).
