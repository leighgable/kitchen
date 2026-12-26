# V36: integrating the v35 driver techniques into the core API

Status: plan (approved techniques from `~/.local/share/llung/runs/mux-cmhc-toy64-v35/driver.py`,
~1830 lines, run finished — see its `NOTES.md`).

Goal: express the whole v35 two-phase looping-latent run as ONE `config.yaml`
launched by `core/cli.py`, with zero driver code in the run dir. New runs go
back to `cli.py new <run> --model ... --set ...` + `cli.py launch`.

## Feasibility verdict: YES

Why it fits the existing design rather than fighting it:

1. `core/train.py` already defines the escape hatch this needs: the model
   plug-in's `training_loss(x, y) -> (loss, parts)` hook — "for models whose
   objective is not a function of one forward output (e.g. LatentLM's MUX
   loss: a latent loop, a discrete pass, several terms)". The v35 phase-2
   composite (mux + answer-KL + cosine/content hinges + NextLat + JEPA +
   NTP-on-view-b + SADL + uniformity) is exactly such an objective. The
   engine's step loop (`run_pretrain`) does not change at all for the loss.
2. `task.sample(n, step)` is deterministic in `step`, and `merge_config`
   keeps unknown keys. A phase-aware task can serve mux windows in phase 1
   and JEPA pair batches in phase 2 from the SAME loop. The engine never
   learns what a "phase" is.
3. Everything v35-specific (whitener, RouterCenter, EntropyProbe, probes,
   heads, SADL) is plain torch code that can live in `experiments/models/`
   library modules, referenced by factory strings the config already
   supports (`file.py:Name` resolved against the config dir + experiments/).

The genuine gaps are all GENERIC trainer mechanics that the engine lacks
today — none of them are v35-shaped:

| # | Gap in core today | v35 need |
|---|---|---|
| G1 | One optimizer, single param group (`make_optimizer`) | 6 groups with per-group `weight_decay` + `lr_mult` (fb 0.3x, router no-wd, heads 0.05 wd) |
| G2 | LR schedule is one global curve (`lr_at`) | cosine that RESETS per K block (`P2_LR_PER_BLOCK`) |
| G3 | No resume at all (`RunDirInUse`: "resuming a run is not supported") | `resume.pt` state restore incl. optimizer, EMA buffers, JEPA queues, row continuation |
| G4 | No step/chunk budget | `V35_MAXSTEPS` chunked stop so the 900 s sandbox watchdog survives (3 chunks in v35) |
| G5 | No abort guards | router-lock (H<0.02 ×20), grad-spike (rolling median >120, hard 600), clock (cos_lag2>0.8 ×20) |
| G6 | No label smoothing | `F.cross_entropy` monkey-patch gated to phase 2 |
| G7 | Checkpoint saves only `model.state_dict()` | whitener mu/C/W/count/dmu, RouterCenter mu/mu_s, q_t/q_p queues (non-parameter state) |
| G8 | No per-step context into the model | engine must tell the model the live K, block index, fast-warm flag (LOOP_K/FAST_WARM globals in v35) |
| G9 | `check()`/`evaluate()` assume one fixed `task.val` | v35 validates BOTH mux val loss AND JEPA val pairs + probes |
| G10 | `claim_run_dir` forbids reuse | explicit `resume: true` must reuse in place without wiping verdicts of finished runs |

## Design principles (kept from RESEARCH-HARNESS-PLAN.md 1.1)

- The engine stays architecture-agnostic. All looping-latent specifics live
  in plug-in files under `experiments/models/` + one task file. Engine
  additions are reusable trainer features, useful for any future model.
- Backward compatibility: every existing config, run dir, and test keeps
  working. New keys are optional; defaults reproduce today's behavior.
- Determinism: same config + same run dir reproduces the run (v35's
  per-step `batch_idx` generator discipline moves into the task).

## Comments from a Human
I am planning on scaling my architecture up from ~ 11 million to ~ 50 million parameters. I am
dropping JEPA for the NTP pretraining phase. Then I will divide phase 2 into Phase 2a JEPA with the approach that seems to be working in v35, and Phase 2b Self-Distillation. As part of scaling it up, I will need "windowed backprop" expecially when k = 8. See llung/experiments/models/windowed_backprop.py . 

## Revision 1 (incorporating the human comments)

1. **Three phases, not two**: P1 = pure NTP pretraining (NO JEPA heads —
   the heads are built lazily at the P1→P2a boundary, so a 50M-param P1
   pays nothing for them); P2a = JEPA (v35 approach); P2b =
   self-distillation. The engine's block machinery (P1 below) must
   therefore address blocks by NAME (`ntp`, `jepa:<K blocks>`,
   `distill`), not only by K, and the model's context hook receives the
   phase name. The `loop.blocks` schema entry becomes `phases:`.
2. **Windowed backprop** (`experiments/models/windowed_backprop.py`):
   `run_k_loop_windowed_bp` (detach prefix + activation checkpointing on
   the last `bp_window` transitions) and `chunked_ce_loss` (vocab-sized
   logits are the 50M-param VRAM wall) are adopted as the K≥8 execution
   path in P7 (`models/mux_loop.py`). The engine stays unaware — it is a
   model-internal strategy selected by config (`loop.windowed_bp: {bp_window, use_ckpt, chunk}`).
   P2b (self-distill) reuses the same windowed loop for the student.
3. **Scale discipline (50M)**: no per-step `named_parameters()` scans
   anywhere in the loop (v35's driver does several); param-group matching
   runs ONCE at optimizer construction (P0 below). Grad accumulation
   (`train.grad_accum`) is the primary large-batch tool; `chunked_ce_loss`
   caps logits memory.

## Phase status

- **P0 — DONE** (param groups + label smoothing, `core/train.py` +
  `core/tests/test_param_groups.py`, 9 tests; full suite 111 passed).
  Deviations from the original P0 text: none functional; the lr_mult is
  stored on the optimizer group and applied where the engine sets lr.
- **P1 — DONE** (phase/block curriculum hooks, `core/train.py` +
  `core/tests/test_phases.py`, 12 tests; full suite 122 passed).
  Implementation notes: `train.phases` entries are `{name, lr, steps}` or
  `{name, lr, blocks: [[K, steps], ...]}` plus optional per-phase
  `warmup_steps` / `lr_schedule` / `fast_warm_steps`; the engine calls
  `model.set_loop_context(phase=, k=, block=, block_steps=, fast_warm=)`
  before every step (hook optional, engine interprets nothing); rows carry
  `step/phase/K` columns; `check()` runs one labeled dry forward+backward
  per block (`train step [<name> k=<K>]:`). Only pretrain mode accepts
  phases (ga/rl raise in `load_config`).
- **P2 — DONE** (aux state + resume + chunked stop, `core/train.py`,
  `core/cli.py`, `core/monitor.py` + `core/tests/test_resume.py`, 9 tests;
  full suite 131 passed). Implementation notes: checkpoints now carry
  `optimizer` / `rng` (torch + numpy-as-bytes + python; weights_only-safe)
  / versioned `aux` (model `save_aux()`/`load_aux()` hooks; version
  mismatch warns + cold-starts). `train.chunk_steps` (env
  `LLUNG_CHUNK_STEPS` wins) budgets a process: snapshot + `CHUNKED`
  marker + exit 2, no verdict; `cli.py resume` (and `launch` on a
  CHUNKED run) continues mid-block exactly. `metrics.csv` appends with
  (phase, K, step) dedupe; a header mismatch between chunks is a
  `ResumeError`, not a silent append. `ResumeError` propagates (user
  error, no FAILED sentinel). `monitor.run_state` knows CHUNKED;
  `cli.py status` prints the resume hint. Verified: a chunked-then-resumed
  run reproduces the uninterrupted run bit-for-bit (modulo a probe
  counter that intentionally counts per-process init replays).
- **P3 — DONE** (config-driven guards, `core/train.py` +
  `core/tests/test_guards.py`, 13 tests; full suite 144 passed).
  Implementation notes: `train.guards: [{metric, above|below, streak,
  window, abort}]`, checked inside `Runner.log` after the row lands (all
  modes covered). `window: N` judges the rolling median of the last N
  values, only once the window is full (v35's gn_med20 semantics);
  `streak` counts consecutive violations. Trips raise `GuardTrip` whose
  message starts with `abort`, so FAILED greps find it. Guard state
  (streaks + window histories) rides in checkpoints and is restored on
  resume — a chunked run does not lose a 19-step violation count at a
  chunk boundary. Unknown metrics / malformed guards fail loudly in
  `load_config`, at `Runner` init, and as warnings in `check()`. This is
  the generic replacement for v35's ~60 lines of bespoke
  lock/spike/clock streak logic.
- **P4 — DONE** (loop rig library, `experiments/models/looprig.py` +
  `experiments/models/tests/test_looprig.py`). The v2-v16 machinery has
  one reviewed implementation: `LoopRig(model, cfg)` installs in the only
  safe order (whitener -> stream_embed -> router_center LAST, v15);
  `set_context(k, fast_warm, tau)` carries the per-step engine context;
  `save_aux`/`load_aux` integrate with the P2 engine checkpoints;
  `guard_liveness(step)` is the built-in v15 no-op guard; `make_teacher`
  is the frozen phase-1 self with the deepcopy/hook-strip/frozen-install
  discipline in one place; `whiten.warmup` replaces the driver's inline
  warmup loop. Every knob defaults to the v35 value (router_gap 2.0,
  whiten sigma 0.035 / shrink 0.2 / refresh 10, mann gamma 0.5 /
  beta_content 0.8, stream_embed boundary-only/zero-mean/1-sqrt(K),
  stream_dc alpha 0.7, fast_warm_mom 0.15).
- **P5 — DONE** (heads, `experiments/models/jepa_pair.py` +
  `experiments/models/nextlat_simplicial.py`). PairedQueryJEPAHead math
  unchanged (running-std buffers, symmetric un-detached views, negative
  queue, v35 uniformity term, SADL `parts`). NextLat head unchanged
  (e-prop D update, spectral cap 1.2); B1/B2/cov load through the
  `nextlat_from_microns` FACTORY (config path), never at import time.
  JEPA queue/std buffers are registered -> engine state_dict covers them
  (v35's q_t/q_p resume fix is moot under load_state_dict). SADL reuses
  the existing `models/sadl.py`. 7 smoke tests (install+step, context
  plumbing, liveness guard trip, aux round-trip, frozen teacher, JEPA
  train/eval/queue, NextLat e-prop/cap); suites: 224 passed (3 pre-existing
  failures in models/tests unrelated to this work).
- P6 — DONE (`experiments/tasks/matched_code.py`, the v35 data side: codeparrot
  memmap windows, pre-tokenized JEPA pairs, v34 hard-negative batches,
  valid-code NTP coupling view, baselines/pools, within-view probes;
  `val = (val_windows, self)` -- the task itself rides as y, the probe
  channel for the custom-loss model).
- **P7 — DONE** (`experiments/models/mux_loop.py`, MuxLM + rig + JEPA/
  NextLat heads as ONE nn.Module; phase dispatch in `training_loss`:
  plain tensor = ntp (chunked CE when `heads.chunk > 0` -- the 50M vocab
  wall, Rev 1.2), dict = the loop composite; `distill` phase = v35
  composite minus JEPA). 4 integration tests incl. the money test: a
  chunked-then-resumed 3-phase run reproduces the uninterrupted run
  BIT-FOR-BIT on every column that feeds the weights.

  Bugs found by that test and fixed (each a general lesson):
  1. **Engine (P1) latent bug**: `run_phases` read the label-smoothing
     gate BEFORE `set_loop_context` -- the gate lagged one phase, and a
     resumed process (fresh model, default phase) smoothed the wrong
     steps. Fixed (hook first, gate after) + regression test
     (`SmoothingProbe`).
  2. **Per-process dry calls must be side-effect-free**: the engine's
     `train_part_names` probe runs train-mode with grad DISABLED once per
     process; the JEPA head (dropout + queue + running stats) and the
     NextLat e-prop `D` update (a buffer) both mutated state. Guarded by
     `torch.is_grad_enabled()` -- a chunked run gets one dry call per
     process vs one per run.
  3. **The teacher must ride through checkpoints**: a resume PAST the
     warmup step rebuilt no teacher (KL silently 0). `save_aux` now
     carries the teacher's params AND its frozen rig tensors (the
     whitener lives in closures, outside state_dict); `load_aux`
     rebuilds and overwrites. Cost: checkpoints double in size once the
     teacher exists (candidate for future engine sidecar support).
  4. v35's q_t/q_p queue-shape resume fix is NOT moot under
     `load_state_dict` (contradicting the P5 note) -- the resize lives in
     `MuxLoop.load_state_dict`.
  5. The teacher deepcopy is stored via `self.__dict__` (not registered)
     so it never enters state_dict on its own.

  Known accepted deviations: head parameters are built eagerly (Rev 1.1
  asked for lazy) because engine param-group validation happens once at
  optimizer construction -- but they receive no gradients during the ntp
  phase (AdamW skips grad-None params), so phase 1 is optimization-wise
  head-free. Probe-replay columns (val_jepa_*, margins, AUC) refresh at
  chunk-boundary-dependent times and legitimately differ across
  chunkings -- display only; excluded from the bit-for-bit assertion.
  Suites: 229 passed (3 pre-existing models/tests failures unrelated).
- **P8 — DONE** (parity validated; report at
  `runs/mux-cmhc-toy64-v36-p2/PARITY.md`, configs at
  `experiments/configs/mux-cmhc-toy64-v36-{p1,p2}.yaml`, compare script
  beside the report). **VERDICT: PASS (trend parity).** Two-config
  discipline (P1 ntp-only, P2 warm-starts via `init.checkpoint`) mirrors
  v35's phase1.pt hand-off exactly, including the P1/P2 optimizer-group
  split v35 had. Landmarks: val_jepa_r1 crosses 0.5 at v35 step 475 / v36
  450; hard32 >= 0.7 at 500 / 500; margin crosses 0 at 450 / 450;
  null_cos < 0.05 at 570 / 575 -- all within one probe interval. K=4
  block val_r1 tracks v35 slightly above (0.20->0.88 vs 0.11->0.83);
  routing health in family (H 0.64, cf 0.33, erank 0.50, gn max 60).
  Finding: the v35 K=8 snap-back did NOT recur in v36 (0.859 -> 0.875,
  null_cos 0.023 vs v35's 0.797 -> 0.703 / 0.448) -- flag for the next
  experiment: either GPU-chaos luck or a real effect of the engine's
  per-step semantics; re-run K=8 longer per the v35 NOTES plan.
  Also established: GPU training here is nondeterministic run-to-run
  (identical config diverges from step 1 -- backward atomics), so
  weight-level parity is not a meaningful bar anywhere in this harness.

  P8 hardened the engine further (each found by the real run):
  - `train.betas` (v35's AdamW used (0.9, 0.95)).
  - `lr_at` coerced to float -- `np.cos` made optimizer lr an
    np.float64, breaking weights_only warm-start loads.
  - `load_weights` falls back to weights_only=False for engine
    checkpoints (they legitimately carry rng/aux extras).
  - `apply_init` skips data_ptr on sparse tensors (NextLat B1/B2).
  - chunk_stop never fires on the final step (P1 wrote CHUNKED instead
    of DONE at exactly the budget boundary).
  - `LoopRig.to` moves the whitener's `dev` (CPU->CUDA bug).
  - Guard metric names are row columns: `train_H_latent`, not
    `H_latent`.
  - The v36 parity configs are host-bound; test_configs.py excludes them
    from the image-portability rules (validated by PARITY.md instead).
- **P9 — DONE**: V35_FIXES.md epilogue (driver retired, techniques live
  in the core path); RESEARCH-HARNESS-PLAN.md 1.1 documents every new
  engine key; plan file marks P0-P9 complete. Suites: 230 passed (3
  pre-existing models/tests failures unrelated).

## New config schema (what `cli.py new` should be able to write)

```yaml
seed: 0
mode: pretrain                     # engine mode; the hook model drives the rest
device: auto
model:
  factory: models/mux_loop.py:MuxLoop      # MuxLM + heads + rig, one module
  d_model: 256
  n_heads: 4
  d_ff: 512
  n_layers: 4
  # ... (today's MuxLM kwargs pass through verbatim)
  loop:
    bptt: 4                        # was BPTT
    gamma_early: 0.5               # was GAMMA_EARLY/LATE
    gamma_late: 0.9
    tau: [1.0, 1.0]                # was TAU_START/END (anneal over P2)
    router_gap: 2.0                # was reinit_router(ROUTER_GAP)
    windowed_bp: {bp_window: 2, use_ckpt: true, chunk: 128}  # K>=8 path (Rev 1.2)
    mann: {gamma: 0.5, beta_content: 0.8, selective: true}
    whiten: {eps: 0.05, mom: 0.05, refresh: 10, warmup: 40,
             shrink: 0.2, sigma: 0.035, gain_cap: 2.0}
    stream_embed: {boundary_only: true, zero_mean: true,
                   init_scale: 0.02, inv_sqrt_k: true}
    stream_dc: {alpha: 0.7, mom: 0.05}
    fast_warm: {mom: 0.15, steps: 30}
  heads:
    jepa: {proj_dim: 128, n_heads: 4, dropout: 0.2, queue: 128,
           w: 0.5, ntp_w: 0.1, unif_w: 0.05, seq: 96, bptt_loop: 2,
           data: runs/data/alpha_jepa_delex, ntp_data: runs/data/alpha_jepa}
    nextlat: {n_nodes: 256, k_latent: 64, mux_width: 4, dt: 0.15,
              eprop_lr: 2e-4, kl_weight: 0.5, w: 0.1,
              microns: runs/mock_microns}
    sadl: {w: 0.0, alpha: 0.8, gamma: 9.0, rho: 1e-2,
           s_clip: 4.0, q_floor: 0.25, per_view: true}
task:
  factory: tasks/matched_code.py:MatchedCode
  data: runs/data/codeparrot       # memmap train.bin/val.bin + meta.json
  seq: 128
  lq: 64
  lt: 56
  la: 4
  n_train: 2048
  n_val: 64
  batch_size: 16
  hard_batches: runs/data/alpha_jepa_delex/hard_batches.npy
  within_view: runs/data/jepa_pairs_v32/within_view.npz
train:
  epochs: 400                       # phase 1 (NTP) steps
  batch_size: 16
  optimizer: adamw
  lr: 3e-4                          # phase-1 lr (LR1)
  lr2: 1e-4                         # phase-2 lr (LR2)
  lr_schedule: cosine
  warmup_steps: 20
  grad_clip: 1.0
  label_smoothing: 0.05             # G6, applied in phase >= 2 only
  param_groups:                     # G1
    - {match: "feedback.*", weight_decay: 0.05, lr_mult: 0.3}
    - {match: "residual.stream_embed", weight_decay: 0.01, lr_mult: 1.0}
    - {match: "*dynamic_alpha_fn|*residual_scale", weight_decay: 0.0}
    - {match: "jepa.*", weight_decay: 0.05}
    - {match: "*", weight_decay: 0.01}
  # G2/G8 + Rev 1.1: the named phase curriculum. `ntp` runs the plain
  # forward/CE path (no heads built); `jepa` takes K blocks; `distill`
  # is P2b self-distillation against the frozen P1 copy.
  phases:
    - {name: ntp, steps: 400, lr: 3e-4}
    - {name: jepa, lr: 1e-4, blocks: [[4, 170], [8, 20]]}
    - {name: distill, steps: 100, lr: 1e-4, teacher: phase1}
  guards:                           # G5
    - {metric: H_latent, below: 0.02, streak: 20, abort: "ROUTER LOCKED"}
    - {metric: gn_med20, above: 120, abort: "GRADIENT SPIKES"}
    - {metric: grad_norm, above: 600, abort: "GRADIENT BLOW-UP"}
    - {metric: cos_lag2, above: 0.8, streak: 20, abort: "CLOCK (2-cycle)"}
  chunk_steps: 0                    # G4: 0 = off; >0 = snapshot+stop at N steps
  probe_every: 25
  checkpoint_every: 5
init:
  tok_emb_scale: 0.02               # the tied-embedding rescale fix, config-driven
monitor: {}                         # watch val_r1_hard32, val_margin_mean, ...
```

Unknown keys are already kept by `merge_config`, so this schema extends
today's without breaking anything.

## Implementation phases

Each phase is one commit, independently testable, in dependency order.

### P0 — Engine: optimizer groups + label smoothing (G1, G6) — DONE

`core/train.py`:
- `make_optimizer(params, tr)` → `make_optimizer(named_params, tr)`: build
  groups from `tr["param_groups"]` (glob match on parameter NAME, first
  match wins, fallback `*` group). Validate every pattern matches ≥1
  parameter and every parameter lands in a group — a typo'd pattern fails
  loudly in `cli.py check`, not silently in training. `lr_mult` stored on
  the group and applied where the engine sets `group["lr"]`.
- Label smoothing: `tr["label_smoothing"]` (default 0) installs the gated
  `F.cross_entropy` wrapper for the run duration (context manager in
  `execute`, active only when the model opts in via a
  `label_smoothing_phases` attribute — the hook model sets `>= 2`; keeps
  phase 1 / eval clean exactly like `LS_CURRENT`). Removes the driver's
  module-level monkey-patch.
- Tests: group construction incl. unmatched-pattern error; smoothing gated
  off in phase 1.

### P1 — Engine: phase/block curriculum hooks (G2, G8, Rev 1.1)

- Config `train.phases`: a list of named phases. An `ntp`-style phase has
  `{name, steps, lr}`; a `jepa`-style phase has `{name, lr, blocks:
  [[K, steps], ...]}`. Before each step the engine calls the model hook
  (if present) with the full context:
  `model.set_loop_context(phase=<name>, k=K, block=j, block_steps=nsteps,
  fast_warm=bool)` — and the LR schedule resets per block when the phase
  says so (v35's `P2_LR_PER_BLOCK`; cosine within each K stage).
- Engine stays dumb: it does not know what K means; it only enumerates
  blocks and passes context. The model decides everything else.
- `cli.py check` runs one dry step per declared block (fail fast at every
  curriculum stage, not just K=4).
- Tests: per-block LR curve equals v35's `lr_at(j, nsteps, LR2)`; context
  hook called with the right sequence.

### P2 — Engine: aux state + resume + chunked stop (G3, G4, G7, G10)

The biggest engine change; do it before any model port so the port
validates against real resume.

- Checkpoint format v2: `{"model", "opt", "step", "config", "aux"}` where
  `aux = model.save_aux()` when the hook exists (whitener/router/queue
  state lives there, NOT in the engine). `load` restores via
  `model.load_aux(aux)`. Buffers that are registered on nn.Modules already
  ride along in `state_dict` — the aux hook is only for python-side state
  (v35's `FeedbackWhitener`, `RouterCenter`, growable queues).
- `train.execute(..., resume: bool)`: when the run dir holds
  `checkpoints/latest.pt` and `resume: true`, continue at `step` with the
  stored optimizer + aux state instead of failing `RunDirInUse`. Sentinels:
  DONE/FAILED are only cleared at the START of a fresh run or an explicit
  resume — never by accident. Metrics rows: append, don't truncate; engine
  dedupes on (step, phase, K) at load (v35 csv had 9 duplicate chunk rows —
  that bug becomes impossible).
- `chunk_steps: N` (or env `LLUNG_CHUNK_STEPS`): at step ≥ N the engine
  snapshots, writes NO sentinel, prints `CHUNK STOP`, exits 2.
  `cli.py launch` treats exit 2 as "continue me": relaunch with
  `resume: true` (this is exactly v35's `_V35ChunkStop` + `V35_RESUME`,
  made generic). This is what makes 900 s-watchdog agent runs survivable
  without bespoke driver code.
- `cli.py`: add `resume RUN` command (fail if the run is RUNNING or has
  DONE). `status` shows "chunked, N steps done, resume to continue".
- Tests: full cycle — run 3 steps with chunk_steps=2 → exit 2, no
  sentinel; resume → completes; metrics.csv has no duplicate rows; aux
  state round-trips.

### P3 — Engine: guards (G5)

- After each `r.log(row)`: evaluate `tr["guards"]`. Each guard is
  `{metric, above|below, streak, window?, abort}`. Optional `window: N`
  uses a rolling median over the last N rows (the v35 `gn_med20` case);
  otherwise the raw value. Streak counted on consecutive violations; abort
  raises a named `GuardTrip` so FAILED carries "GRADIENT SPIKES: ..." like
  v35's messages. A guard on a metric the run doesn't log fails `check()`.
- This deletes ~60 lines of bespoke streak logic from the driver.
- Tests: each guard shape trips at the right step with the right name.

### P4 — Library: the loop rig (`experiments/models/looprig.py`)

Refactor the v13–v16 machinery OUT of the driver into one install-order-
safe module, keeping every measured lesson as a runtime assert:

- `FeedbackWhitener` (v4–v8 fixes: batch-independent running stats,
  trace-normalised W, sigma baked into buffer, detached bounded trim,
  frozen_copy discipline).
- `RouterCenter` (v14–v16: router-input EMA + per-sublayer/per-step
  stream-DC contraction; the v14 silent no-op becomes an assert:
  install LAST, liveness counters must advance every step — v35's
  `rc_upd_step`/`sc_upd_step` RuntimeError guards move inside).
- `EntropyProbe` (router entropy + pre-softmax logit capture + v14
  token-conditional routing stats).
- `install_stream_embed_scale` (v11: boundary-only, zero-mean,
  gain-capped, 1/sqrt(K)).
- `reinit_router` (v13: gap-2 static bias so the dynamic term routes).
- One entry point: `install_loop_rig(model, cfg: LoopCfg) -> LoopRig`
  that installs in the ONLY safe order (whitener → stream_embed →
  router_center LAST), wires the per-pass reset wrappers exactly once, and
  returns a handle exposing `set_context(k, fast_warm)`, `summary(K)`,
  `logit_stats()`, `router_stats()`, `frozen_copy_for(teacher)`.
- The teacher hand-off (deepcopy + strip copied hooks + frozen
  whitener/router installs + own trunk counter) becomes
  `rig.make_teacher(model)` — the fragilest part of the driver gets one
  reviewed implementation instead of being re-derived per run.
- The probe guards (liveness, frozen-mu) run inside the rig every step;
  config `loop.rig_checks: true` (default) — no opt-out in agent runs.

### P5 — Library: the three heads (`experiments/models/`)

- `jepa_pair.py`: `LearnedQueryPool` + `PairedQueryJEPAHead` (running
  standardisation buffers, symmetric un-detached views, negative queue,
  v35 uniformity term) — unchanged math, config-driven dims. Queue
  buffers implement `save_aux`/`load_aux` (v35's q_t/q_p shape-mismatch
  resume fix becomes a `resize_` in `load_aux`).
- `nextlat_simplicial.py`: `NextLatSimplicialHead` with e-prop D update
  and spectral-norm cap; B1/B2/cov loaded from `heads.nextlat.microns`
  paths by the FACTORY (not at module import — the driver loads npys at
  import time, which breaks `cli.py check` portability).
- SADL: reuse existing `experiments/models/sadl.py` (`sadl_v30` wrapper
  moves next to it as `sadl_pair_loss`).

### P6 — Task: `experiments/tasks/matched_code.py:MatchedCode`

One task object owning all three datasets (they share the run dir):
- codeparrot memmap windows → `mux_batch` dicts (phase 1: plain windows;
  phase 2: q/trace/answer) — mirrors `tasks.py:TokenStream`'s memmap
  discipline.
- pre-tokenized JEPA pair npz + hard_batches.npy (structural
  hard-negative batching, v34) + de-lex/valid-code split (v34).
- within-view probe pairs (v32) + offline baselines json (lexical /
  length / skeleton / de-lex), loaded once, exposed as constant metrics so
  every row carries the falsifiability floor.
- `sample(n, step)`: deterministic per-step index generator (v35's
  `batch_idx`); phase 1 returns windows, phase 2 returns mux dicts +
  jepa batches (task reads `model`-side phase from the same
  `phase2.start_step` config — pass the whole task section its keys, it
  already gets them).
- `metrics(out, y)` stays minimal; the expensive probes (within-view
  ridge/cosine r1, hard pools, margin/AUC/null-cos) run inside the
  MODEL's eval parts at `probe_every` cadence (they need the heads and the
  loop — engine's `task.metrics` only sees plain forward outputs).

### P7 — Model glue: `experiments/models/mux_loop.py:MuxLoop`

A single `nn.Module` factory returning MuxLM with everything attached, so
`state_dict()` covers the whole run:
- builds MuxLM from the config's model kwargs; applies the tok_emb rescale
  (P0's `init.tok_emb_scale`, or here in the factory — one place);
- attaches `jepa_head` / `nextlat_head` as submodules (they land in
  checkpoints for free);
- `install_loop_rig`; implements `set_loop_context` (rig + gamma/tau
  schedule, fast-warm flag);
- `training_loss(x, y)` — phase 1: plain NTP CE on windows (engine's
  default path actually suffices: `forward` = NTP, no hook needed); the
  hook activates in phase 2 and returns the composite:
  `(1-a)*mux + a*kl_teacher + cos_w*hinge + cf_w*hinge + nextlat_w*nextlat
   + jepa_w*jepa + ntp_w*ntp_b + sadl_w*sadl + unif_w*unif` with all v35
  `parts` preserved (column names stay identical for continuity with v35
  metrics);
- `save_aux`/`load_aux`: whiten + router-center + rig counters;
- `make_teacher()` at the phase boundary (rig's frozen-copy discipline).

### P8 — Config + parity validation

- `experiments/configs/mux-cmhc-toy64-v36.yaml` reproducing v35 exactly
  (same seed, steps, weights, blocks).
- Parity criteria vs `mux-cmhc-toy64-v35/metrics.csv`:
  - Phase 1: identical val_loss trajectory for the first ~50 steps
    (bit-exact if the batch order matches; tolerance 1e-3 otherwise).
  - Phase 2: same qualitative curve — val_r1 (64-way) crossing 0.5 near
    step 450, hard32 ≥ 0.7 by step 525, margin crossing zero ~step 450.
    Exact-bit parity is NOT required (grouped optimizer construction order
    can shuffle reduction order); trend + final landmarks within one probe
    interval is the pass bar.
  - `cli.py check` passes with zero warnings on the v36 config; one
    `chunk_steps`-bounded sandbox run resumes to DONE across two chunks.
- Add `core/tests/test_mux_loop_smoke.py`: TINY dims, CPU, 2 blocks,
  SADL off — proves the whole path in seconds (the property-test
  philosophy from `conftest.py`).

### P9 — Cleanup + docs

- `experiments/models/V35_FIXES.md` gets a closing note: techniques live
  in the core path; driver.py runs remain readable as legacy artifacts
  but no new ones.
- `RESEARCH-HARNESS-PLAN.md`: document the new engine keys
  (param_groups, phase2, guards, chunk_steps, resume) in the plug-in
  contract docstring of `train.py`.
- `cli.py new` prints a commented v36-style template when the model
  factory is MuxLoop (small convenience, no schema magic).

## Risks / watch items

1. **Teacher deepcopy + hooks** (highest risk, P4): the v14/v15 silent
   no-op class of bug. Mitigation: single `make_teacher` implementation +
   the rig's built-in liveness asserts + parity run comparing teacher KL
   in v35 vs v36 at the same step.
2. **Optimizer group order → reduction-order drift**: bitwise parity with
   v35 may fail even when correct. Mitigation: trend-based parity (P8),
   plus keep group ordering deterministic (config order).
3. **Aux-state schema churn**: v37 knobs added to the rig must not break
   v36 resume files. Mitigation: `aux` dicts carry a `version` key;
   `load_aux` warns + cold-starts unknown versions instead of crashing.
4. **K=8 instability** (v35 NOTES: null_cos snap-back at the 4→8 switch).
   NOT a blocker; keep `blocks` + per-block `jepa_w` annealing configurable
   so the next run can test the anneal hypothesis without engine changes.
5. **metrics.csv width** (~60 columns): fine today (monitor.watch picks
   columns), but `cli.py status` tail gets noisy — cosmetic, defer.
6. **Prep-data dependency**: the npz/npy/baseline artifacts under
   `runs/data/` are produced by offline prep scripts; the plan does NOT
   re-derive them, but the config must carry their paths explicitly (done
   in the schema above) so a fresh machine fails in `check()` with a clear
   message instead of mid-run.

## Effort sketch

P0–P3 engine: ~4 focused diffs to `train.py` (groups/smoothing, blocks,
resume/chunk, guards) + ~6 new tests; the engine grows ~250 lines and
loses none of its agnosticism. P4–P7 are mostly code MOVEMENT from the
driver into library modules with config plumbing (driver shrinks from
1830 lines to ~zero; libraries gain ~1200 reviewed lines). P8 parity run
is the long pole (GPU, ~1 h of training across chunks). Total: a few
focused sessions, each leaving the tree green.
