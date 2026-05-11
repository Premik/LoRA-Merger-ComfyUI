# LoRA Power-Merger ComfyUI — Overview

## Summary

Advanced LoRA merging for ComfyUI with Mergekit integration, supporting 8+ merge algorithms (TIES, DARE, SLERP, DELLA, etc.). An enhanced fork of [laksjdjf/LoRA Merger](https://github.com/laksjdjf/LoRA-Merger-ComfyUI) using core algorithms from [Mergekit](https://github.com/arcee-ai/mergekit). Supports 6 architectures (SD1.5, SDXL, DiT, Flux, Wan 2.2, Qwen Image Edit, zImage) with SVD decomposition, selective layer filtering, spectral norm regularization, and comprehensive validation.

---

## Project Structure

### Root Files

| File | Role |
|------|------|
| `__init__.py` | Node registration — defines `NODE_CLASS_MAPPINGS` for all 24 ComfyUI nodes |
| `requirements.txt` | Dependencies (PyTorch, Mergekit, lxml) |
| `pyproject.toml` | Project metadata |

### `src/` — Core Source

#### Node Entry Points (top-level modules)

| Module | Class | Role |
|--------|-------|------|
| `lora_mergekit_merge.py` | `LoraMergerMergekit` | Main merge execution node — accepts method config + decomposed tensors, runs merge per-layer with ThreadPoolExecutor |
| `lora_power_stacker.py` | `LoraPowerStacker` | Widget-based LoRA stacker with per-LoRA strengths, search, and layer filtering |
| `lora_dir_stacker.py` | `LoraStackFromDir` | Bulk-load all LoRAs from a directory with unified strength control |
| `lora_decompose.py` | `LoraDecompose` | Decomposes LoRA stack into `(up, down, alpha)` tensors with hash-based caching and SVD support |
| `lora_apply.py` | `LoraApply` | Applies merged LoRA to MODEL and CLIP via `add_patches()` |
| `lora_save.py` | `LoraSave` | Saves merged LoRA to disk in Kohya/A1111 safetensors format (not PEFT) |

#### `src/merge/` — Merge Engine

| Module | Role |
|--------|------|
| `algorithms.py` | All 7 merge algorithms: `linear_merge`, `generalized_task_arithmetic_merge` (covers TIES/DARE/DELLA/Breadcrumbs), `sce_merge`, `karcher_merge`, `slerp_merge`, `nuslerp_merge`, `nearswap_merge` |
| `dispatcher.py` | Routes method name → algorithm function; prepares arguments with defaults |
| `base_node.py` | `BaseMergeMethodNode` abstract class for all merge method config nodes |
| `utils.py` | Merge utility functions |

#### `src/decomposition/` — SVD Decomposition

| Module | Role |
|--------|------|
| `base.py` | `TensorDecomposer` abstract class — handles reshape, rank selection, singular value distribution |
| `svd.py` | 3 implementations: `SVDDecomposer` (exact), `RandomizedSVDDecomposer` (fast), `EnergyBasedRandomizedSVDDecomposer` (adaptive rank) |

#### `src/architectures/` — Architecture Support

| Module | Role |
|--------|------|
| `sd_lora.py` | SD1.5/SDXL key handling, block detection, format conversion (ComfyUI ↔ standard) |
| `dit_lora.py` | DiT key handling, layer grouping, architecture detection |
| `general_architecture.py` | Type re-exports for backward compatibility |

#### `src/utils/` — Utilities

| Module | Role |
|--------|------|
| `layer_filter.py` | `LayerFilter` class with presets (`attn-only`, `mlp-only`, etc.) and architecture auto-detection |
| `spectral_norm.py` | Power-iteration based spectral norm regularization to prevent layer dominance |
| `config.py` | Configuration helpers |
| `progress.py` | Progress tracking utilities |

#### `src/validation/` — Validation

| Module | Role |
|--------|------|
| `validators.py` | `LoRAStackValidator`, `TensorShapeValidator`, `MergeParameterValidator` — runtime checks for compatibility, shapes, and method args |

#### `src/device/` — Device Management

| Module | Role |
|--------|------|
| `manager.py` | `DeviceManager` — unified device/dtype parsing, memory info, CUDA cache management |

#### `src/experimental/` — Experimental Features

| Module | Role |
|--------|------|
| `checkpoint_merge.py` | Checkpoint merging (experimental) |
| `lora_analyzer.py` | LoRA analysis tools |
| `lora_attention_logger.py` | Attention logging |

### Other Directories

| Directory | Role |
|-----------|------|
| `js/` | Frontend widgets: `lora-power-stacker.js` (search UI), `lora-block-editor.js` (block scaling UI), `lora-merge.js` |
| `tests/` | Pytest suite: `test_algorithms.py`, `test_decomposition.py`, `test_spectral_norm.py`, `test_validation.py`, etc. |
| `assets/` | Workflow screenshots and diagrams |
| `fonts/` | Fonts for image annotation |

---

## How Merging Works

### Pipeline

```
LoRA Files
    ↓
[Power Stacker / Directory Stacker]
    → LoRAStack: { "lora_name": { "layer_key": LoRAAdapter(up, down, α) } }
    ↓
[LoRA Stack Decompose]
    → LoRATensors: { "layer_key": { "lora_name": (up, down, α) } }
    → Handles rank mismatches via SVD
    ↓
[Merge Method Node]  (e.g. PM TIES, PM DARE, PM SLERP)
    → MergeMethod config: { "name": "ties", "settings": { "density": 0.9, ... } }
    ↓
[PM LoRA Merger (Mergekit)]
    1. Dispatcher routes method name → algorithm function
    2. Per-layer merge executed in parallel (ThreadPoolExecutor, 8 workers)
    3. CLIP layers use simple weighted average; UNet layers use selected algorithm
    → Merged LoRABundle
    ↓
[PM LoRA Apply] or [PM LoRA Save]
```

### Key Nodes

| Node | Module | Purpose |
|------|--------|---------|
| **PM LoRA Power Stacker** | `lora_power_stacker.py` | Collect LoRAs with per-LoRA strengths and layer filters |
| **PM LoRA Stack Decompose** | `lora_decompose.py` | Extract `(up, down, α)` tensors, reconcile ranks via SVD |
| **PM TIES / PM DARE / PM SLERP / ...** | `nodes_merge_methods.py` | Configure algorithm-specific parameters |
| **PM LoRA Merger (Mergekit)** | `lora_mergekit_merge.py` | Execute merge using dispatcher + algorithms |
| **PM LoRA Apply** | `lora_apply.py` | Patch model with merged LoRA |
| **PM LoRA Save** | `lora_save.py` | Export merged LoRA to disk (Kohya/A1111 safetensors, not PEFT) |

### Merge Algorithms (in `src/merge/algorithms.py`)

| Algorithm | Function | Key Parameter | Notes |
|-----------|----------|---------------|-------|
| Linear | `linear_merge` | `normalize` | Weighted average |
| TIES | `generalized_task_arithmetic_merge` | `density` | Sign consensus + interference elimination |
| DARE | `generalized_task_arithmetic_merge` | `density` | Random drop + rescale |
| DELLA | `generalized_task_arithmetic_merge` | `density`, `epsilon`, `lambda_factor` | Layer-wise adaptation |
| Breadcrumbs | `generalized_task_arithmetic_merge` | `density`, `tie_method` | Breadcrumb-based |
| SLERP | `slerp_merge` | `t` | 2-model spherical interpolation |
| NuSLERP | `nuslerp_merge` | `normalize` | N-model SLERP |
| Karcher | `karcher_merge` | `max_iterations`, `tolerance` | Riemannian center of mass |
| SCE | `sce_merge` | `threshold` | Selective consensus ensemble |
| NearSwap | `nearswap_merge` | `distance_metric` | Nearest neighbor swap |
| Task Arithmetic | (via GTA) | `normalize` | Standard delta merging |

### Architecture Support

Auto-detection via `layer_filter.py:detect_lora_architecture()` identifies the LoRA type by analyzing key patterns. Architecture-agnostic presets (`attn-only`, `mlp-only`, `attn-mlp`) work across all 6 architectures.

| Architecture | Key Pattern Example |
|-------------|-------------------|
| SD1.5/SDXL | `lora_unet_down_blocks_0_attentions_0_...attn1_to_q` |
| DiT | `diffusion_model.layers.13.attention.qkv.weight` |
| Flux | `lora_unet_double_blocks_0_img_attn_proj.alpha` |
| Wan 2.2 | `diffusion_model.blocks.0.cross_attn.q.lora_A.weight` |
| Qwen Image Edit | `transformer_blocks.0.attn.to_k.alpha` |
| zImage | `diffusion_model.layers.0.attention.to_k.lora_A.weight` |

---

## zImage Architecture — Scaling, Weights & Alpha

### Detection

zImage is detected in `src/utils/layer_filter.py:96-103` by matching three key patterns simultaneously:
- `diffusion_model.layers.` — flat sequential transformer layer structure
- `feed_forward` — MLP component (as opposed to generic `mlp` or `ffn`)
- `adaln_modulation` — adaptive Layer Normalization (unique to zImage vs generic DiT)

Detection must occur in this order (before generic DiT) because zImage shares the `diffusion_model.layers.N` prefix with DiT but differs in sub-components.

### Layer Structure

zImage layers follow a flat DiT-style layout:

```
diffusion_model.layers.{N}                          # N = 0, 1, 2, ...
  ├── attention/
  │   ├── to_q.lora_{A,B}.weight                    # Query projection
  │   ├── to_k.lora_{A,B}.weight                    # Key projection
  │   ├── to_v.lora_{A,B}.weight                    # Value projection
  │   └── to_out.0.lora_{A,B}.weight                # Output projection
  ├── feed_forward/
  │   ├── w1.lora_{A,B}.weight                      # Gate projection
  │   ├── w2.lora_{A,B}.weight                      # Down projection
  │   └── w3.lora_{A,B}.weight                      # Up projection
  └── adaLN_modulation.1.lora_{A,B}.weight           # Adaptive norm modulation
```

The LoRA file format uses `lora_A` (down) and `lora_B` (up) naming (diffusers convention), which ComfyUI's loader maps internally.

### LoRA Weight Tensors

Each LoRA layer is stored as a 6-tuple in `LoRAAdapter.weights`:

| Index | Field | Shape | Description |
|-------|-------|-------|-------------|
| 0 | `up` (mat1/lora_B) | `(out_features, rank)` | Up-projection matrix |
| 1 | `down` (mat2/lora_A) | `(rank, in_features)` | Down-projection matrix |
| 2 | `alpha` | scalar | Scaling factor (can be `None` → defaults to rank) |
| 3 | `mid` | `None` | Mid weights (LoCon/LoHA only, not used in standard LoRA) |
| 4 | `dora_scale` | `None` | DoRA magnitude vector (not used in standard LoRA) |
| 5 | `reshape` | `None` | Shape metadata (not used in standard LoRA) |

### Alpha & Effective Scaling

The effective LoRA contribution applied to model weights is:

```
delta_W = (strength * alpha / rank) * (up @ down)
weight  = weight + delta_W
```

This is computed in `comfy/weight_adapter/lora.py:248-283` (`LoRAAdapter.calculate_weight`).

Key alpha behaviors:
- **`alpha = None`**: Treated as `alpha = rank`, giving a scale factor of 1.0
- **`alpha = rank`**: Scale factor = 1.0 (common default)
- **`alpha > rank`**: Amplifies the LoRA effect (>1.0 scale)
- **`alpha < rank`**: Dampens the LoRA effect (<1.0 scale)

### Multi-LoRA Alpha Normalization

When merging multiple LoRAs via `lora_decompose.py`, the `calc_up_down_alphas()` function (in `src/architectures/sd_lora.py:36-88`) normalizes alphas to the first LoRA's alpha with `scale_to_alpha_0=True`:

```python
# For each LoRA layer sharing the same key:
up   = up   * sqrt(alpha / alpha_0)
down = down * sqrt(alpha / alpha_0)
alpha = alpha_0
```

This ensures all LoRAs being merged use a consistent alpha reference, preventing strength distortion when LoRAs were trained with different alpha values.

### Strength Values

Each LoRA carries two strength multipliers (from `lora_power_stacker.py:219-222`):

| Field | Applied To | Purpose |
|-------|-----------|---------|
| `strength_model` | UNet/diffusion model layers | Controls LoRA effect on image generation |
| `strength_clip` | CLIP text encoder layers | Controls LoRA effect on text conditioning |

For zImage (which has no separate CLIP layers in its LoRA), only `strength_model` is relevant. The merger (`lora_mergekit_merge.py:179-182`) selects the appropriate strength per layer based on CLIP detection via `is_clip_layer()`.

### Per-LoRA Weights in Merge

During merge execution, each LoRA's strength becomes the `weight` parameter passed to the merge algorithm. The merge function receives:

```python
tensor_parameters = {
    model_ref: {"weight": strength, **method_args}  # e.g., density, epsilon
}
```

For GTA methods (TIES, DARE, etc.), this weight scales the task vector (delta) before sparsification and merging. For linear/SLERP, it directly scales the tensor contribution.

### Block-Wise Scaling

The `LoRAModifier` node (`src/nodes_lora_modifier.py`) applies per-block scaling factors to LoRA weights. For zImage (which uses DiT-style detection via `dit_lora.detect_block_names()`), layers are grouped:

```
layers_group.0  →  layers 0-4
layers_group.1  →  layers 5-9
layers_group.2  →  layers 10-14
...
```

Group size defaults to 5 (`layers_per_group=5`). Each group's scale factor is applied as `up *= scale` and `down *= scale` (multiplicative, applied to both matrices).

### Spectral Norm Regularization

Post-merge, optional spectral norm regularization (`src/utils/spectral_norm.py`) prevents any single layer from dominating:

1. Computes the spectral norm (max singular value) of each `up` and `down` tensor via power iteration
2. Per-layer clamping: if a layer's spectral norm exceeds `spectral_norm_scale`, the tensor is scaled down by `scale / spectral_norm`
3. Alpha values are preserved unchanged (they are scaling factors, not weights)

Typical values: `0.5-2.0` (conservative), `1.0` (neutral), `2.0-5.0` (stronger effects).

### SVD Decomposition for Rank Alignment

When merging LoRAs with different ranks, SVD-based decomposition (`src/utility.py`) aligns dimensions:

| Method | Function | Speed | Quality |
|--------|----------|-------|---------|
| `rSVD` | `resize_lora_rank_rsvd` | Fast | Near-optimal (recommended) |
| `energy_rSVD` | `resize_lora_rank_energy_rsvd` | Fast | Best for DiT/zImage (prunes low-energy components first) |
| `SVD` | `resize_lora_rank` | Slow | Optimal |

All methods use symmetric singular value distribution: `sqrt(S)` split between `up` and `down` matrices. All decomposition is done in float32 for numerical stability.

### Lambda Scaling

The final `lambda_` parameter (0–1) in `lora_mergekit_merge.py:62-67` applies a global scale to the merged result after all per-LoRA merge operations:

```python
if lambda_ < 1.0:
    out = out * lambda_
```

This is separate from per-LoRA strengths and acts as a master volume control for the entire merged LoRA.

---

## Known Issues & Troubleshooting

### Merged zImage LoRA Loses All Learned Features

**Symptom**: Two zImage LoRAs (different ranks) each produce strong character effects individually, but the merged result has no character affinity from either LoRA — only a very faint modification visible at high inference weights (3.0+). Cranking Power Stacker weights (up to 30) does not help. The merged LoRA effectively loses **all** learned features from both LoRAs — there is no sign either was used.

**Root Cause — Confirmed**:

#### 1. Separate Up/Down Merging Destroys Subspace Correlation (Primary Cause)

The merger processes `up` and `down` tensors **independently** (`lora_mergekit_merge.py:252-253`):

```python
up = calculate(up_tensors)    # merged separately
down = calculate(down_tensors) # merged separately
```

LoRA features are encoded in the **product** `up @ down`. Each rank-k column pair `(up[:,k], down[k,:])` defines a learned direction in weight space. Merging up and down independently destroys the correlation between matched up/down column pairs. The merged `up_merged @ down_merged` no longer lies in the subspace spanned by either original LoRA.

This is the **fundamental architectural limitation** of applying element-wise merge algorithms (TIES, DARE, DELLA, etc.) to LoRA adapter matrices. These algorithms were designed for full model weights where each parameter is independent; LoRA matrices have structured inter-dependencies between up and down columns.

**This is confirmed as the primary cause**: the problem reproduces even when both LoRAs are pre-resized to the same rank (e.g., 48) via `LoraResizer`, stacked, and decomposed with `none` (no SVD). The resized individual LoRAs work perfectly, but the merged result still loses all features. This proves the issue is not about SVD truncation, alpha normalization, or rank mismatch — it is the independent up/down merge itself.

#### 2. DARE Random Mask Applied Independently to Up and Down

With DARE (density < 1.0), each element of `up` and `down` is independently randomly zeroed. A zero in `up[i, k]` kills the entire contribution of rank component `k` to output row `i`, while a zero in `down[k, j]` kills rank component `k` for input column `j`. The combined effect on `up @ down` is multiplicative destruction: surviving elements in `up` may correspond to zeroed elements in `down` and vice versa.

Even at density=1.0 (no pruning), the rescaling step and sign consensus can misalign up/down pairs.

#### 3. `normalize=True` Dilutes Feature Magnitude

With 2 LoRAs at equal weight and `normalize=True`, the merge produces a 50/50 average (`0.5 * T1 + 0.5 * T2`). Each LoRA's contribution is halved. For character LoRAs where features are encoded at specific magnitudes, this can push values below perceptual threshold. More critically, **increasing Power Stacker weights does not help** with normalization on — weights [30, 30] normalize to the same [0.5, 0.5] as [1, 1].

However, `normalize=False` with 2 LoRAs produces `T1 + T2` (double magnitude), which causes broken/noisy outputs rather than useful amplification.

#### 4. SVD Rank Truncation Can Destroy Higher-Rank LoRA (Secondary)

When `svd_rank=-1` (default), the target rank is the first LoRA's rank. If LoRA B has a much higher rank than LoRA A, truncating B to A's rank discards information. Using `energy_rSVD` mitigates this by pruning lowest-energy components first, but significant information loss still occurs with large rank differences.

Setting `svd_rank` explicitly to the **higher** rank avoids truncation but upsamples the lower-rank LoRA (padding with zeros), which adds noise to the merge.

**This is a secondary concern**: confirmed that pre-resizing both LoRAs to the same rank before stacking does not resolve the primary issue.

#### 5. Alpha Normalization May Magnify Tensors (Secondary)

When `scale_to_alpha_0=True` in `calc_up_down_alphas()` (called from `lora_decompose.py:154`), if the two LoRAs have very different alpha values, the scaling `sqrt(alpha / alpha_0)` is applied to both up and down, resulting in a `alpha / alpha_0` factor on the product `up @ down`. This is compensated by setting the output alpha to `alpha_0`, but the intermediate magnitudes fed into the merge algorithm can be very different, causing the merge to favor one LoRA or produce numerically unstable results.

**This is also secondary**: confirmed that matching ranks (and thus avoiding alpha scaling differences during decompose) does not resolve the primary issue.

**Mitigations Attempted** (all without success):

| Attempt | Result |
|---------|--------|
| Cranking Power Stacker weights to 30 | No effect (normalize=True: weights only affect ratio, not magnitude) |
| Inference weight at 3.0+ | Slight modification visible, no character affinity |
| `normalize=False` (DARE) | Broken/noisy images (magnitude doubles) |
| DARE density 1.0 | No improvement over 0.85 |
| Linear merge instead of DARE | Same issue |
| `energy_rSVD` decomposition | No improvement |
| Setting `svd_rank` to match LoRA rank | No improvement |
| Pre-resizing both LoRAs to rank 48 via `LoraResizer` | **No improvement** — resized LoRAs work individually, merged result still loses all features |
| Decompose with `none` (after pre-resize) | **No improvement** — confirms the problem is in the merge step, not decompose |

**Why Pre-Resize + `none` Decompose Doesn't Help**:

This combination eliminates SVD truncation, rank mismatch, and alpha normalization as factors — the decompose step simply passes through the original (already rank-aligned) up/down tensors unchanged. The problem still manifests because the merge step (`lora_mergekit_merge.py:252-253`) always processes up and down independently regardless of how the tensors were prepared. The architectural flaw is in the merge execution path, not the decomposition path.

**Solutions**:

#### A. Product-Space Merging (Recommended — Requires Code Change)

Reconstruct the full weight delta `W = up @ down` for each LoRA, merge in weight space, then re-decompose the merged result via SVD. This preserves the up/down correlation that encodes the actual features.

```
For each layer:
  1. Compute delta_i = up_i @ down_i  for each LoRA i
  2. Merge deltas: delta_merged = merge_algorithm(delta_1, delta_2, ...)
  3. SVD decompose: delta_merged → (up_merged, down_merged, alpha_merged)
```

**Trade-offs**:
- Requires SVD on the merged result (same cost as `LoraResizer`, done once per layer)
- Output rank must be chosen (recommend: max of input ranks, or energy-based selection)
- Memory: `W` is `(out_features, in_features)` — larger than up/down individually, but feasible since it's temporary
- Only Linear and simple element-wise algorithms (Linear, Task Arithmetic) should be used on the reconstructed deltas; sparsification methods (DARE, TIES) are safe on full weight deltas since they were designed for that domain

**Implementation approach**: Add a new `merge_mode` parameter to `LoraMergerMergekit` (`"product_space"` vs `"matrix_space"`). In product-space mode, the `calculate()` function is called on reconstructed `up @ down` tensors, then the merged result is SVD-decomposed back to up/down. No changes to algorithm implementations needed.

#### B. Sequential Application (Immediate Workaround)

Apply LoRAs sequentially using two separate "Load LoRA" nodes in ComfyUI instead of merging. Each LoRA is applied at its own strength independently. This preserves all features from both LoRAs at the cost of loading both at inference time.

#### C. Column-Wise Merging (Alternative — Requires Code Change)

Merge matched rank components: `up[:,k]` with `up[:,k']` and `down[k,:]` with `down[k',:]` rather than element-wise across the full matrix. This preserves the paired structure but requires an alignment strategy between rank components (e.g., by singular value magnitude) and does not generalize to N>2 LoRAs easily.

---

## Implementation Plan: Product-Space Merging

Based on the analysis, implementing **Product-Space Merging** is the correct and mathematically sound solution to preserve the learned sub-spaces of the LoRAs. Below is the step-by-step plan to introduce this feature into the codebase without breaking backwards compatibility.

### 1. Update `LoraMergerMergekit` Input Configuration
Modify the `INPUT_TYPES` in `src/lora_mergekit_merge.py` to allow users to select the merge mode.
- Add `merge_mode`: Dropdown with options `["product_space", "matrix_space"]`. Set default to `"product_space"`.
- Add `target_rank`: Integer parameter to determine the rank for SVD reconstruction, or allow it to be `-1` to dynamically use the maximum rank found among the input LoRAs for each layer.

### 2. Modify Merge Execution (`process_key` function)
Within the `merge` function of `LoraMergerMergekit`, conditionally branch the logic based on `merge_mode`:

**If `merge_mode == "product_space"`:**
1. **Reconstruct Deltas:** For each LoRA, compute the full delta matrix `W = up @ down`.
   - Need to securely handle matrix dimension alignments (e.g., 2D Linear layers vs 4D Conv layers). Conv layers must be reshaped into 2D matrices prior to multiplication.
2. **Merge Full Weights:** Pass the list of reconstructed `W` tensors to the `calculate()` closure instead of passing `up` and `down` independently.
   - The merge algorithms (TIES, DARE, etc.) will operate accurately on these full-weight matrices, solving the root cause issue where independent masks scramble feature correlations.
3. **Re-Decompose:** Once `W_merged` is returned from `calculate()`, use `perform_lora_svd()` (imported from `src/utility.py`) to factorize `W_merged` back into `up_merged` and `down_merged`.
   - Use symmetric singular value distribution (`distribute_singular_values=True`).
   - Use the maximum rank among the input LoRAs for that specific layer as the target rank.
4. **Alpha Passthrough:** Preserve the `alpha_0` value (already normalized by the decompose step) and pair it with the newly decomposed up/down tensors.

**If `merge_mode == "matrix_space"`:**
- Retain the existing legacy behavior: execute `calculate(up_tensors)` and `calculate(down_tensors)` independently to ensure existing workflows are not disrupted.

### 3. SVD Utility Integration
Leverage the existing `perform_lora_svd` function in `src/utility.py` for the post-merge decomposition step. This function natively handles the necessary `Float32` upcasting, randomized/truncated SVD approximations, and singular value root distributions.

### 4. Memory Management & Testing
- The intermediate `W` tensors are large `[out_features, in_features]`. Ensure they are quickly cleaned up and not bound to long-lived objects inside the thread pool executor to prevent VRAM/RAM spikes.
- Write unit tests ensuring `product_space` operations correctly pass tensors through the merge algorithms and yield valid representations.

### 5. Implementation Status

**Completed** (Steps 1–3):

- **`src/lora_mergekit_merge.py`**: Added `merge_mode` dropdown (`"product_space"` default, `"matrix_space"` legacy) and `target_rank` integer (`-1` = auto/max input rank) to `INPUT_TYPES` and `lora_mergekit()` signature.
- **Product-space merge path** in `process_key`: When `merge_mode == "product_space"` on UNet layers, the code now reconstructs full weight deltas `W_i = up_i @ down_i` (with conv reshape handling), passes them through the existing `calculate()` closure (reusing all merge algorithms unchanged), then SVD-decomposes the merged result back to `(up, down, alpha)` via `perform_lora_svd()` with symmetric singular value distribution. Alpha from SVD replaces the original `alpha_0`.
- **Legacy path** (`matrix_space` or CLIP layers): Unchanged — up/down are merged independently as before.
- Memory: Intermediate `delta_tensors` and `delta_merged` are explicitly `del`'d after use inside the thread worker.

### 6. Runtime Issues & Fixes

#### A. Thread-Safety: `lazy wrapper should be called at most once`

**Symptom**: When `merge_mode == "product_space"` and 8 ThreadPoolExecutor workers all hit `torch.svd_lowrank` concurrently:
```
RuntimeError: lazy wrapper should be called at most once
```

**Root Cause**: `torch.svd_lowrank` → `get_approximate_basis` → `torch.linalg.qr` uses a lazy C++ wrapper for the LAPACK backend. This wrapper is initialized on first call and is **not thread-safe** — if two threads enter the initialization path simultaneously, the second one triggers the error.

**Fix** (`src/lora_mergekit_merge.py`, before `ThreadPoolExecutor` creation):
```python
_warmup = torch.zeros(2, 2, dtype=torch.float32)
torch.svd_lowrank(_warmup, q=1, niter=1)
del _warmup
```
Calling `torch.svd_lowrank` once on the main thread initializes the lazy wrapper before any worker threads exist, eliminating the race condition.

#### B. Ill-Conditioned Merged Deltas: SVD Convergence Failure

**Symptom**: After aggressive pruning (DARE/TIES with low density), the merged `delta_merged` matrix can have rows near-zero while others retain large values. This ill-conditioning causes:
```
torch._C._LinAlgError: linalg.svd: The algorithm failed to converge because
the input matrix is ill-conditioned or has too many repeated singular values (error code: 52)
```

**Root Cause**: Sparsification methods (DARE, TIES, DELLA) zero out most elements in the delta. When applied in product-space, the resulting merged matrix has extreme condition numbers that cause the QR-based randomized SVD (`torch.svd_lowrank`) to diverge. The original fallback jumped directly to **full SVD** (`torch.linalg.svd`), which is ~100x slower on large matrices (e.g., `[10240, 3840]`), causing 10+ minute stalls.

**Fix** (`src/utility.py` — `perform_lora_svd`, `resize_lora_rank_rsvd`, `resize_lora_rank_energy_rsvd`): Three-tier fallback strategy:
1. **rSVD** (fast, default) — `torch.svd_lowrank(weight, q=q, niter=2)`
2. **rSVD with jitter** (fast, handles ill-conditioning) — adds `eps * max(shape) * ||W||_F` noise to break degeneracy, then retries `torch.svd_lowrank`
3. **Full SVD** (slow, guaranteed convergence) — `torch.linalg.svd(weight, full_matrices=False)` — only used if both rSVD attempts fail

The jitter magnitude is proportional to the matrix norm and machine epsilon, so it's large enough to break singular-value degeneracy but negligible compared to the actual signal. All three SVD entry points in `utility.py` now use this pattern with shape-aware logging for diagnostics.

---

## LoRA Save / Export Format

### Output Format: Kohya/A1111 Standard (NOT HuggingFace PEFT)

The `LoraSave` node (`src/lora_save.py`) saves merged LoRAs in **Kohya/Automatic1111 standard format** as safetensors files. This is the most widely compatible format across SD tools (A1111, ComfyUI, InvokeAI, etc.), but it is **not** the HuggingFace PEFT format.

| Format | Key Pattern | This Project | Notes |
|--------|-------------|:------------:|-------|
| **Kohya / A1111** | `lora_unet_{key}.lora_up.weight` / `.lora_down.weight` / `.alpha` | **Saves as** | Most common SD LoRA format |
| **Diffusers v1** | `{key}_lora.up.weight` / `.down.weight` | Loads only | Older diffusers training output |
| **Diffusers v2** | `{key}.lora_B.weight` / `.lora_A.weight` | Loads only | Current diffusers training output |
| **Diffusers v3** | `{key}.lora.up.weight` / `.lora.down.weight` | Loads only | Alternate diffusers naming |
| **PEFT** | `base_model.model.{key}.lora_A.weight` / `.lora_B.weight` + metadata | **Not supported** | HuggingFace PEFT library output |
| **Mochi** | `{key}.lora_B` / `.lora_A` | Loads only | Mochi-specific |
| **Transformers** | `{key}.lora_linear_layer.up.weight` | Loads only | HuggingFace Transformers |
| **Qwen** | `{key}.lora_B.default.weight` | Loads only | Qwen-specific PEFT variant |
| **Lyco/SimpleTuner** | `lycoris_{key}.lora_up.weight` / `.lora_down.weight` | Loads only | SimpleTuner LyCORIS format |

### Save Pipeline

```
LoraSave Node
    │
    ├─ lora['lora']  (LORA_KEY_DICT: ComfyUI internal format)
    │     Keys are tuples: ("diffusion_model.layers.0.attention.to_q.weight", 0)
    │     Values are LoRAAdapter with weights: (up, down, alpha, mid, dora_scale, reshape)
    │
    ├─ convert_to_regular_lora(model, state_dict)   ← FORMAT CONVERSION
    │     ├── SD architecture: sd_to_diffusers_map() → proper diffusers key mapping
    │     ├── DiT architecture: direct key transform (strip prefix, dots→underscores)
    │     └── QKV split keys: concatenated before saving
    │
    └─ comfy.utils.save_torch_file(new_state_dict, path)  →  safetensors on disk
```

### Key Naming in Saved Files

**SD1.5/SDXL** — Uses `sd_to_diffusers_map()` for proper key mapping:
```
Internal:  ("diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight", 0)
    ↓ sd_to_diffusers_map()
Saved:     lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight
           lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight
           lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.alpha
```

**DiT / Flux / Wan / zImage / Qwen** — Direct key transformation:
```
Internal:  ("diffusion_model.layers.0.attention.to_q.weight", 0)
    ↓ strip "diffusion_model.", strip ".weight", dots→underscores
Saved:     lora_unet_layers_0_attention_to_q.lora_up.weight
           lora_unet_layers_0_attention_to_q.lora_down.weight
           lora_unet_layers_0_attention_to_q.alpha
```

### QKV Concatenation During Save

ComfyUI internally splits QKV projections (e.g., `attention.qkv.weight`) into separate Q, K, V tuple-keyed entries with offsets. During save, `convert_to_regular_lora()` detects these (via `.qkv.weight` or `.in_proj_weight` in the base key) and concatenates the `up` tensors along dim=0 before writing, so the saved file has a single combined QKV entry matching the original model structure.

### Alpha Handling

| Internal Alpha | Saved Value |
|---------------|-------------|
| `None` | `torch.tensor(1.0)` (scale factor = 1.0 since alpha=rank) |
| `torch.Tensor` | `.clone().detach().cpu()` |
| `float` | `torch.tensor(float(value))` |

### CLIP Weights

CLIP LoRA layers are merged as part of the merge pipeline (using `strength_clip` and simple weighted average, independent of the selected merge algorithm). The merged CLIP weights are included in `lora['lora']` alongside UNet weights, so `convert_to_regular_lora()` processes and saves them together. There is no separate CLIP file — everything goes into one safetensors.

### PEFT Format Gap

The saved format is **not** compatible with HuggingFace PEFT's native loading (`peft.PeftModel.from_pretrained()`) which expects:
- Keys prefixed with `base_model.model.`
- `lora_A` / `lora_B` naming (not `lora_up` / `lora_down`)
- Metadata keys (`peft_type`, `lora_alpha`, `lora_rank`, etc.) in the safetensors

To use a saved LoRA with PEFT, users would need to either:
1. Use a conversion script (not provided) to rename keys and add metadata
2. Load via diffusers' `load_lora_weights()` which accepts the Kohya format directly
3. Use ComfyUI which natively reads the Kohya format

---

## Plan: PEFT Format Save Support

### Motivation

External ComfyUI/Kohya LoRAs use the `lora_unet_` prefix with all dots replaced by underscores, making them un-loadable by diffusion-pipe's `ComfyPipeline.load_adapter_weights` (`models/base.py:497-516`). That method only handles the `diffusion_model.` prefix with dots preserved.

Since ComfyUI's **internal tuple keys** already resolve the underscore ambiguity (they store the full dotted Python attribute path), the LoRA Merger can serve as a **Kohya → PEFT converter**: load any ComfyUI-supported LoRA, then re-save it in PEFT format with dots preserved. No standalone conversion script or per-model static mapping is needed.

### Format Comparison

| Property | Kohya (current) | PEFT (proposed) |
|----------|----------------|-----------------|
| Key dots | `.` → `_` (all dots flattened) | preserve `.` (original Python attribute path) |
| Prefix | `lora_unet_` | `diffusion_model.` |
| Down suffix | `.lora_down.weight` | `.lora_A.default.weight` |
| Up suffix | `.lora_up.weight` | `.lora_B.default.weight` |
| Alpha | separate `.alpha` key per layer | bake scaling into `lora_B`: `up *= alpha / rank`, omit `.alpha` keys |
| Metadata | none | `lora_alpha=rank` and `lora_rank=rank` in safetensors metadata |

### Key Observation

The internal `lora['lora']` dict in ComfyUI uses **tuple keys** like `("diffusion_model.layers.0.attention.to_q.weight", 0)` where the first element preserves all dots. The current `convert_to_regular_lora()` function at `src/architectures/sd_lora.py:213-218` destroys this information:

```python
key_suffix = key_base.replace(".", "_")  # ← this is the problematic line
```

A parallel PEFT conversion function simply needs to **skip** this underscore replacement and apply the different prefix/suffix transformations.

### Implementation Steps

#### 1. Add `format` dropdown to `LoraSave` input types

In `src/lora_save.py`, extend `INPUT_TYPES`:

```python
"format": (["kohya", "peft"], {"default": "kohya"}),
```

Pass the format selection through to the conversion function call.

#### 2. Add `convert_to_peft_lora()` function

In `src/architectures/sd_lora.py` (or a new `peft_lora.py`), implement a conversion function with the same structure as `convert_to_regular_lora()`:

- **QKV groups**: Same concatenation logic as the existing Kohya path (`sd_lora.py:130-193`). diffusion-pipe uses fused QKV (`attention.qkv`), so concatenated keys should remain combined.
- **SD architecture keys** (those in `diffusers_map`): Use the `diffusion_model.` prefix with the ComfyUI internal key path (preserving dots), not the diffusers-mapped path.
- **DiT/zImage/Flux/Wan/Qwen keys** (those not in `diffusers_map`): Strip `.weight` suffix, keep dots, apply `diffusion_model.` prefix, use `lora_A.default` / `lora_B.default` suffixes.

Key transformation example (zImage):

```
Internal:  ("diffusion_model.layers.0.feed_forward.w1.weight", 0)
    ↓ strip .weight, keep dots, add lora_A/lora_B suffix
PEFT:      diffusion_model.layers.0.feed_forward.w1.lora_A.default.weight
           diffusion_model.layers.0.feed_forward.w1.lora_B.default.weight
```

Alpha handling:

```python
rank = down.shape[0]  # or up.shape[1]
if alpha is not None and alpha != rank:
    up = up * (alpha / rank)
# No separate .alpha key in output
```

#### 3. Branch save logic in `lora_save()`

```python
if format == "peft":
    new_state_dict = convert_to_peft_lora(model, state_dict)
    metadata = {"lora_alpha": str(rank), "lora_rank": str(rank)}
else:
    new_state_dict = convert_to_regular_lora(model, state_dict)
    metadata = None

comfy.utils.save_torch_file(new_state_dict, save_path, metadata=metadata)
```

Note: `rank` may vary per layer. If so, store the most common rank in metadata (or omit rank metadata — diffusion-pipe's `load_adapter_weights` ignores metadata and infers rank from tensor shapes).

#### 4. No architecture-specific code needed

ComfyUI's internal tuple keys already resolve the underscore-to-dot ambiguity for **all 6 supported architectures**. The same conversion function works for SD1.5/SDXL, DiT, Flux, Wan 2.2, Qwen Image Edit, and zImage without any per-model static mappings.

#### 5. Backward compatibility

- `format` defaults to `"kohya"` — existing workflows are unaffected.
- The `"matrix_space"` merge mode and all other nodes continue to work identically.
- Saved PEFT files are loadable by diffusion-pipe's `load_adapter_weights` (strips `diffusion_model.` prefix, replaces `.weight` → `.default.weight`).

### User Workflow

To convert an existing Kohya LoRA for use with diffusion-pipe:

1. **PM LoRA Power Stacker** — load the Kohya LoRA file (strength=1.0, no merge needed)
2. **PM LoRA Stack Decompose** — extract `(up, down, alpha)` tensors (decompose=`none`)
3. **PM LoRA Save** — set `format` = `peft`, enter filename

The output safetensors is directly loadable by `model.load_adapter_weights(path)` in diffusion-pipe.
