# Tiny pre-training pilot on Cloud TPU v6e (Trillium), 1 chip

A minimal, end-to-end **from-scratch pre-training** run of a byte-level GPT on a single-chip Cloud TPU v6e VM, written in pure JAX (no Flax/Optax — hand-rolled model, Adam optimizer and sampling). Companion evidence for TPU Research Cloud interest: provisioning, JAX bring-up, training, sampling, and teardown were all executed and measured live on 2026-12-24.

## Results

| Metric | Value |
|---|---|
| Model | Byte-level GPT: 6 layers, d_model 384, 6 heads, tied embeddings |
| Parameters | 10,942,848 |
| Corpus | First 64 MiB of TinyStories train (byte tokens, vocab 257) |
| Sequence / batch / steps | 512 / 32 / 2000 (32,768,000 tokens seen) |
| First loss | 5.6828 |
| Final loss | 1.1517 |
| Training elapsed (post-warmup) | 35.7 s |
| Throughput | **918,253 tokens/s** on 1 TPU v6e chip |
| Hardware | `ct6e-standard-1t` in asia-northeast1-b (1x TPU v6 lite, 31.25 GiB HBM), Ubuntu 22.04, 44 vCPU host |
| Software | JAX 0.6.2, jaxlib 0.6.2, libtpu 0.0.17, Python 3.10 |
| VM lifetime / est. cost | ~9 min, ~$0.50 at asia-northeast1 on-demand $3.24/chip-hour |

Sustained throughput note: this is a short pilot (2000 steps), so tokens/s reflects steady-state TPU execution after JIT warmup (12.2 s compile excluded), not hours-long sustained benchmarking, dataloader-bound streaming, or multi-chip scaling. Those are the follow-on experiments this pilot motivates.

## Sample (prompt: "Once upon a time, there was a little girl named Lily. She liked to play")

> Once upon a time, there was a little girl named Lily. She liked to play with Inside noise." An and Tom and Tand them and he racher hand beautiful to picture. It forgive a was time in the she animal, and it started to be was some came and saw the house. The back said, "Yo

Word-salad is expected at this scale (11M params, 2000 steps, byte-level); the point of the pilot is the loss curve (5.68 → 1.15) and measured tokens/s on real Trillium silicon.

## Files

- `train_pilot.py` — full pipeline: corpus download, model, Adam, training loop, save params+metrics, fixed-context sampling. Run it as-is on a TPU VM.
- `generate_sample.py` — loads the saved checkpoint (`pilot_params.npz`, from the HF model repo linked below) and generates with the exact method used for the sample above.
- `pilot_metrics.json` — machine-readable results incl. sample text and environment.
- `training_log.txt` — verbatim training log.
- Checkpoint weights: Hugging Face model repo `raspbfox/tpu-v6e-byte-gpt-pilot` (pilot_params.npz, 43 MB).

## Reproduce

1. Provision a 1-chip v6e VM (quota for TPUS_PER_TPU_FAMILY/CT6E and GPUS_ALL_REGIONS must be granted first; capacity is thin — retry across zones):

```bash
gcloud compute instances create cheap6e-pilot \
  --project=<YOUR_PROJECT> \
  --zone=asia-northeast1-b \
  --machine-type=ct6e-standard-1t \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --image-project=ubuntu-os-accelerator-images \
  --boot-disk-size=100GB \
  --maintenance-policy=TERMINATE
```

2. On the VM:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv /tmp/venv --python /usr/bin/python3.10
uv pip install --python /tmp/venv/bin/python "jax[tpu]"
/tmp/venv/bin/python train_pilot.py
```

3. Delete the VM when done (`gcloud compute instances delete`) to stop billing.

## Bugs found and fixed during the pilot (kept honest)

- Attention transpose axis order (`(1,2,0,3)` vs `(2,0,1,3)`) produced (T,H,B,D) instead of (H,B,T,D).
- Per-token autoregressive sampling with growing context recompiled JAX for every new shape; fixed with a fixed 512-token context window.
- `jax.random.choice(key, probs)` samples values *from* the probs array; correct sampling needs an index + `p=probs` (or NumPy cumulative sampling, used here).

## Max-juice sweep (19 configs, third VM, same 1-chip v6e shape)

Method: ~4M-token measurement per config after JIT warmup; headline = async dispatch with a fixed on-device batch; per-step-synced and fresh-host-batch timings were within ~2% (host/dataloader were not the bottleneck). Step uses `donate_argnums` for params/Adam state. TFLOPS is an analytic estimate, FLOPs/token = 3 x (L x (24D^2 + 4TD) + 2DV), not a hardware counter; vs the nominal 918 BF16 TFLOPS/chip peak the best config is ~33% MFU by this estimate.

Champions:
- **Tokens/s**: pilot model (D384 L6) + fused SDPA attention at BS32/SEQ512: **1,756,918 tok/s, 137.8 TFLOPS** (manual attention: 1,018,286 tok/s, 79.9 TFLOPS; original naive pilot loop: 918,253 tok/s).
- **Achieved TFLOPS**: mega2048 (D2048 L6 H16, 303.7M params) + SDPA at BS16/SEQ512: **301.2 TFLOPS** (159,319 tok/s). Runners-up: xl1024+SDPA+bf16 params 287.5 TFLOPS; huge1536+SDPA 282.1 TFLOPS.

Findings:
- Fused attention (`jax.nn.dot_product_attention`, is_causal) is the biggest lever: +72% tok/s on the pilot shape; at SEQ2048 it rescues 39.3 -> 148.8 TFLOPS vs materialized T x T attention.
- Wider models raise achieved TFLOPS (arithmetic intensity) but lower tok/s (more FLOPs per token) — pick by objective.
- Batch size beyond 32 did not help here (BS128 base+SDPA+bf16: 1.46M tok/s < BS32 1.76M; xl1024 BS64 < BS32).
- bf16 master weights: +2% to +9% (bench only; real training needs precision care). Async dispatch / donation explains most of the 918k -> 1.02M tok/s lift on the unchanged manual-attention pilot shape.

Full data: `bench_results_all.json` (19 configs), harness: `bench_tpu.py` (edit CONFIGS per round), verbatim logs: `bench_logs.txt`.

## Why this exists

Independent-researcher pilot validating Trillium v6e access, JAX bring-up and from-scratch pre-training throughput/cost on the cheapest TPU shape, ahead of a TPU Research Cloud application for multi-chip pre-training experiments. Corpus: TinyStories (roneneldan) via Hugging Face datasets.

## Round 4: guide-applied v2 harness, coarse MoE + n-gram table (2026-12-24, ct6e-standard-1t asia-northeast1-b)

Research (official Cloud TPU performance guide; Sail Industries v6e write-up that took Gemma training from 32% to 63% MFU; MaxText benchmark/performance docs) pointed at memory-bandwidth stalls as the main v6e gap. Harness v1 upcast activations to fp32 in every matmul/LayerNorm/GELU. `bench4_tpu.py` keeps activations bf16 end-to-end (LayerNorm statistics in fp32 internally, bf16 out), approximate GELU, fused SDPA, bf16 params/grads/Adam states.

Dense v2 vs best v1 SDPA numbers (same shapes, async tok/s, analytic TFLOPS):

- `base_v2` D384 L6 SEQ512 BS32: 2,003,096 tok/s, 157.1 TFLOPS (was base_sdpa 1,756,918 / 137.8; +14%)
- `xl1024_v2` D1024 L8 SEQ1024 BS32: 518,212 tok/s, 366.0 TFLOPS (was 407,100 / 287.5; +27%)
- `mega2048_v2` D2048 L6 SEQ512 BS16: 231,158 tok/s, 437.0 TFLOPS (was 159,319 / 301.2; +45%) — new peak, about 48% of the 918 TFLOPS bf16 nominal peak by our analytic formula. For context, vorushin/tpuchat reports 433,606 tok/s at 51.4% MXU on a single v6e with Splash/Pallas attention (profiler MXU basis, different shape).
- `dense_d1024_l12` (MoE comparator): 372,504 tok/s, 366.2 TFLOPS, 151.9M params.

Coarse MoE (capacity-padded grouped expert GEMMs, CAP = 1.25x mean tokens/expert, top-2 renormalized routing, no aux loss in bench):

- `moe16_d1024_l12`: E=16, k=2, D=1024, L=12, BS32 SEQ512 — 1.663B total / 252.6M active params, 100,947 tok/s, 160.2 TFLOPS analytic-active (about 200 TFLOPS executed incl. padding), compile 52.9s.
- `moe8_d1280_l10`: E=8, k=2, D=1280, L=10 — 1.116B total / 328.8M active, 94,361 tok/s, 193.1 TFLOPS.

Single-chip MoE is slower per token than the same-size dense model: expert weights are streamed for few tokens each and gather/scatter/sort overheads land on one chip. A grouped-GEMM micro-probe (in bench4_logs.txt) measured train-equivalent TFLOPS: dense GEMM pair 614, capacity-einsum grouped 490, `jax.lax.ragged_dot` 150 — ragged_dot lowers poorly on TPU here and was not integrated; MaxText production MoE uses Tokamax GMM Pallas kernels instead.

Hashed byte-trigram table (2^20 rows x 256 bf16, projected to D, added at embedding; dense-table emulation — real SparseCore offloads the sparse lookup/update, here the whole table takes a dense Adam step):

- `moe16_ngram`: 97,791 tok/s (-3.1% vs moe16), final loss 1.8354 vs 2.4749 at identical 122 steps.
- `moe8_ngram`: 93,074 tok/s (-1.4%), final loss 1.8728 vs 2.4734.

The table buys a large byte-level loss improvement for about 3% speed at this scale.

VM deleted immediately after artifact download and verified absent from the project.

Files: `bench4_tpu.py` (harness; supports MoE + n-gram configs), `bench4_results_all.json` (8 configs), `bench4_logs.txt` (dense, MoE, n-gram runs incl. first-attempt errors that were fixed (bincount length, uint32 hash), plus ragged_dot probes).
