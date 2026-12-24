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

## Why this exists

Independent-researcher pilot validating Trillium v6e access, JAX bring-up and from-scratch pre-training throughput/cost on the cheapest TPU shape, ahead of a TPU Research Cloud application for multi-chip pre-training experiments. Corpus: TinyStories (roneneldan) via Hugging Face datasets.
