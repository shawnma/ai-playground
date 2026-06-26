import json

module_src = open("jax_anime.py").read()

md_intro = """# DDPM from scratch on anime faces — JAX/Flax on TPU

**Why from scratch:** `diffusers` has no Flax port of the unconditional `UNet2DModel`,
so JAX can't load the PyTorch celebahq weights. We define the UNet in Flax/Linen and
train the DDPM objective directly — the clean TPU path.

**Before you run:** *Runtime → Change runtime type → TPU* (v5e or v2-8/v3-8 all work).
Then run top to bottom. Watch the inline samples, not the loss (diffusion loss is noisy)."""

cell_install = """# 1. flax/optax/datasets. JAX with TPU support is preinstalled on the Colab TPU runtime.
# If the device check below shows CPU, uncomment the jax[tpu] line.
!pip install -q flax optax datasets
# !pip install -q "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html"""

cell_devices = """# 2. Confirm TPU + set caching
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import jax
print("jax", jax.__version__)
print("devices:", jax.devices())
print("local device count:", jax.local_device_count())"""

cell_cache = """# 3. (Optional) persistent HF cache on Drive so the dataset downloads only once,
#    and login for faster downloads. Skip if you don't care.
USE_DRIVE_CACHE = False  # set True to mount Drive
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)

# from huggingface_hub import notebook_login; notebook_login()  # optional"""

cell_module = "# 4. Model + diffusion + sampler (verified Flax/Linen UNet)\n" + module_src

cell_config_data = '''# 5. Config + data pipeline
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from datasets import load_dataset


@dataclass
class Config:
    dataset: str = "puruchinera/anime-faces-256"  # native 256px; we downscale
    image_size: int = 64        # from-scratch UNet: start at 64; raise later if you want
    base: int = 64              # UNet width
    ch_mult: tuple = (1, 2, 4)
    num_res_blocks: int = 2
    attn_levels: tuple = (2,)
    global_batch: int = 64      # MUST be divisible by local_device_count()
    lr: float = 2e-4            # from scratch -> higher LR than fine-tuning
    num_steps: int = 20000      # from scratch needs many steps; bump for quality
    sample_every: int = 1000
    num_sample_steps: int = 50  # DDIM steps when sampling
    sample_n: int = 8
    max_train_images: int = -1  # -1 = all; set 2000 for a quick smoke test
    seed: int = 0
    out_dir: str = "runs/anime_jax"


CFG = Config()

ds = load_dataset(CFG.dataset, split="train")
if CFG.max_train_images > 0:
    ds = ds.select(range(min(CFG.max_train_images, len(ds))))
print("dataset size:", len(ds))


def batch_iter(ds, global_bs, S, n_dev, seed):
    """Infinite iterator of [n_dev, per_dev, S, S, 3] float32 batches in [-1, 1]."""
    epoch = 0
    while True:
        shuffled = ds.shuffle(seed=seed + epoch)
        for b in shuffled.iter(batch_size=global_bs, drop_last_batch=True):
            arr = np.stack([
                np.asarray(im.convert("RGB").resize((S, S)), dtype=np.float32)
                for im in b["image"]
            ])
            arr = arr / 127.5 - 1.0
            yield arr.reshape(n_dev, global_bs // n_dev, S, S, 3)
        epoch += 1'''

cell_train = '''# 6. Train (pmap across all TPU cores)
import time
import jax, jax.numpy as jnp
import matplotlib.pyplot as plt
from flax.jax_utils import replicate, unreplicate

n_dev = jax.local_device_count()
assert CFG.global_batch % n_dev == 0, f"global_batch must be divisible by {n_dev}"
print(f"{n_dev} device(s), per-device batch = {CFG.global_batch // n_dev}")

model = UNet(base=CFG.base, ch_mult=CFG.ch_mult,
             num_res_blocks=CFG.num_res_blocks, attn_levels=CFG.attn_levels)
diff = Diffusion()
rng = jax.random.PRNGKey(CFG.seed)
rng, init_rng = jax.random.split(rng)
state = create_state(init_rng, model, CFG.image_size, CFG.lr)
nparams = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
print(f"params: {nparams/1e6:.1f}M")
state = replicate(state)


def pstep(state, batch, rng):
    rng_t, rng_n = jax.random.split(rng)
    bs = batch.shape[0]
    t = jax.random.randint(rng_t, (bs,), 0, diff.timesteps)
    noise = jax.random.normal(rng_n, batch.shape)
    noisy = diff.add_noise(batch, noise, t)

    def loss_fn(p):
        pred = state.apply_fn({"params": p}, noisy, t)
        return jnp.mean((pred - noise) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    grads = jax.lax.pmean(grads, "batch")   # average grads across cores
    loss = jax.lax.pmean(loss, "batch")
    return state.apply_gradients(grads=grads), loss


p_step = jax.pmap(pstep, axis_name="batch")
sampler = make_sampler(model, diff, CFG.image_size, CFG.num_sample_steps)
out = Path(CFG.out_dir); (out / "samples").mkdir(parents=True, exist_ok=True)


def show(imgs, title):
    imgs = np.clip((np.asarray(imgs) + 1) / 2, 0, 1)
    n = imgs.shape[0]
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.2))
    for ax, im in zip(np.atleast_1d(axes), imgs):
        ax.imshow(im); ax.axis("off")
    fig.suptitle(title); plt.show()


data = batch_iter(ds, CFG.global_batch, CFG.image_size, n_dev, CFG.seed)
smoothed, t0 = None, time.time()
for step in range(1, CFG.num_steps + 1):
    batch = jnp.asarray(next(data))
    rng, sk = jax.random.split(rng)
    state, loss = p_step(state, batch, jax.random.split(sk, n_dev))
    lv = float(loss[0])
    smoothed = lv if smoothed is None else 0.99 * smoothed + 0.01 * lv

    if step % 50 == 0:
        ips = step / (time.time() - t0)
        print(f"step {step:6d}  loss {lv:.4f}  smooth {smoothed:.4f}  {ips:.1f} it/s")

    if step % CFG.sample_every == 0:
        params = unreplicate(state).params
        rng, sk = jax.random.split(rng)
        imgs = sampler(params, sk, CFG.sample_n)
        show(imgs, f"step {step}  (smooth loss {smoothed:.4f})")

print("done")'''

cell_sample = '''# 7. Generate a fresh batch any time
params = unreplicate(state).params
rng, sk = jax.random.split(rng)
show(sampler(params, sk, CFG.sample_n), "samples")'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


nb = {
    "cells": [
        md(md_intro),
        code(cell_install),
        code(cell_devices),
        code(cell_cache),
        code(cell_module),
        code(cell_config_data),
        code(cell_train),
        code(cell_sample),
    ],
    "metadata": {
        "accelerator": "TPU",
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open("finetune_anime_jax_tpu.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote finetune_anime_jax_tpu.ipynb with", len(nb["cells"]), "cells")
