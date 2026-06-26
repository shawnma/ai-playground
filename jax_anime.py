"""
JAX/Flax DDPM trained from scratch on anime faces (TPU-friendly).

Why from scratch: diffusers has no Flax port of the unconditional UNet2DModel,
so we cannot load the PyTorch celebahq weights in JAX. We define the UNet in
Flax/Linen and train the DDPM objective directly. This is the clean TPU path.

This module is import-safe and CPU-testable; the Colab notebook wraps `train_step`
in pmap to shard across the 8 TPU cores.
"""

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from flax.training import train_state


# ----------------------------- model -------------------------------------
def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half) / max(half - 1, 1))
    args = t[:, None].astype(jnp.float32) * freqs[None, :]
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


class ResBlock(nn.Module):
    out_ch: int

    @nn.compact
    def __call__(self, x, t_emb):
        h = jax.nn.swish(nn.GroupNorm(num_groups=8)(x))
        h = nn.Conv(self.out_ch, (3, 3), padding="SAME")(h)
        t = nn.Dense(self.out_ch)(jax.nn.swish(t_emb))
        h = h + t[:, None, None, :]
        h = jax.nn.swish(nn.GroupNorm(num_groups=8)(h))
        h = nn.Conv(self.out_ch, (3, 3), padding="SAME")(h)
        if x.shape[-1] != self.out_ch:
            x = nn.Conv(self.out_ch, (1, 1))(x)
        return x + h


class AttnBlock(nn.Module):
    @nn.compact
    def __call__(self, x):
        B, H, W, C = x.shape
        h = nn.GroupNorm(num_groups=8)(x)
        q = nn.Dense(C)(h).reshape(B, H * W, C)
        k = nn.Dense(C)(h).reshape(B, H * W, C)
        v = nn.Dense(C)(h).reshape(B, H * W, C)
        attn = jax.nn.softmax(jnp.einsum("bqc,bkc->bqk", q, k) / jnp.sqrt(C), axis=-1)
        out = jnp.einsum("bqk,bkc->bqc", attn, v).reshape(B, H, W, C)
        return x + nn.Dense(C)(out)


class Downsample(nn.Module):
    ch: int
    @nn.compact
    def __call__(self, x):
        return nn.Conv(self.ch, (3, 3), strides=(2, 2), padding="SAME")(x)


class Upsample(nn.Module):
    ch: int
    @nn.compact
    def __call__(self, x):
        B, H, W, C = x.shape
        x = jax.image.resize(x, (B, H * 2, W * 2, C), "nearest")
        return nn.Conv(self.ch, (3, 3), padding="SAME")(x)


class UNet(nn.Module):
    base: int = 64
    ch_mult: tuple = (1, 2, 4)
    num_res_blocks: int = 2
    attn_levels: tuple = (2,)        # apply attention at these (0-indexed) levels

    @nn.compact
    def __call__(self, x, t):
        temb = sinusoidal_embedding(t, self.base * 4)
        temb = nn.Dense(self.base * 4)(jax.nn.swish(nn.Dense(self.base * 4)(temb)))

        h = nn.Conv(self.base, (3, 3), padding="SAME")(x)
        hs = [h]
        # down
        for level, mult in enumerate(self.ch_mult):
            ch = self.base * mult
            for _ in range(self.num_res_blocks):
                h = ResBlock(ch)(h, temb)
                if level in self.attn_levels:
                    h = AttnBlock()(h)
                hs.append(h)
            if level != len(self.ch_mult) - 1:
                h = Downsample(ch)(h)
                hs.append(h)
        # middle
        mid = self.base * self.ch_mult[-1]
        h = ResBlock(mid)(h, temb)
        h = AttnBlock()(h)
        h = ResBlock(mid)(h, temb)
        # up
        for level, mult in reversed(list(enumerate(self.ch_mult))):
            ch = self.base * mult
            for _ in range(self.num_res_blocks + 1):
                h = jnp.concatenate([h, hs.pop()], axis=-1)
                h = ResBlock(ch)(h, temb)
                if level in self.attn_levels:
                    h = AttnBlock()(h)
            if level != 0:
                h = Upsample(ch)(h)
        # out
        h = jax.nn.swish(nn.GroupNorm(num_groups=8)(h))
        return nn.Conv(x.shape[-1], (3, 3), padding="SAME")(h)


# ----------------------------- diffusion ---------------------------------
@dataclass
class Diffusion:
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    betas: jnp.ndarray = field(default=None)
    acp: jnp.ndarray = field(default=None)      # alphas_cumprod

    def __post_init__(self):
        self.betas = jnp.linspace(self.beta_start, self.beta_end, self.timesteps)
        self.acp = jnp.cumprod(1.0 - self.betas)

    def add_noise(self, x0, noise, t):
        a = jnp.sqrt(self.acp[t])[:, None, None, None]
        b = jnp.sqrt(1.0 - self.acp[t])[:, None, None, None]
        return a * x0 + b * noise


def create_state(rng, model, image_size, lr):
    params = model.init(
        rng,
        jnp.ones((1, image_size, image_size, 3)),
        jnp.ones((1,), dtype=jnp.int32),
    )["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr))
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


# Pure per-device step. Notebook wraps this in pmap; tests wrap it in jit.
def train_step(state, batch, rng, diff: Diffusion):
    rng_t, rng_n = jax.random.split(rng)
    bs = batch.shape[0]
    t = jax.random.randint(rng_t, (bs,), 0, diff.timesteps)
    noise = jax.random.normal(rng_n, batch.shape)
    noisy = diff.add_noise(batch, noise, t)

    def loss_fn(params):
        pred = state.apply_fn({"params": params}, noisy, t)
        return jnp.mean((pred - noise) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads), loss


def make_sampler(model, diff: Diffusion, image_size, steps):
    """Returns a jitted DDIM sampler closure (avoids passing Diffusion as static)."""
    ts = jnp.linspace(diff.timesteps - 1, 0, steps).astype(jnp.int32)

    @partial(jax.jit, static_argnums=2)  # n (batch size) is a shape -> static
    def sample(params, rng, n):
        x = jax.random.normal(rng, (n, image_size, image_size, 3))

        def body(i, x):
            t = ts[i]
            t_prev = jnp.where(i + 1 < steps, ts[i + 1], 0)
            eps = model.apply({"params": params}, x, jnp.full((x.shape[0],), t))
            acp_t = diff.acp[t]
            acp_p = diff.acp[t_prev]
            x0 = (x - jnp.sqrt(1 - acp_t) * eps) / jnp.sqrt(acp_t)
            return jnp.sqrt(acp_p) * x0 + jnp.sqrt(1 - acp_p) * eps

        x = jax.lax.fori_loop(0, steps, body, x)
        return jnp.clip(x, -1, 1)

    return sample
