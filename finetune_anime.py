"""
Minimal DDPM fine-tuning script — adapted from HF Diffusion Course Unit 2.2,
stripped to just the steps that matter, with the fixes we discussed:

  * smoothed loss logging (raw diffusion loss is noisy by design)
  * periodic image sampling to disk (the real signal, not the loss number)
  * gradient accumulation for a larger effective batch
  * fp16/bf16 autocast, device auto-detect (cuda / mps / cpu)
  * IMAGE_SIZE matched to the dataset so we don't upscale 64px -> 256px

Run:  python finetune_anime.py
Iterate by editing the CONFIG block below.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from diffusers import DDPMPipeline, DDIMScheduler
from tqdm.auto import tqdm


# ----------------------------- CONFIG ------------------------------------
@dataclass
class Config:
    base_model: str = "google/ddpm-celebahq-256"   # pretrained 256px face model — natural fit now
    dataset: str = "puruchinera/anime-faces-256"   # native 256x256 RGB (cols: image, rank, tags)
    image_size: int = 256       # matches both the base model AND the dataset
    batch_size: int = 4         # 256px is memory-heavy; lower to 4 if you OOM on MPS
    grad_accum: int = 4         # effective batch = batch_size * grad_accum = 32
    lr: float = 2e-5            # fine-tuning LR: keep small (1e-5..5e-5)
    num_epochs: int = 30        # the tutorial's 1-2 is a teaser; needs WAY more
    sample_every: int = 500     # save sample images every N optimizer steps
    num_sample_steps: int = 50  # DDIM inference steps when sampling
    max_train_images: int = -1  # -1 = all; set small (e.g. 2000) for quick smoke tests
    seed: int = 0
    out_dir: str = "runs/anime"


CFG = Config()
# -------------------------------------------------------------------------


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_dtype(device):
    if device.type == "cuda":
        return torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32  # cpu: no autocast benefit


def build_dataloader(cfg, device):
    dataset = load_dataset(cfg.dataset, split="train")
    if cfg.max_train_images > 0:
        dataset = dataset.select(range(min(cfg.max_train_images, len(dataset))))

    preprocess = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # -> [-1, 1]
    ])

    def transform(examples):
        images = [preprocess(img.convert("RGB")) for img in examples["image"]]
        return {"images": images}

    dataset.set_transform(transform)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)


@torch.no_grad()
def sample_grid(pipe, sched, cfg, device, n=8):
    """Generate a small batch of samples and return a tensor grid in [0,1]."""
    sched.set_timesteps(cfg.num_sample_steps)
    x = torch.randn(n, 3, cfg.image_size, cfg.image_size, device=device)
    for t in tqdm(sched.timesteps, leave=False, desc="sampling"):
        model_out = pipe.unet(x, t).sample
        x = sched.step(model_out, t, x).prev_sample
    return (x.clamp(-1, 1) + 1) / 2  # -> [0,1]


def save_samples(grid, path):
    from torchvision.utils import make_grid, save_image
    save_image(make_grid(grid, nrow=4), path)


def main():
    cfg = CFG
    torch.manual_seed(cfg.seed)
    device = pick_device()
    out = Path(cfg.out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    print(f"device={device}  image_size={cfg.image_size}  base={cfg.base_model}")

    # --- model + scheduler ---
    pipe = DDPMPipeline.from_pretrained(cfg.base_model).to(device)
    pipe.unet.train()
    sched = DDIMScheduler.from_pretrained(cfg.base_model)  # for fast sampling

    dataloader = build_dataloader(cfg, device)
    optimizer = torch.optim.AdamW(pipe.unet.parameters(), lr=cfg.lr)
    cast_dtype = autocast_dtype(device)

    # --- training loop ---
    global_step = 0
    smoothed = None
    for epoch in range(cfg.num_epochs):
        pbar = tqdm(dataloader, desc=f"epoch {epoch}")
        for i, batch in enumerate(pbar):
            clean = batch["images"].to(device)
            noise = torch.randn_like(clean)
            bs = clean.shape[0]
            timesteps = torch.randint(
                0, pipe.scheduler.config.num_train_timesteps, (bs,), device=device
            ).long()
            noisy = pipe.scheduler.add_noise(clean, noise, timesteps)

            with torch.autocast(device_type=device.type, dtype=cast_dtype,
                                 enabled=(device.type != "cpu")):
                pred = pipe.unet(noisy, timesteps).sample
                loss = F.mse_loss(pred, noise)

            (loss / cfg.grad_accum).backward()

            if (i + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(pipe.unet.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                # smoothed loss = the curve that actually means something
                lv = loss.item()
                smoothed = lv if smoothed is None else 0.99 * smoothed + 0.01 * lv
                pbar.set_postfix(loss=f"{lv:.4f}", smooth=f"{smoothed:.4f}")

                if global_step % cfg.sample_every == 0:
                    pipe.unet.eval()
                    grid = sample_grid(pipe, sched, cfg, device)
                    save_samples(grid, out / "samples" / f"step_{global_step:06d}.png")
                    pipe.unet.train()

        # checkpoint each epoch
        pipe.save_pretrained(out / "pipeline")

    print(f"done. pipeline saved to {out/'pipeline'}, samples in {out/'samples'}")


if __name__ == "__main__":
    main()
