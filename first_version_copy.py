"""
WGAN-GP Face Generator — 256×256
=================================
Dataset  : folder of 256×256 face images (JPG/PNG)
Hardware : CPU (works), GPU/MPS (recommended — see tips at bottom)
Install  : pip install torch torchvision pillow tqdm

Usage:
    python wgan_gp_faces.py --data_dir ./your_images --epochs 200

Outputs:
    checkpoints/   — saved model weights every N epochs
    samples/       — generated face grids every N steps
"""

import argparse
import os
import math
import time

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# Add metrics imports
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore
    METRICS_AVAILABLE = True
except ImportError:
    print("[warn] torchmetrics not installed. Install with: pip install torchmetrics")
    print("       FID and Inception Score will not be calculated.")
    METRICS_AVAILABLE = False

# ─────────────────────────── CLI ────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir",    type=str,   default="./data_dir",
                    help="Root folder. Images can be directly inside or in one sub-folder.")
parser.add_argument("--image_size",  type=int,   default=256)
parser.add_argument("--latent_dim",  type=int,   default=128)
parser.add_argument("--channels",    type=int,   default=3)
parser.add_argument("--batch_size",  type=int,   default=16,
                    help="Keep ≤8 on CPU. 16–32 on RTX 5060.")
parser.add_argument("--epochs",      type=int,   default=500)
parser.add_argument("--lr",          type=float, default=1e-4,
                    help="WGAN-GP default: 1e-4 for both G and D.")
parser.add_argument("--n_critic",    type=int,   default=5,
                    help="D steps per G step. 5 is the WGAN-GP default.")
parser.add_argument("--lambda_gp",   type=float, default=10.0,
                    help="Gradient penalty coefficient.")
parser.add_argument("--sample_every",type=int,   default=100,
                    help="Save a grid of samples every N D-steps.")
parser.add_argument("--save_every",  type=int,   default=10,
                    help="Save checkpoint every N epochs.")
parser.add_argument("--out_dir",     type=str,   default="./output")
parser.add_argument("--num_workers", type=int,   default=0,
                    help="0 is safest on Windows/CPU. 2–4 if on Linux/GPU.")
args = parser.parse_args()

# ─────────────────────── Building blocks ────────────────────────────────────

def weights_init(m):
    """DCGAN-style weight init."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class GenBlock(nn.Module):
    """Upsample block: ConvTranspose → BN → ReLU."""
    def __init__(self, in_ch, out_ch, kernel=4, stride=2, pad=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel, stride, pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DiscBlock(nn.Module):
    """Downsample block: Conv → InstanceNorm → LeakyReLU.
    Note: WGAN-GP uses InstanceNorm (or no norm) instead of BatchNorm in D,
    because BatchNorm interferes with the gradient penalty computation."""
    def __init__(self, in_ch, out_ch, kernel=4, stride=2, pad=1, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel, stride, pad, bias=False)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────── Generator ──────────────────────────────────────────
#
# Noise (128) → Linear → 4×4×512
# → 8×8×256 → 16×16×128 → 32×32×64 → 64×64×32 → 128×128×16 → 256×256×3
# (6 upsampling blocks for 256×256)

class Generator(nn.Module):
    def __init__(self, latent_dim=128, channels=3, base_feat=512):
        super().__init__()
        self.init_size = 4
        self.fc = nn.Linear(latent_dim, base_feat * self.init_size ** 2)

        # 4→8→16→32→64→128→256  (6 blocks)
        self.blocks = nn.Sequential(
            GenBlock(base_feat,       base_feat // 2),   # 4→8,   512→256
            GenBlock(base_feat // 2,  base_feat // 4),   # 8→16,  256→128
            GenBlock(base_feat // 4,  base_feat // 8),   # 16→32, 128→64
            GenBlock(base_feat // 8,  base_feat // 16),  # 32→64,  64→32
            GenBlock(base_feat // 16, base_feat // 32),  # 64→128, 32→16
        )
        self.final = nn.Sequential(
            nn.ConvTranspose2d(base_feat // 32, channels, 4, 2, 1, bias=False),
            nn.Tanh(),                                   # 128→256, output [-1,1]
        )
        self.apply(weights_init)

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), -1, self.init_size, self.init_size)  # B,512,4,4
        x = self.blocks(x)
        return self.final(x)


# ─────────────────────── Discriminator (Critic) ─────────────────────────────
#
# 256×256×3 → 128 → 64 → 32 → 16 → 8 → 4 → scalar
# No Sigmoid — WGAN-GP outputs a raw score (Wasserstein distance estimate)

class Discriminator(nn.Module):
    def __init__(self, channels=3, base_feat=64):
        super().__init__()
        self.blocks = nn.Sequential(
            DiscBlock(channels,       base_feat,      norm=False),  # 256→128
            DiscBlock(base_feat,      base_feat * 2),               # 128→64
            DiscBlock(base_feat * 2,  base_feat * 4),               # 64→32
            DiscBlock(base_feat * 4,  base_feat * 8),               # 32→16
            DiscBlock(base_feat * 8,  base_feat * 16),              # 16→8
            DiscBlock(base_feat * 16, base_feat * 32),              # 8→4
        )
        self.fc = nn.Linear(base_feat * 32 * 4 * 4, 1)
        self.apply(weights_init)

    def forward(self, x):
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ─────────────────────── Inference helper ───────────────────────────────────

def generate(n=16, checkpoint=None, out_path="generated.png"):
    """Load a checkpoint and generate n faces."""
    g = Generator(latent_dim=args.latent_dim, channels=args.channels).to(DEVICE)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=DEVICE)
        g.load_state_dict(ckpt["G_state"])
    g.eval()
    with torch.no_grad():
        z = torch.randn(n, args.latent_dim, device=DEVICE)
        imgs = (g(z) + 1) / 2
    vutils.save_image(imgs, out_path, nrow=int(math.sqrt(n)))
    print(f"Saved {n} generated faces → {out_path}")

# ─────────────────────── Check for existing checkpoints ─────────────────────

# ─────────────────────── Device ─────────────────────────────────────────────

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"[info] Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print("[info] CUDA enabled. RTX 5060 should handle batch sizes around 16–32 for 256×256.")
elif DEVICE.type == "cpu":
    print("[warn] CPU training is very slow for 256×256.")
    print("       Consider reducing --image_size to 64 for quick experiments.")

ckpt_dir = f"{args.out_dir}/checkpoints"
if os.path.isdir(ckpt_dir):
    ckpts = [f for f in os.listdir(ckpt_dir) if f.endswith('.pt')]
    if ckpts:
        # Found checkpoints - generate images
        latest = max(ckpts, key=lambda x: int(x.split('_')[1].split('.')[0]))
        checkpoint_path = os.path.join(ckpt_dir, latest)
        print(f"[info] Found trained model: {checkpoint_path}")
        generate(n=16, checkpoint=checkpoint_path, out_path=f"{args.out_dir}/generated_faces.png")
print(f"[info] Generation complete! Check output/generated_faces.png")
exit(0)

# ─────────────────────── Evaluation Function ───────────────────────────────

def evaluate_model_metrics(checkpoint_path, data_loader, device, num_samples=256):
    """Evaluate FID and Inception Score for a trained model"""
    if not METRICS_AVAILABLE:
        print("[error] torchmetrics not available. Install with: pip install torchmetrics")
        return None, None, None
    
    fid = FrechetInceptionDistance(feature=2048).to(device)
    is_metric = InceptionScore().to(device)
    
    # Load model
    g = Generator(latent_dim=args.latent_dim, channels=args.channels).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    g.load_state_dict(ckpt["G_state"])
    g.eval()
    
    print(f"[info] Evaluating model: {checkpoint_path}")
    
    with torch.no_grad():
        # Collect real images
        real_images = []
        for imgs, _ in data_loader:
            real_images.append(imgs.to(device))
            if len(real_images) * imgs.size(0) >= num_samples:
                break
        real_batch = torch.cat(real_images)[:num_samples]
        real_batch = (real_batch + 1) / 2  # Denormalize to [0,1]
        
        # Generate fake images
        fake_images = []
        batches_needed = num_samples // args.batch_size + 1
        for _ in range(batches_needed):
            z = torch.randn(args.batch_size, args.latent_dim, device=device)
            fakes = g(z)
            fakes = (fakes + 1) / 2  # Denormalize
            fake_images.append(fakes)
        fake_batch = torch.cat(fake_images)[:num_samples]
        
        # Calculate metrics
        fid.update(real_batch, real=True)
        fid.update(fake_batch, real=False)
        fid_score = fid.compute()
        
        is_metric.update(fake_batch)
        is_mean, is_std = is_metric.compute()
        
        return fid_score.item(), is_mean.item(), is_std.item()

# No checkpoints found - start training
print("[info] No trained model found. Starting training...")

args.data_dir = os.path.abspath(os.path.expanduser(args.data_dir))
if not os.path.isdir(args.data_dir):
    fallback_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "data_dir"))
    if os.path.isdir(fallback_dir):
        args.data_dir = fallback_dir
    else:
        raise FileNotFoundError(
            f"Dataset folder not found: {args.data_dir}. "
            "Place images in './data_dir' or pass --data_dir path."
        )

os.makedirs(f"{args.out_dir}/samples",      exist_ok=True)
os.makedirs(f"{args.out_dir}/checkpoints",  exist_ok=True)


# ─────────────────────── Dataset ────────────────────────────────────────────
# ImageFolder expects: data_dir/class_name/img.jpg  OR  data_dir/img.jpg
# If your images sit flat in data_dir with no sub-folders, we create a
# thin wrapper that treats the whole dir as one class.

class FlatImageFolder(torch.utils.data.Dataset):
    EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root, transform=None):
        self.paths = [
            os.path.join(root, f) for f in os.listdir(root)
            if os.path.splitext(f)[1].lower() in self.EXTS
        ]
        if not self.paths:
            raise RuntimeError(
                f"No images found in {root}. "
                "Make sure your images are directly inside that folder."
            )
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0  # dummy label


transform = T.Compose([
    T.Resize((args.image_size, args.image_size)),
    T.RandomHorizontalFlip(),          # free augmentation for faces
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5],       # maps [0,1] → [-1,1] to match Tanh
                [0.5, 0.5, 0.5]),
])

# Try ImageFolder first (sub-folder layout), else fall back to flat layout
try:
    dataset = ImageFolder(root=args.data_dir, transform=transform)
    if len(dataset) == 0:
        raise RuntimeError("empty")
except Exception:
    dataset = FlatImageFolder(root=args.data_dir, transform=transform)

print(f"[info] Dataset size: {len(dataset)} images")

loader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=args.num_workers,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=True,
)


# ─────────────────────── Gradient Penalty ───────────────────────────────────

def gradient_penalty(critic, real, fake, device):
    """
    WGAN-GP gradient penalty.
    Interpolates between real and fake samples, runs through critic,
    penalises gradients whose L2 norm deviates from 1.
    """
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, 1, device=device)  # random interpolation weight
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    d_interp = critic(interpolated)

    gradients = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradients = gradients.view(B, -1)
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gp


# ─────────────────────── Models & Optimisers ────────────────────────────────

G = Generator(latent_dim=args.latent_dim, channels=args.channels).to(DEVICE)
D = Discriminator(channels=args.channels).to(DEVICE)

opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.9))
opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.0, 0.9))
# Note: WGAN-GP uses β₁=0 (no momentum), β₂=0.9 — different from standard GANs

# Fixed noise for consistent sample monitoring
fixed_noise = torch.randn(16, args.latent_dim, device=DEVICE)

# Initialize metrics for evaluation
if METRICS_AVAILABLE:
    fid_metric = FrechetInceptionDistance(feature=2048).to(DEVICE)
    is_metric = InceptionScore().to(DEVICE)
    print("[info] FID and Inception Score metrics initialized")
else:
    fid_metric = None
    is_metric = None

print(f"[info] Generator params     : {sum(p.numel() for p in G.parameters()):,}")
print(f"[info] Discriminator params : {sum(p.numel() for p in D.parameters()):,}")


# ─────────────────────── Training Loop ──────────────────────────────────────

global_step = 0

for epoch in range(1, args.epochs + 1):
    epoch_start = time.time()
    G.train(); D.train()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)

    for real_imgs, _ in pbar:
        real_imgs = real_imgs.to(DEVICE)
        B = real_imgs.size(0)

        # ── Train Discriminator (critic) n_critic times ──────────────────
        for _ in range(args.n_critic):
            z = torch.randn(B, args.latent_dim, device=DEVICE)
            fake_imgs = G(z).detach()            # no G gradients here

            d_real  = D(real_imgs).mean()
            d_fake  = D(fake_imgs).mean()
            gp      = gradient_penalty(D, real_imgs, fake_imgs, DEVICE)

            # Wasserstein loss: maximise E[D(real)] - E[D(fake)]
            # = minimise E[D(fake)] - E[D(real)]
            d_loss  = d_fake - d_real + args.lambda_gp * gp

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

        # ── Train Generator once ─────────────────────────────────────────
        z = torch.randn(B, args.latent_dim, device=DEVICE)
        fake_imgs = G(z)
        g_loss = -D(fake_imgs).mean()            # fool critic → push D(fake) high

        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        global_step += 1

        pbar.set_postfix({
            "D": f"{d_loss.item():.3f}",
            "G": f"{g_loss.item():.3f}",
            "W":  f"{(d_real - d_fake).item():.3f}",  # Wasserstein estimate
        })

        # ── Save sample grid ─────────────────────────────────────────────
        if global_step % args.sample_every == 0:
            G.eval()
            with torch.no_grad():
                samples = G(fixed_noise)
                # Denormalise from [-1,1] back to [0,1]
                samples = (samples + 1) / 2
            vutils.save_image(
                samples,
                f"{args.out_dir}/samples/step_{global_step:07d}.png",
                nrow=4, normalize=False,
            )
            G.train()

    elapsed = time.time() - epoch_start
    
    # Calculate FID and IS every 10 epochs
    fid_score = is_mean = is_std = None
    if METRICS_AVAILABLE and epoch % 10 == 0:
        G.eval()
        with torch.no_grad():
            # Get real images from current loader
            real_imgs = next(iter(loader))[0][:50].to(DEVICE)  # Use subset for speed
            real_imgs = (real_imgs + 1) / 2  # Denormalize to [0,1]
            
            # Generate fake images
            z = torch.randn(50, args.latent_dim, device=DEVICE)
            fake_imgs = G(z)
            fake_imgs = (fake_imgs + 1) / 2  # Denormalize to [0,1]
            
            # Update metrics
            fid_metric.update(real_imgs, real=True)
            fid_metric.update(fake_imgs, real=False)
            is_metric.update(fake_imgs)
            
            # Compute scores
            fid_score = fid_metric.compute().item()
            is_mean, is_std = is_metric.compute()
            is_mean, is_std = is_mean.item(), is_std.item()
            
            # Reset for next calculation
            fid_metric.reset()
            is_metric.reset()
        G.train()
    
    # Print epoch summary with metrics
    metrics_str = ""
    if fid_score is not None:
        metrics_str = f" | FID: {fid_score:.2f} | IS: {is_mean:.2f}±{is_std:.2f}"
    
    print(
        f"Epoch {epoch:4d}/{args.epochs} | "
        f"D: {d_loss.item():+.4f} | G: {g_loss.item():+.4f} | "
        f"W: {(d_real-d_fake).item():+.4f}{metrics_str} | "
        f"{elapsed:.1f}s"
    )

    # ── Save checkpoint ───────────────────────────────────────────────────
    if epoch % args.save_every == 0:
        ckpt_path = f"{args.out_dir}/checkpoints/epoch_{epoch:04d}.pt"
        torch.save({
            "epoch": epoch,
            "G_state": G.state_dict(),
            "D_state": D.state_dict(),
            "opt_G":   opt_G.state_dict(),
            "opt_D":   opt_D.state_dict(),
        }, ckpt_path)
        print(f"  [ckpt] Saved → {ckpt_path}")


# ─────────────────────── Final Evaluation ───────────────────────────────────

if METRICS_AVAILABLE:
    print("\n[info] Calculating final model metrics...")
    G.eval()
    with torch.no_grad():
        # Collect more samples for better metrics
        real_samples = []
        fake_samples = []
        
        # Get real images
        for imgs, _ in loader:
            real_samples.append(imgs.to(DEVICE))
            if len(real_samples) >= 20:  # ~320 images for batch_size=16
                break
        
        real_batch = torch.cat(real_samples)[:256]  # Use 256 images
        real_batch = (real_batch + 1) / 2  # Denormalize
        
        # Generate fake images
        for _ in range(16):  # Generate 256 fake images
            z = torch.randn(16, args.latent_dim, device=DEVICE)
            fakes = G(z)
            fakes = (fakes + 1) / 2
            fake_samples.append(fakes)
        
        fake_batch = torch.cat(fake_samples)
        
        # Calculate final metrics
        fid_metric.update(real_batch, real=True)
        fid_metric.update(fake_batch, real=False)
        final_fid = fid_metric.compute().item()
        
        is_metric.update(fake_batch)
        final_is_mean, final_is_std = is_metric.compute()
        
        print("╔══════════════════════════════════════════════════════════════╗")
        print("║                      FINAL METRICS                           ║")
        print("╠══════════════════════════════════════════════════════════════╣")
        print(f"║  Fréchet Inception Distance (FID):     {final_fid:>8.2f}           ║")
        print(f"║  Inception Score (IS):                 {final_is_mean.item():>8.2f} ± {final_is_std.item():.2f}    ║")
        print("╠══════════════════════════════════════════════════════════════╣")
        print("║  FID < 50: Excellent    |   FID < 100: Good    |   FID > 100: Poor  ║")
        print("║  IS > 8.0: Excellent    |   IS > 6.0: Good     |   IS < 4.0: Poor   ║")
        print("╚══════════════════════════════════════════════════════════════╝")


# ─────────────────────── CPU tips ────────────────────────────────────────────
"""
CPU TRAINING TIPS
─────────────────
256×256 on CPU is very slow (~1–5 min/epoch depending on dataset size).
Here are ways to make it feasible:

1. Start at 64×64 first:
       python wgan_gp_faces.py --image_size 64 --batch_size 32
   Train until G produces recognisable faces, then scale up.

2. Reduce dataset size for prototyping:
   Use 500–1000 images to verify the pipeline runs, then scale to full set.

3. Reduce model size for CPU:
   Pass --batch_size 4 and edit base_feat=256 in Generator/Discriminator.

4. Free GPU options:
   - Google Colab (free T4): upload this script, run as-is with --batch_size 32
   - Kaggle Notebooks (free P100): same approach

5. Mixed-precision on GPU (add to training loop for ~2× speedup):
       from torch.cuda.amp import autocast, GradScaler
       scaler = GradScaler()
       with autocast():
           ...
"""
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore

def evaluate_model(checkpoint_path, data_loader, device):
    """Evaluate FID and IS for a trained model"""
    fid = FrechetInceptionDistance(feature=2048).to(device)
    is_metric = InceptionScore().to(device)
    
    # Load model
    g = Generator(latent_dim=128, channels=3).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    g.load_state_dict(ckpt["G_state"])
    g.eval()
    
    # Get real images
    real_images = []
    for imgs, _ in data_loader:
        real_images.append(imgs)
        if len(real_images) * imgs.size(0) >= 1000:  # Use ~1000 images
            break
    real_images = torch.cat(real_images)[:1000].to(device)
    real_images = (real_images + 1) / 2  # Denormalize to [0,1]
    
    # Generate fake images
    with torch.no_grad():
        fake_images = []
        for _ in range(10):  # Generate in batches
            z = torch.randn(100, 128, device=device)
            fakes = g(z)
            fakes = (fakes + 1) / 2  # Denormalize
            fake_images.append(fakes)
        fake_images = torch.cat(fake_images)
    
    # Calculate metrics
    fid.update(real_images, real=True)
    fid.update(fake_images, real=False)
    fid_score = fid.compute()
    
    is_metric.update(fake_images)
    is_mean, is_std = is_metric.compute()
    
    return fid_score.item(), is_mean.item(), is_std.item()

# Use it like:
fid_score, is_mean, is_std = evaluate_model(
    "output/checkpoints/epoch_0200.pt", 
    loader, 
    DEVICE
)
print(f"FID: {fid_score:.2f}, IS: {is_mean:.2f}±{is_std:.2f}")
