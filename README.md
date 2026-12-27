# Adel-Hua (画) v0.1.0

**470.49 KiB** 1.58-bit Wavelet-Isometric Rectified Flow image generator & interactive editor — **2–4 step millisecond generation**, **0 B VAE (exact orthogonal 2D Haar wavelet space)**, **0 Attention**, and native **Mask Inpainting, Exact ODE Flow Inversion (`54.58 dB` / `0.9999 SSIM`), Semantic Class Editing & Sketch-to-Image**, packaged as a Python library, CLI, and freestanding **22.74 KiB** WebAssembly Studio (0 JS imports).

- **Live Browser Canvas Studio**: https://lightjunction.github.io/adel-hua/
- **Repository**: https://github.com/LIghtJUNction/adel-hua

### 4-Step Single-Pass Samples (4 NFE, No CFG, `470.49 KiB` Weights) & Real-Image Editing Showcase

| 4-Step Generation (10 Classes × 10 Samples) | Real Test-Image Editing (Orig / Hole / Inpaint / Inversion / Edit) |
| :---: | :---: |
| ![4-step samples](docs/samples_s2_4step_euler.png) | ![editing showcase](docs/edits_showcase.png) |

## Head-to-Head Showdown (CIFAR-10, 5,000 Generated Images vs 10,000 Held-Out Test)

All models trained on the exact same CIFAR-10 split and scored by the exact same frozen CIFAR-10 ResNet-18 feature evaluator (`Real Test Acc = 83.12%`, `Real cIS = 6.345`):

| Model | Disk Size | Size vs Adel | Params | 4-Step cFID ↓ | 4-Step cIS ↑ | 4-Step ClsAcc ↑ | Std-Step cFID ↓ | Std-Step ClsAcc ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Adel-Hua v1 (1.58-bit Wavelet Flow + 2-RF)** | **470.49 KiB** | **1.00×** | **1,634,316** | **2.710** *(4 NFE, no CFG)* | **5.633** | **77.06%** | **1.352** *(S1 12-st)* / **2.347** *(S2 7 NFE)* | **84.70%** *(S1)* / **77.06%** *(S2)* |
| FP32 Patch-DiT Flow *(Iso-Size)* | 566.62 KiB | 1.20× | 145,056 | 17.262 *(8 NFE)* | 1.954 | 24.04% | 18.317 *(32 NFE)* | 24.16% |
| FP32 U-Net DDPM *(Iso-Size)* | 828.32 KiB | 1.76× | 212,051 | 15.406 *(8 NFE)* | 2.571 | 20.76% | 7.488 *(40 NFE)* | 34.26% |
| FP32 Patch-DiT Flow *(16.4× larger)* | 7,710.38 KiB | 16.39× | 1,973,856 | 7.636 *(8 NFE)* | 4.411 | 67.72% | 1.640 *(32 NFE)* | 83.94% |
| FP32 U-Net DDPM *(20.8× larger)* | 9,770.82 KiB | 20.77× | 2,501,331 | 3.333 *(8 NFE)* | 4.996 | 69.30% | 0.830 *(40 NFE)* | 85.42% |

### Key Highlights
- **Crushes every baseline at 4-step fast generation** — beating even a **16.4× larger FP32 Patch-DiT** (`2.710 vs 7.636 cFID`) and a **20.8× larger FP32 U-Net DDPM** (`2.710 vs 3.333 cFID`, `77.06% vs 69.30%`) with **half the NFE (`4` vs `8`)**!
- **Even at full steps**, Stage 1 `470.49 KiB` Adel-Hua (`cFID = 1.352`, `cIS = 6.508`, `ClsAcc = 84.70%`) **beats the 16.4× larger `7.53 MiB` FP32 Patch-DiT (`cFID = 1.640`, `ClsAcc = 83.94%`)**.
- **Native Zero-Drift Image Editing** (200 held-out real CIFAR-10 test photos):
  - **Center 16×16 Mask Inpainting**: `PSNR = 17.18 dB`, `SSIM = 0.7953`, unmasked pixel error `0.00`
  - **Exact ODE Flow Inversion (`t: 0 → 0.55 → 0`)**: **`PSNR = 54.58 dB`, `SSIM = 0.9999`** (zero-drift `SO(4)` orthogonality `||Q^T Q - I|| = 2.38e-7`)
- **Edge & Browser Speed** (single mobile ARM64 CPU core, freestanding `22.74 KiB` WASM32, 0 JS imports):
  - **2-step Euler**: `72.1 ms/img` (`cFID = 3.48`, `ClsAcc = 76.74%`)
  - **4-step Euler**: `138.2 ms/img` (`cFID = 2.71`, `ClsAcc = 77.06%`)

## Architecture (`ADH1`, `481,780 B` = `470.49 KiB`)

1. **Zero-Parameter Orthogonal 2D Haar Wavelet Space (`32×32×3 ↔ 16×16×12`)**: Lossless (`PSNR = ∞`), preserves isotropic Gaussian noise (`H^T H = I`), decouples low-frequency structure (`LL`) from sharp edges (`LH/HL/HH`), 4× spatial speedup.
2. **3-Level Wavelet-Isometric U-Flow (`16×16 C=64 ↔ 8×8 C=128 ↔ 4×4 C=192`)**:
   - Exact **`SO(4)^{C/4}` 6-Givens Continuous Orthogonal Rotations** (time-modulated, spectral norm strictly `1.0`)
   - $O(N)$ **Axial Spatial Mixing** (`8×8`) + **Global Spatial Mixing** (`4×4`) for 100% full-image receptive field with zero quadratic Self-Attention
   - **BitNet b1.58 Ternary Linear (`1,548,288` trits packed Base-3, 5 trits/byte, `39.0%` zeros)** + `86,028` FP16 continuous control parameters
3. **2-RF Reflow + CFG Guidance Distillation (+0 bytes)**: Straightens ODE trajectories and distills CFG sharpness into single-pass 2–4 step generation while preserving exact real-image inversion.

## Quickstart

```bash
pip install "adel-hua[fast]"

# Fast 4-step generation (10 CIFAR-10 classes, EN or ZH names)
adel-hua gen --class 汽车 --steps 4 --seed 2026 -o car.png

# Local mask inpainting
adel-hua inpaint car.png --mask center --class 飞机 --steps 8 -o inpainted.png

# Exact ODE flow inversion + semantic class editing
adel-hua edit car.png --from 汽车 --to 卡车 --strength 0.55 -o truck.png

# Bit-exact verification & local Browser Canvas Studio (WASM)
adel-hua verify
adel-hua serve --port 8000
```

```python
import adel_hua

res = adel_hua.generate("horse", steps=4, seed=2026)
res.save("horse.png", scale=4)

# Exact flow inversion + semantic editing
edited = adel_hua.edit(res.rgb_f32, src_cls="horse", dst_cls="deer", t_edit=0.55)
edited.save("deer.png", scale=4)
```

## License

MIT License — Copyright (c) 2026 LIghtJUNction.
