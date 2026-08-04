# Biomedical CLIP Soft-Prompt Distillation

A soft-prompt learning project on top of a frozen CLIP model, applied to chest X-ray classification. Built as a university project.

## What this does

Starting from a frozen OpenCLIP model (ViT-B/32, LAION-2B) and a handful of hand-written, radiology-style **hard prompts** (one per finding — Pneumonia, Atelectasis, Cardiomegaly, No Finding), the notebook learns a compact **soft prompt** per class: 8 learnable embedding vectors that get spliced into the text encoder's input in place of the first 8 real tokens.

The soft prompt isn't trained with a classification loss. Instead, it's **distilled** to reproduce the hard prompt's behavior: for every training image, the loss is the MSE between "image similarity to the hard prompt" (teacher) and "image similarity to the soft prompt" (student). A small residual adapter (a CLIP-Adapter-style 2-layer MLP bottleneck, blended with the original image feature via a learnable coefficient) is trained jointly on the image side.

The second half of the notebook asks what the learned soft prompts actually captured:

- **Ablation study** — remove key medical terms (e.g. "consolidation", "pneumonia") from the Pneumonia hard prompt and measure how much the hard-prompt similarity drops vs. how much the soft-prompt similarity drops, as a proxy for whether the soft prompt actually latched onto the same words.
- **Concept alignment** — encode a bank of clinical finding phrases (consolidation, cardiomegaly, pleural effusion, etc.) with the frozen text encoder, then measure how closely each learned soft prompt aligns with each concept — both a detailed view for Pneumonia and a heatmap across all four classes.

## Requirements

```bash
pip install medmnist open_clip_torch torch torchvision pillow matplotlib seaborn pandas
```

Written for Google Colab (mounts Google Drive for dataset caching) with a GPU runtime; the ChestMNIST download and training loop will run on CPU but considerably slower.

## Dataset

[ChestMNIST](https://medmnist.com/), part of the MedMNIST v2 benchmark — 224×224 chest X-rays derived from the NIH ChestX-ray14 dataset. If you reuse this dataset elsewhere, MedMNIST asks for a citation:

> Yang, J. et al. "MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification." *Scientific Data* 10, 41 (2023).

## Notes

- The MSE-to-a-teacher-similarity objective was a deliberate choice over a standard contrastive/classification loss — it directly optimizes the soft prompt to *behave like* the hard prompt, which is what the later interpretability analysis is checking.
- The adapter uses a learnable `alpha` to blend adapted and original features rather than replacing the CLIP feature outright — this keeps training stable early on, since `alpha` starts at 0.5 rather than forcing the adapter to be immediately load-bearing.
- Soft-prompt "meaning" is probed by encoding `[SOS] + 8 soft tokens + [EOS]` on its own, with no class-specific hard text attached — this isolates what the 8 learned vectors mean by themselves, separate from whatever text they were distilled against.
