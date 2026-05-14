# BSP Paired Training Experiment Summary

## Setup

The BSP training pairs are plain photo-to-line-art image pairs under `training-data/input` and `training-data/output`. They do not include the facial landmarks, part masks, or auxiliary networks expected by the full APDrawingGAN++ local pipeline, so the experiments used a global-only paired image setup.

I added a `--global_only` option to disable local facial-part branches, auxiliary losses, masks, and local discriminators. I also added small training knobs for global GAN weight and optional target-line-weighted L1 loss so the paired reconstruction objective can be adjusted without changing the original defaults.

All variants were compared on the same 32 held-out images. Metrics were useful for spotting failure modes, but visual comparison mattered more because some metric improvements came from noisy or sparse outputs.

## What Worked

The fine-tuned no-dropout ResNet model seems to perform the best overall. It keeps the outputs cleaner than the U-Net variants, avoids the sparse/washed-out failure mode from excessive L1 pressure, and is a small improvement over the no-dropout ResNet control on weighted MAE and fake-to-target distance.

That said, the improvement is not significant enough to make a big difference. The selected fine-tuned ResNet is best as a practical tradeoff, not because it clearly solved the remaining mismatch.

## What Did Not Work

The 512 U-Net variants were appealing because skip connections should preserve paired structure, and they did improve plain pixel MAE in some cases. In practice, they tended to transfer photo texture into the line output, especially around hair, skin texture, and background edges. The line-weighted U-Net had the best line F1 and weighted MAE, but the generated images were visibly speckled and less like the clean target drawings.

Increasing L1 pressure too much made the ResNet output overly sparse. Plain MAE improved, but that was misleading because the images are mostly white background. The model reduced error by omitting target lines, which produced poor recall and a very high target-to-fake distance.

Target-line-weighted L1 helped line recall, but too much line weighting encouraged noisy detail. A small line weight was safer when used as a fine-tune rather than from scratch.

## Experiment Notes

| Experiment | Main Change | Result |
| --- | --- | --- |
| `bsp_pairs_global_512` | Original global-only ResNet baseline | Clean, stable baseline with reasonable ink density, but lines drift from targets. |
| `bsp_unet512_l1100` | U-Net generator | Slightly better plain MAE, worse target-line fidelity and visual texture artifacts. |
| `bsp_unet512_linew6_gan025_nodrop` | U-Net, no dropout, lower GAN, strong line-weighted L1 | Best numeric line metrics, but visibly speckled and not the best visual match. |
| `bsp_unet512_l1100_nodrop` | U-Net without dropout | Cleaner than weighted U-Net, still transfers too much photo texture. |
| `bsp_resnet_l1200_gan05_nodrop` | ResNet, no dropout, higher L1, lower GAN | Too sparse/washed out; plain MAE was misleadingly good. |
| `bsp_resnet_l1100_nodrop` | ResNet baseline with dropout disabled | Cleanest strong control; good practical visual quality. |
| `bsp_resnet_l1100_nodrop_ft_linew1_gan05` | Fine-tuned no-dropout ResNet with small line weighting and lower GAN | Selected best tradeoff, but only modestly better than the control. |

## Takeaways

1. For this dataset, cleaner outputs matter more than maximizing target-line metrics. The strong line-weighted U-Net scored well but looked worse.
2. Plain MAE is not a reliable objective by itself because white background dominates the image area.
3. ResNet global generation is a better fit than U-Net here unless additional regularization is added to stop U-Net from copying photo texture.
4. The next meaningful improvement would likely come from better target-aware losses or preprocessing, not another minor loss-weight adjustment. A loss that rewards clean, continuous target-aligned strokes without rewarding texture speckle would be more useful than simply increasing L1 on dark pixels.
