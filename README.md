# Self-Supervised Image Representation Learning using Masked Autoencoders (MAE)

**Student:** Saad Asif  
**Roll No:** 22F-3338  
**Course:** Generative AI (AI4009) - Spring 2026  
**Assignment:** 2

## Overview

This project implements an asymmetric transformer-based Masked Autoencoder (MAE) that learns visual representations by reconstructing images with 75% of input patches masked.

## Architecture

- **Encoder**: ViT-Base (B/16) — processes only visible (25%) patches
- **Decoder**: ViT-Small (S/16) — reconstructs masked content
- **Dataset**: TinyImageNet (resized to 224x224)

## Model Details

| Component | Model | Hidden Dim | Layers | Heads | Params |
|-----------|-------|-----------|--------|-------|--------|
| Encoder | ViT-Base (B/16) | 768 | 12 | 12 | ~86M |
| Decoder | ViT-Small (S/16) | 384 | 12 | 6 | ~22M |

## Training Configuration

- **Loss**: MSE (on masked patches only)
- **Optimizer**: AdamW (lr=1.5e-4, weight decay=0.05)
- **Scheduler**: Cosine Annealing with Linear Warmup
- **Batch Size**: 64
- **Epochs**: 20
- **Masking Ratio**: 75%
- **Mixed Precision**: torch.cuda.amp for memory efficiency

## Features

1. **Data Loading**: TinyImageNet dataset with automatic download via kagglehub
2. **Model Training**: Complete MAE training pipeline with validation
3. **Visualization**: Masked input / Reconstruction / Ground truth comparisons
4. **Metrics**: PSNR and SSIM evaluation on validation set
5. **Interactive Demo**: Gradio app for real-time image reconstruction

## Requirements

```bash
pip install torch torchvision gradio scikit-image kagglehub
```

## Usage

Open and run the Jupyter notebook:
```bash
jupyter notebook GenAI_Assignment2_22F-3338_Saad_Asif.ipynb
```

The notebook includes:
- Automatic dataset download
- Model architecture implementation
- Training loop with progress tracking
- Visualization of results
- Quantitative evaluation
- Interactive Gradio interface

## Results

The model is trained to reconstruct images from only 25% visible patches, demonstrating the power of self-supervised learning for visual representation.

## Files

- `GenAI_Assignment2_22F-3338_Saad_Asif.ipynb` - Main notebook with complete implementation
- `mae_checkpoint.pth` - Saved model checkpoint (generated after training)
- `loss_plot.png` - Training/validation loss curves (generated after training)
- `reconstruction_samples.png` - Visual results (generated after training)

## References

- MAE: Masked Autoencoders Are Scalable Vision Learners (He et al., 2021)
- Vision Transformer (ViT) architecture
- TinyImageNet dataset

## License

This is an academic assignment submission.
