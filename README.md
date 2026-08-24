# PathChat-SegR1

> Notice: This project was completed during my internship at Huawei. After discussion, the private Ruijin Hospital dataset, which contains biologically sensitive medical data, and Huawei's model weights are not publicly released. I am very sorry for this limitation, but the method and code structure are shared as a reference for research and engineering discussion. Thank you for your understanding.

PathChat-SegR1 is a pathology-oriented reasoning segmentation project for text-guided tissue region segmentation. The repository contains the public implementation skeleton, model components, preprocessing utilities, inference scripts, and training pipeline used to connect vision-language reasoning with mask generation for histopathology images.

## Highlights

- Text-guided pathological region segmentation from natural-language morphology prompts.
- QWSA model design that links vision-language hidden states with SAM-style mask decoding.
- Training stages for pretraining, supervised fine-tuning, and segmentation-oriented GRPO.
- Utilities for pathology data preprocessing, reasoning-query generation, and visual prompt construction.
- Public examples are included only for code demonstration; private clinical data and internal weights are intentionally excluded.

## Repository Layout

```text
.
├── pathchat-seg-main/
│   ├── app.py                         # Gradio-style interactive application
│   ├── chat.py                        # Command-line interaction entry point
│   ├── test.py                        # Single-image inference script
│   ├── train_qs.py                    # Main QWSA training script
│   ├── model/
│   │   ├── QWSA.py                    # Core QWSA model architecture
│   │   ├── qwen/                      # Qwen/LLaVA-style VLM utilities
│   │   └── segment_anything/          # SAM model components
│   ├── psydata/                       # Data preprocessing and annotation utilities
│   ├── training/
│   │   ├── pretrain/                  # Pretraining launcher
│   │   ├── finetune/                  # Supervised fine-tuning launcher
│   │   ├── so_grpo/                   # Segmentation-oriented GRPO launcher
│   │   └── shared/                    # Shared training configuration
│   └── utils/                         # Dataset, reward, prompt, and vision utilities
└── README.md
```

## Method Overview

PathChat-SegR1 treats pathology segmentation as a reasoning-grounded interaction between a vision-language model and a mask decoder. Given a histology image and a text query, the model generates an explanation of the target morphology and emits a segmentation trigger token. The hidden state around that trigger token is projected into the segmentation module to predict the corresponding mask.

The project is organized around three stages:

1. Pretraining for pathology-aware visual and language alignment.
2. Supervised fine-tuning on image-query-mask reasoning examples.
3. Segmentation-oriented GRPO to improve when and how the model activates mask generation.

## Installation

```bash
git clone https://github.com/yul945562-bit/Pathseg.git
cd Pathseg/pathchat-seg-main

conda env create -f psydata/environment.yml
conda activate pathchat-seg
```

Depending on your CUDA and PyTorch environment, you may need to install matching versions of `torch`, `transformers`, `deepspeed`, `opencv-python`, `gradio`, and related packages manually.

## Inference

```bash
cd pathchat-seg-main

python test.py \
  --model-path /path/to/public-or-local/model \
  --image-path /path/to/image.png \
  --prompt "Segment the glandular tumor region with irregular nuclei." \
  --sam-checkpoint /path/to/sam_or_medsam_checkpoint.pth \
  --out-dir ./test_output \
  --precision bf16
```

The released repository does not include trained Huawei model weights. To run inference, provide your own compatible model checkpoint and SAM/MedSAM checkpoint.

## Training

The training scripts are provided as references and should be adapted to your local environment:

```bash
cd pathchat-seg-main

bash training/pretrain/run_pretrain.sh
bash training/finetune/run_finetune.sh
bash training/so_grpo/run_so_grpo.sh
```

Before launching training, update dataset paths, model paths, DeepSpeed paths, GPU IDs, and output directories in the corresponding shell scripts.

## Data And Weights

This repository intentionally excludes:

- Ruijin Hospital private pathology data and clinical annotations.
- Huawei internal model weights and checkpoints.
- Any private authentication files, API keys, or local environment files.

For public reproduction or extension, users can adapt the pipeline to public pathology segmentation datasets such as GlaS, DigestPath, CRAG, Camelyon, or other institutionally approved data.

## Security Note

Do not commit private patient data, raw whole-slide images, trained checkpoints, API keys, or local authentication files. The repository `.gitignore` blocks common sensitive and large-file patterns, but users should still review files before publishing.

## Suggested Citation

If this repository helps your work, please cite or acknowledge the project as:

```text
PathChat-SegR1: Reasoning-Guided Pathology Image Segmentation with Vision-Language Models.
```

## Contact

For academic discussion, please open a GitHub issue or contact the repository owner.
