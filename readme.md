# MVRD-Bench: Multi-View Learning and Benchmarking for Dynamic Remote Photoplethysmography under Occlusion

This repository contains selected core components of the official implementation for our paper: MVRD-Bench: Multi-View Learning and Benchmarking for Dynamic Remote Photoplethysmography under Occlusion

## Overview

MVRD-Bench introduces a novel multi-view benchmark for remote photoplethysmography (rPPG) under motion-induced occlusion. Our contributions include:

- A large-scale synchronized multi-view facial video dataset (MVRD)
- A motion-aware, cross-view rPPG estimation model (MVRD-rPPG)
- A complete training pipeline integrating temporal, frequency, and spatial alignment strategies

This repository provides two key modules from our pipeline: the model definition and the loss functions.

## Usage

This release is intended for academic reference. To use the code:

1. Review `MVRDrPPG.py` for the full model definition.
2. Check `loss.py` for the construction of training losses.
3. Integrate with data loader and training pipeline.

Complete training and evaluation scripts will be made available after the official release of the dataset.