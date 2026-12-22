TRODO usage
===========

Prepare raw ResNet-18 weights and CIFAR-10 as in README.md, then run::

   python -m trodo --data data --benign assets/clean --positive assets/positive --calibration 0 1 --test 2 3 --output results/example.json

Pass multiple folders after ``--positive`` to compare conditions with
common controls. Use distinct folder names. ``--device`` defaults to CPU;
CUDA is optional. Use a new JSON path. Keep outputs private: they contain
directory names, checkpoint hashes, sampled indices and confidence vectors.

The default seed is zero. Sample 64 clean test images without replacement.
Choose one operation per image: quarter turn, patch copy, sinusoidal warp,
elastic warp or 70:30 mix. Share these probes and random initial offsets
across checkpoints. Normalize RGB with means (0.4914, 0.4822, 0.4465) and
standard deviations (0.2023, 0.1994, 0.2010) before each model evaluation.

Maximize maximum softmax probability with ten projected gradient steps
of 1/1020 in pixel space, staying within 1/255 of the probe in each channel
and within [0,1]. Average the increase over probes. Flag models strictly
above the linear 95th percentile of the benign calibration scores. The
summary reports held-out AUROC, TPR, FPR and F1 per positive folder.
