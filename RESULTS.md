# CIFAR-10 checkpoint evaluation

From the repository root with the layout in README.md:

```bash
python -m trodo --data data --benign assets/clean --positive assets/wanet assets/sig \
  --calibration 60 61 62 63 64 65 66 67 --test 68 69 70 71 72 73 74 75 \
  --seed 0 --device cpu --output results/report.json
```

Use eight benign models for the 95th percentile cutoff, then eight separate
benign models and eight positive models per condition. A larger confidence
increase indicates a suspected backdoor. Chance AUROC is .5. The same 64
transformed clean probes and eight held-out controls serve both conditions.
Labels reflect training provenance. The test does not measure trigger success.
Exact replication requires private checkpoints. The small calibration set
cannot reliably establish a 5% population false-positive rate.

| Condition | AUROC | TP | FP | TPR | FPR | F1 | Mean positive score |
|---|---:|---:|---:|---:|---:|---:|---:|
| WaNet | .7969 | 3/8 | 0/8 | .375 | 0 | .5455 | .17368 |
| SIG | .4375 | 1/8 | 0/8 | .125 | 0 | .2222 | .14792 |

The held-out benign mean was .15158. The cutoff (.18399, rounded) exceeded
both positive means. WaNet showed some separation but five positives went
undetected. SIG ranked below chance. We kept the original score direction.

Earlier GBD pixel-space runs with 256 probes and ten models per class
reported .99 and .51 AUROC respectively. Different checkpoints, fewer
probes and explicitly shared random starts limit comparison. These two
conditions were chosen to include both strong and weak historical results.

## Follow-up: probe budget and optimization space

On a separate paired test with eight benign models and eight positive models per
condition, the released 64-probe pixel-space baseline and a source-style 256-probe
bank (also changing the mix pool) gave these model AUROCs and false-positive counts:

| Configuration | WaNet AUROC | SIG AUROC | Benign FP / 8 |
|---|---:|---:|---:|
| 64 probes, pixel baseline | .7344 | .6563 | 1 |
| 256 probes, pixel bank | .7969 | .5156 | 5 |
| 256 probes, normalized optimization | .4375 | .2500 | 4 |

The thresholds were estimated on a separate benign group. No polarity reversal or
test-driven configuration selection was applied. A deterministic recheck of 152
optimization blocks matched the upstream routine; an earlier intermittent
numerical discrepancy could not be reproduced. More probes did not reliably
improve detection and increased false positives; the shipped 64-probe pixel-space
configuration is retained. The follow-up used a private fixed-partition harness;
exact reproduction requires the private models and probes.
