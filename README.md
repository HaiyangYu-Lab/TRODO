# TRODO model screening

Screen CIFAR-10 ResNet-18 checkpoints by measuring confidence changes on
transformed clean inputs. This implementation evaluates a labeled model
collection and needs no triggered examples.

## Setup

From the repository root on Linux, use a fresh Python 3.11 environment:

```bash
conda create -n trodo python=3.11 -y
conda activate trodo
python -m pip install -r requirements.list.txt
# Alternative in the active environment: poetry install --no-root
python -m trodo --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
```

Place extracted CIFAR-10 Python batches in `data/cifar-10-batches-py/`.
Use trusted raw state dictionaries from `torchvision.models.resnet18` with
the default stem and ten outputs. For the example put `0.pth` through
`3.pth` in `assets/clean/`, plus `2.pth` and `3.pth` in `assets/positive/`.
IDs are local to each folder. Check that models are distinct across groups.

```bash
python -m trodo --data data --benign assets/clean --positive assets/positive \
  --calibration 0 1 --test 2 3 --output results/example.json
```

The example illustrates file layout. Use a larger calibration sample for
estimating tail quantiles. See [evaluation](RESULTS.md) and `docs/index.rst`.

## Provenance

Mirzaei et al., *Scanning Trojaned Models Using Out-of-Distribution Samples*,
NeurIPS 2024. [Authors' implementation](https://github.com/rohban-lab/TRODO).
This standalone implementation follows the GBD adaptation with simplified
transforms, shared random starts and a separate calibration group. It covers
the single-transform pixel-space variant only. The maintainer authorized publication of this standalone adaptation. The cited upstream repository did not provide an explicit license when checked; no upstream license or additional licensing grant is asserted.
