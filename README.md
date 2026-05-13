# Exploring Embedding Spaces for Case-Based Reasoning

Code accompanying the paper *"Exploring Embedding Spaces for Case-Based
Reasoning: Geometry, Coherence, and Human Alignment"* (ICCBR 2026).

The repository compares six neural embedding architectures
(Autoencoder, VAE, Classifier, TripletNet, ClassifierAE, ProtoVAE) on
MNIST along three axes — class structure, geometry, and round-trip
coherence — and evaluates the alignment of their embedding distances
with human similarity judgements collected via a triplet annotation app.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

This installs all dependencies into a local `.venv` and registers the
`iccbr26` package.

## Reproducing the paper

Trained model checkpoints (`models/*.keras`) and metric outputs
(`results/*.json`) ship with the repository, so figures and tables can
be regenerated directly:

```
uv run python -m iccbr26.compare
```

Outputs go to `images/` (figures) and `results/` (`comparison_table.md`,
`confidence_accuracy_table.md`).

## Retraining from scratch

Each model trains by running its module as a script:

```
uv run python -m iccbr26.models.autoencoder
uv run python -m iccbr26.models.vae
uv run python -m iccbr26.models.classifier
uv run python -m iccbr26.models.triplet
uv run python -m iccbr26.models.classifier_ae
uv run python -m iccbr26.models.prototype_vae
```

Then re-run the evaluation pipeline:

```
uv run python -m iccbr26.evaluation.evaluate
uv run python -m iccbr26.compare
```

## Expert annotation study

Generate a fresh batch of triplets:

```
uv run python -m iccbr26.expert.triplets --n 400 --inter 0.5
```

Launch the Streamlit annotation app (annotations are appended to
`results/expert_similarity.csv` and the session can be resumed):

```
uv run streamlit run src/iccbr26/expert/app.py
```

## Citation

This is a preliminary citation; the proceedings will be published by
Springer LNAI.

```bibtex
@inproceedings{SanchezRuiz2026Embeddings,
  author    = {Antonio A. S{\'a}nchez-Ruiz},
  title     = {Exploring Embedding Spaces for Case-Based Reasoning:
               Geometry, Coherence, and Human Alignment},
  booktitle = {Proceedings of the 34th International Conference on
               Case-Based Reasoning (ICCBR 2026)},
  year      = {2026},
  note      = {To appear}
}
```

## License

MIT (see `LICENSE`).
