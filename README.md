# Isocast

**Isometric Cascade Attention**

[Paper (PDF, Latest Release)](../../releases/latest) · [Paper (LaTeX)](paper/main.tex)

## Overview

*Work in progress. Manuscript text and companion code will be added here.*

## Building the Paper

```bash
cd paper
make pdf
```

To build a deterministic release PDF and `SHA256SUMS.txt` under `release/`:

```bash
cd paper
make release-assets VERSION=v0.1.0-preprint
```

Compiled PDFs are not tracked in Git; CI builds and uploads `paper/main.pdf` as a workflow artifact on pushes/PRs, and publishes deterministic release PDFs with SHA-256 checksums and SLSA build provenance on version tags (`v*`).

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, and `figures/` / `tables/` directories |
| [`.github/workflows/`](.github/workflows/) | LaTeX CI verification (`ci-latex.yml`) and deterministic draft release PDF pipeline (`build-release-pdf.yml`) |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |
| [`LICENSE`](LICENSE) | Apache License 2.0 |

## Citation and License

```bibtex
@misc{fiumano2026isocast,
  title        = {Isocast: Isometric Cascade Attention},
  author       = {Fiumano, Antonio},
  year         = {2026},
  howpublished = {Preprint}
}
```

Released under the [Apache License 2.0](LICENSE).
