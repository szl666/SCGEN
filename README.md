# SCGEN

**Stable and Controllable Crystal Structure Generation**

[Paper](https://arxiv.org/abs/2507.19307) · [PDF](https://arxiv.org/pdf/2507.19307v2) · [Architecture](#architecture) · [Quick start](#quick-start) · [Citation](#citation)

Inverse materials design starts with a target property and asks which crystal could deliver it. Generative models can propose chemistries far beyond known databases. The challenge is to find a new crystal that **retains the required symmetry and remains energetically favorable** when its atoms relax.

**SCGEN brings energy minimization into crystal generation.** It learns which compositions, space groups and lattices go together, then searches for low-energy atomic positions under those constraints.

<p align="center">
  <img src="assets/tetragonal.png" width="32%" alt="Tetragonal HoScOs₄, space group 122">
  <img src="assets/cubic.png" width="32%" alt="Cubic V₆Sb₂AsP viewed along the [111] direction, space group 225">
  <img src="assets/orthorhombic.png" width="32%" alt="Orthorhombic Cu₂NiW, space group 67">
</p>
<p align="center"><em>SCGEN candidates · Tetragonal HoScOs₄ · Cubic V₆Sb₂AsP · Orthorhombic Cu₂NiW</em></p>

## Why separate chemistry from coordinates?

Many diffusion and flow models generate atomic coordinates together with the composition and lattice. Learning the underlying physics from examples alone leaves three challenges.

- **Stability.** A candidate can lie far above the convex hull and favor decomposition into other phases. Even when forces are small, an unstable vibrational mode can drive a distortion that changes a target property such as the band gap.
- **Symmetry.** Small errors in predicted coordinates can move atoms off their required Wyckoff sites. Across a cell, these errors can leave only translational symmetry (space group P1).
- **Control.** A model fine-tuned for one condition may struggle with several at once. In the [paper’s tests](https://arxiv.org/pdf/2507.19307v2#page=12), MatterGen met 89% of composition targets but only 58% of joint composition, space group and lattice targets.

Traditional crystal structure prediction searches for low-energy arrangements within a chosen chemical system. SCGEN lets a generative model explore which systems to try. Once the composition, space group and lattice are set, symmetry can reduce the search to just a few independent positional parameters.

## Architecture

![SCGEN inference architecture. CIVAE decodes symmetry, composition and lattice from a latent vector. SCO assigns Wyckoff sites and optimizes the coordinates with FIRE and NequIP-OAM-L.](assets/architecture.svg)

**CIVAE generates crystal information.** A single autoregressive Transformer decodes the space group, chemical class and number of distinct elements. It then generates one element and count at a time, checking Wyckoff multiplicities and charge compatibility. A final lattice query attends to the full sequence. The crystal system determines which lattice parameters can vary. CIVAE generates no atomic coordinates.

**SCO determines the coordinates.** It searches over Wyckoff assignments and uses NequIP-OAM-L to evaluate each trial. FIRE relaxes the independent positional parameters while symmetry operations place the other atoms. A final refinement allows the volume to change while preserving the cell shape.

In the HoScOs₄ example, the conventional cell contains 24 atoms. The selected sites fix all four Ho and four Sc positions. Just two parameters locate the remaining 16 atoms. The *z* coordinate controls the eight Os atoms on site 8c and *x* controls the eight on site 8d.

### Results from the paper

In the [benchmark reported in Table 1 and Fig. 3](https://arxiv.org/pdf/2507.19307v2#page=10), each model generated 5,000 candidates. SCGEN achieved a mean energy above the convex hull of **21 meV/atom**. Of its candidates, **78.0%** had compositions absent from the training data and **94.9%** had symmetry higher than P1. In a random sample of 25 structures per model, 14 SCGEN structures and 2 CDVAE structures had no imaginary phonon frequencies.

The authors also supplied the composition, space group and lattice directly to SCO. SCGEN satisfied all three constraints in **100% of the reported joint tests** without fine-tuning. The CLI below starts from sampled or user-provided latent vectors.

## Quick start

### Install

Use Linux, Python 3.12 and a CUDA-capable NVIDIA GPU. Install the package in a dedicated environment.

```bash
git clone https://github.com/szl666/SCGEN.git
cd SCGEN
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
scgen generate --help
```

### Model files

Provide both files locally. The repository does not include model weights.

| Argument | Expected file |
| --- | --- |
| `--model` | SCGEN CIVAE checkpoint with Transformer weights and fitted lattice statistics |
| `--checkpoint` | NequIP-OAM-L `.nequip.pt2` model compiled for batched energy, force and stress predictions |

Use a potential compiled for your GPU and installed PyTorch version. The examples below assume the files are in `weights/`.

### Generate crystals

Sample 100 latent vectors from a standard normal distribution on one GPU.

```bash
scgen generate \
  --model weights/civae.pt \
  --checkpoint weights/nequip-oam-l.nequip.pt2 \
  -n 100 --seed 42 -o results/sample
```

To use your own latent vectors, supply a NumPy array with shape `(N, 256)`. Each row identifies one generation attempt.

```bash
scgen generate \
  --model weights/civae.pt \
  --checkpoint weights/nequip-oam-l.nequip.pt2 \
  --latents latents.npy -o results/custom
```

For larger runs, distribute batches across visible GPUs.

```bash
scgen generate \
  --model weights/civae.pt \
  --checkpoint weights/nequip-oam-l.nequip.pt2 \
  -n 10000 --seed 42 --devices 0,1,2,3,4,5 \
  --batch-size 125 --workers 8 -o results/bulk
```

## Search controls

| Option | Default | Meaning |
| --- | ---: | --- |
| `--trials` | **256** | Maximum SCO search trials per crystal |
| `--relax-steps` | 200 | Maximum FIRE steps per local relaxation block |
| `--devices` | 0 | GPU indices relative to `CUDA_VISIBLE_DEVICES` |
| `--workers` | 8 | CPU processes per GPU |
| `--batch-size` | 125 | Latent vectors per independently resumable batch |

SCO checks for convergence after 8, 24, 64 and 128 trials. It can stop early when the best trial has converged and at least three distinct parameter sets have converged within 5 meV per atom of its energy. Use `--trials 64` to set a smaller budget.

## Outputs and restart

The output directory contains the following files.

| Path | Contents |
| --- | --- |
| `structures/*.cif` | Generated crystals named by zero-based latent row |
| `latents.npy` | Exact input vectors in row order |
| `results.json` | One record per input with decoded crystal information, status and actual SCO trial count. Successful records include the CIF filename, energy per atom (eV), maximum force (eV/Å) and pressure (GPa). |
| `run.json` | Run settings, model hashes and input hashes |
| `batches/*.json` | Completed batch records used for restart |

The number of CIF files can be smaller than the number of input vectors. Use the `id` field in `results.json` to retrieve the corresponding row of `latents.npy`.

To resume, repeat the same command with the same output directory. SCGEN verifies completed batches and their CIF checksums, then reruns unfinished batches.

For comparisons across runs, reuse `latents.npy` with `--latents` and keep the same seed. Parallel SCO trials can finish in different orders, so the final structures and CIF count can vary.

## Citation

If you use SCGEN in your research, please cite the [SCGEN paper](https://arxiv.org/abs/2507.19307v2).

Zhilong Song, Qionghua Zhou, Chongyi Ling, Qiang Li, Lixue Cheng and Jinlan Wang. **Physics-grounded generative design of inherently stable, novel and controllable crystal structures.** arXiv:2507.19307, v2 (2026). [DOI](https://doi.org/10.48550/arXiv.2507.19307)

```bibtex
@misc{song2026scgen,
  title         = {Physics-grounded generative design of inherently stable, novel and controllable crystal structures},
  author        = {Zhilong Song and Qionghua Zhou and Chongyi Ling and Qiang Li and Lixue Cheng and Jinlan Wang},
  year          = {2026},
  eprint        = {2507.19307},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2507.19307},
  url           = {https://arxiv.org/abs/2507.19307}
}
```

## License

[MIT](LICENSE)
