# SCGEN

**Stable and Controllable Crystal Structure Generation**

[Paper](https://arxiv.org/abs/2507.19307) · [PDF](https://arxiv.org/pdf/2507.19307v2) · [Architecture](#architecture) · [Quick start](#quick-start) · [Training](#training) · [Generation](#generation) · [Validation](#outputs-and-validation) · [Citation](#citation)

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

![CIVAE encoder and decoder followed by SCO. Eight Wyckoff assignments for HoScOs₄ reduce to 12-atom primitive cells with two or three free coordinates. Global TPE search uses energies from local FIRE relaxation.](assets/architecture.svg)

[Open the full-size diagram](assets/architecture.svg)

### CIVAE encoder

During training, CIVAE reads each crystal in two ways. A **periodic graph encoder** (CGTNet-XG) learns local atomic environments from the Niggli-reduced cell. It uses four equivariant layers, a 6 Å cutoff and up to 16 neighbors per atom. A **crystal information encoder** embeds the space group and pools element–count pairs. It combines them with the independent lattice parameters and cell size.

The two 256-dimensional representations are added. Separate heads estimate the mean and log variance of a diagonal Gaussian. During training, a sample from this posterior drives the decoder. At generation time, a prior sample or a supplied latent vector enters the decoder directly.

### CIVAE decoder

**CIVAE generates crystal information (CI). Atomic positions are determined by SCO.** Coordinates from the training crystal enter the graph encoder only. The decoder projects a latent vector into a start token and four memory tokens. Four Transformer layers use masked self-attention over the prefix and cross-attention to the latent memory, with eight heads and a hidden width of 512.

| Decoding order | What the previous decisions constrain |
| --- | --- |
| 1. Space group | One of 230 groups determines the crystal system and available Wyckoff multiplicities. |
| 2. Chemical class | The decoder distinguishes all-metal compositions, charge-balanced non-alloys and other compositions. |
| 3. Number of elements | One to seven distinct elements determine the length of the sequence. |
| 4. Element and count | Elements are ordered by atomic number. For each element, the decoder ranks counts compatible with the prefix and space group. The last pair must also satisfy the class constraint. |
| 5. Lattice | A final query attends to the whole sequence. A four-component Gaussian mixture models the independent lattice parameters. The crystal system fixes the remaining lengths and angles. |

For example, a tetragonal prediction has two independent lengths, *a* and *c*. The decoder sets *b = a* and all angles to 90°. In a cubic cell only *a* remains free. A valid decoded record also needs a positive-volume metric, a compatible Wyckoff assignment and either an all-metal composition or an allowed neutral oxidation-state assignment. The charge test permits mixed valence. It tests whether such an assignment exists, without identifying the actual oxidation state of each site.

### How SCO reduces the search space

The [four strategies in the paper](https://arxiv.org/pdf/2507.19307v2#page=6) work together. Wyckoff enumeration restricts which sites the elements can occupy. Primitive-cell reduction cuts the number of atoms evaluated by the potential. The selected assignment determines the number of coordinates to optimize. A global search then compares locally relaxed structures.

#### Wyckoff enumeration and pruning

A Wyckoff orbit groups positions related by space-group operations. Its multiplicity gives the number of atoms it contributes to the conventional cell. The [enumerator](scgen/wyckoff.py) solves a bounded integer sum for each element. A table of reachable remaining counts lets the depth-first search skip branches that cannot match the composition. When combining elements, it rejects a partial assignment as soon as two elements claim the same fixed site.

For the tetragonal HoScOs₄ example, space group 122 and four formula units give 24 atoms in the conventional cell. Ho and Sc can exchange the two fixed sites 4a and 4b. The sixteen Os atoms can occupy one 16e orbit or two eightfold orbits. Two Ho/Sc orders and four Os patterns give **eight conventional-cell assignments**.

```python
from pyxtal.symmetry import Group
from scgen.wyckoff import count_wyckoff_combinations

group = Group(122)
counts = [4, 4, 16]  # Ho, Sc, Os in the conventional cell
print(count_wyckoff_combinations(group, counts))  # 8
```

The count describes the crystallographic enumeration. To start the search from the actual input geometry, SCO also [retains its orbit representation](scgen/initial_sco_candidate.py) if it is missing after conversion. This extra starting point counts toward the trial budget.

#### Primitive-cell reduction

SCO constructs [equivalent conventional and primitive cells](scgen/crystal_geometry.py), then [transforms the symbolic Wyckoff expressions](scgen/wyckoff.py) into the primitive basis and removes translated copies. This preserves the shared variables linking equivalent atoms. For a cell that is already primitive, the atom count stays the same.

The diagram shows Ho on 4b, Sc on 4a and Os on 8c and 8d. Body centering gives two equivalent lattice points per conventional cell. The transformation takes Ho₄Sc₄Os₁₆ to Ho₂Sc₂Os₈, so each fixed-cell potential evaluation uses **12 atoms instead of 24**. The composition ratio and space group are unchanged.

#### Dynamic search dimension

For each assignment, [SCO extracts the independent variables](scgen/sco.py) from the orbit expressions. Repeated orbit types get separate parameters. Symmetry ties together all positions within a given orbit. Ho and Sc occupy fixed positions in this example, so the Os choice alone sets the continuous dimension.

| Os orbits in the conventional cell | Free parameters | Primitive-cell constraint matrix |
| --- | --- | ---: |
| 8c + 8c | *z*₁, *z*₂ | 36 × 2 |
| **8c + 8d** | **z, x** | **36 × 2** |
| 8d + 8d | *x*₁, *x*₂ | 36 × 2 |
| 16e | *x*, *y*, *z* | 36 × 3 |

The 12 atoms have 36 fractional coordinate components. Each column of the constraint matrix describes how those components change with one independent variable. Across the eight enumerated assignments, six have two free parameters and two have three. The discrete assignment index is counted separately. A [regression test](tests/test_sco_dimensions.py) verifies these dimensions and the matrix ranks without model weights.

#### Hierarchical global and local optimization

1. **Global optimization** selects a discrete assignment index and the initial values of its free fractional parameters. Each crystal has an independent Optuna study. The initial structure and up to 16 geometry-screened starts seed the search. The sampler uses 50 startup trials before the tree-structured Parzen estimator (TPE) guides later proposals if the search continues.
2. **Local optimization** relaxes each trial at fixed lattice. FIRE projects the forces onto the allowed displacements, and symmetry operations reconstruct all equivalent positions. The relaxed energy feeds back to the global search. Geometrically inadmissible proposals receive separate feedback and cannot count toward convergence.
3. **Final refinement** retains the winning assignment and relaxes its free coordinates and isotropic cell volume for up to four blocks. The lattice shape stays fixed. The interatomic potential supplies energy, forces and stress throughout the optimization.

### How SCO accelerates execution

The search dimension changes **what each trial optimizes**. The adaptive budget controls **how many trials each crystal receives**. Both operate alongside CPU and GPU parallelism.

| Work | Strategy |
| --- | --- |
| Count possible assignments | Count combinations before constructing coordinates. At **20,000** full combinations, quick mode reduces the search space by retaining fewer free positions of the same multiplicity. |
| Access very large sets | For eligible primitive settings with **more than 2 million** quick combinations, count compatible continuations and retrieve an assignment by index. For example, the [large-set test](tests/test_indexed_wyckoff.py) accesses 153,755,728 quick assignments by index without constructing the full product. The startup sampler draws only the indices it needs. |
| Reject poor starts | CPU workers screen obvious collisions before building full constraints. Ambiguous cases still go through the periodic geometry checks. Repeated constraint templates are cached. |
| Distribute work across crystals | Persistent CPU workers enumerate assignments and transform orbit expressions for different crystals in parallel. Each worker keeps its own optimizer state and proposes trials while the GPU relaxes previous candidates. |
| Keep GPU batches active | Each GPU packs trials from multiple crystals into a continuous FIRE batch and refills slots as trials finish. The scheduler allows up to 96 slots and 4,096 atoms per batch. |
| Allocate the search budget | Each crystal has its own stopping decision. At 8, 24, 64 and 128 completed trials, SCO checks whether the best trial has converged and at least three distinct converged parameter sets lie within 5 meV/atom of it. Otherwise the search continues up to **256 trials** by default. |

The enumeration count, the number of global trials and the number of local FIRE steps describe different amounts of work. A space containing millions of assignments can be explored with a few hundred trials. Quick mode and a finite trial budget make this a search for low-energy candidates, without a guarantee of the global minimum.

## Results from the paper

In the [benchmark reported in Table 1 and Fig. 3](https://arxiv.org/pdf/2507.19307v2#page=10), each model generated 5,000 candidates. SCGEN achieved a mean energy above the convex hull of **21 meV/atom**. Of its candidates, **78.0%** had compositions absent from the training data and **94.9%** had symmetry higher than P1. In a random sample of 25 structures per model, 14 SCGEN structures and 2 CDVAE structures had no imaginary phonon frequencies.

The authors also supplied the composition, space group and lattice directly to SCO. SCGEN satisfied all three constraints in **100% of the reported joint tests** without fine-tuning. The CLI below starts from sampled or user-provided latent vectors.

## Quick start

Use Linux and Python 3.12. Full SCO generation requires an NVIDIA GPU and a CUDA-compatible PyTorch installation. The repository includes training code, generation code and potential adapters. Supply your own crystal dataset and potential weights. You can train CIVAE here or load an existing compatible CIVAE checkpoint.

```bash
git clone https://github.com/szl666/SCGEN.git
cd SCGEN
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[train,default]'
scgen --help
scgen generate --list-potentials
```

The `train` extra installs the graph encoder dependencies. The `default` extra installs the default potential runtime. For a different runtime, install `.` or `'.[train]'` and the selected runtime in a compatible environment. Some runtimes require different versions of PyTorch or equivariant libraries. Training and generation can run in separate environments and exchange the exported checkpoints.

If you already have a trained CIVAE and a compatible compiled checkpoint for the default adapter, run the following command. Replace the example paths with your own.

```bash
scgen generate --model weights/civae.pt --checkpoint weights/potential.pt2 \
  -n 100 --seed 42 -o results/sample
```

A completed run has a `results/sample/results.json` entry for every latent vector. Accepted crystals appear in `results/sample/structures/`.

## Training

### Prepare the dataset

Place one ordered, fully occupied bulk crystal per CIF in separate training and validation directories. Subdirectories are supported. Split by material identity before preparation to keep equivalent representations of a structure together. The loader rejects byte-identical files shared between the two splits. It cannot detect every equivalent crystal written in a different setting.

```text
data/
  train/
    material_a.cif
    material_b.cif
  validation/
    material_c.cif
```

```bash
scgen prepare --train data/train --validation data/validation \
  --workers 8 --shard-size 16384 -o runs/data
```

Preparation builds the graph and the conventional-cell target for each structure. Space-group recognition uses a positional tolerance of 0.01 Å and an angular tolerance of 5°. The input cell is limited to 80 atoms and atomic numbers up to 94. The conventional cell can contain up to 128 atoms and seven distinct elements. The loader checks short contacts and three-dimensional periodic connectivity at 5 Å.

Inspect `runs/data/manifest.json` for retained counts and shard checksums. The `*.rejected.json` files give the source path and reason for each skipped CIF. Only training shards contribute lattice normalization, class frequencies and distribution targets.

### Train CIVAE

Run on one GPU, or use the second command for six GPUs on one host. Choose a new output directory when changing the split, training settings or process count.

```bash
scgen train --data runs/data --epochs 30 --batch-size 128 -o runs/civae
```

```bash
torchrun --standalone --nproc-per-node=6 -m scgen train \
  --data runs/data --epochs 30 --batch-size 128 -o runs/civae-six
```

The batch size is per process. Use a smaller value for limited GPU memory. Distributed training uses Gloo by default and supports `--backend nccl`. The joint model and decoder refinement use distributed gradients. Rank zero evaluates the validation set, fits the flow and performs the final calibration. Use `--device cpu` for a small functional test or `--backbone-only` to export the joint model without subsequent refinement, flow fitting or calibration.

### What the model learns

The joint VAE trains the graph encoder, crystal information encoder and Transformer decoder with AdamW. It uses teacher forcing, an exponential moving average of model weights and a KL coefficient that increases to 0.02 over two epochs. Validation uses the posterior mean. The checkpoint with the highest joint reconstruction rate is retained. After at least ten epochs, training can stop after five epochs without improvement.

| Objective | Training signal |
| --- | --- |
| Reconstruction | Cross-entropy for space group, element and count, each weighted by 5. Class and number of elements each have weight 1. The lattice mixture likelihood has weight 2 and an auxiliary angle histogram has weight 0.5. Only independent lattice dimensions contribute. |
| Wyckoff and charge feasibility | The decoder learns to place probability on compatible counts and, for balanced compositions, final element–count pairs that admit charge neutrality. Each penalty has weight 0.25. |
| Population statistics | Generated class frequencies are matched to the training frequencies within each crystal system. Further terms regularize the space-group and element-count distributions. |
| Direct CI validity | For each latent sample, fix each of the three possible classes in turn and decode the complete CI. Each outcome supplies a binary validity label. The class head learns to reduce the probability of invalid branches while staying close to the original predictions. |

After the joint fit, the encoder is frozen for three successive decoder passes. The first adds feasibility penalties, the second adds class frequencies and the third adds distribution terms. Flow matching then fits a prior to the training posterior for three epochs by default.

For final calibration, the default run uses 4,096 samples from each of the normal and flow priors. The expected failure for one latent vector is the sum of the class probabilities over branches that failed the CI checks. Its loss weight is 0.75. KL penalties anchor the class head on prior samples and training posterior means. This stage trains only the class head for 200 steps. The discrete crystallographic checks supply training labels and require no differentiation through SCO.

### Checkpoints and validation

| Output under `runs/civae/` | Use |
| --- | --- |
| `model.pt` | Final encoder, decoder and lattice statistics. Pass this file to `--model`. |
| `flow.pt` | Learned velocity field for optional flow sampling. Pass it to `--flow-prior`. |
| `training.json` and `statistics.pt` | Training settings, dataset fingerprint and training-set statistics. |
| `*/epoch-*.json`, `*/best.pt`, `*/progress.pt` | Stage metrics, selected model and restart state with optimizer and moving average. |
| `calibration.json` | Expected CI failure and calibration loss on the sampled training inputs. |
| `complete.json` | Validation results and SHA-256 hashes of the exported checkpoints. |

The validation field `joint` measures exact reconstruction of the space group, class, elements and conventional counts, with angles within 2° and a maximum absolute log length error of 0.05 after matching volumes. The field `valid` measures how often the reconstructed CI passes the decoder checks. A valid prediction can describe a different material from the input.

To resume preparation or training, repeat the same command. Preparation verifies completed shards. Training checkpoints at shard boundaries. The posterior cache resumes by shard, flow training saves every 500 steps and at completion, and calibration reuses completed label batches. An interrupted class-head fit restarts from the fixed decoder. Completed runs verify the exported files before returning.

## Generation

### Choose an interatomic potential

The [adapter registry](scgen/device/adapters.py) lists the available configurations. Each adapter translates its runtime's inputs and outputs to the same batched interface for SCO. The optimizer consumes energies in eV, forces in eV/Å and stress in eV/Å³. The choice of potential affects which elements are supported, the energy scale, speed and relaxation behavior.

```bash
scgen generate --list-potentials
```

Use the first column as `--potential`. The other columns identify the optional runtime and whether it expects a checkpoint file or a runtime model identifier. The default adapter expects a compiled batch model compatible with your GPU and PyTorch version. Runtimes with a built-in model identifier allow `--checkpoint` to be omitted. Only the selected runtime is loaded.

Set the following paths for the default adapter. To select another adapter, add `--potential "$POTENTIAL"` to the generation commands and supply the corresponding checkpoint or model identifier.

```bash
MODEL=runs/civae/model.pt
CHECKPOINT=weights/potential.pt2
```

### Sample or supply latent vectors

Choose a latent source. Each row of the resulting matrix represents one generation attempt.

```bash
# Standard normal prior
scgen generate --model "$MODEL" --checkpoint "$CHECKPOINT" \
  -n 100 --seed 42 -o results/normal

# Learned flow prior from the same training run
scgen generate --model "$MODEL" --checkpoint "$CHECKPOINT" \
  --flow-prior runs/civae/flow.pt -n 100 --seed 42 -o results/flow

# Replay the exact decoder inputs in a separate run
scgen generate --model "$MODEL" --checkpoint "$CHECKPOINT" \
  --latents results/flow/latents.npy --seed 42 -o results/replay

# Six visible GPUs share the pending batches
scgen generate --model "$MODEL" --checkpoint "$CHECKPOINT" \
  -n 10000 --seed 42 --devices 0,1,2,3,4,5 \
  --batch-size 125 --workers 8 -o results/bulk
```

Custom inputs must be finite real NumPy arrays of shape `(N, 256)`. Supply `--latents` alone as the source. It bypasses both Gaussian sampling and flow integration. To examine CIVAE outputs before allocating GPU time to SCO, run the decoder on the CPU.

```python
import torch
from scgen.civae import CIVAE

decoder = CIVAE.from_checkpoint("runs/civae/model.pt")
z = torch.randn(100, 256, generator=torch.Generator().manual_seed(42))
ci = decoder.decode(z)
print(ci[0])
print("Valid crystal information", sum(row["valid"] for row in ci), "/", len(ci))
```

### Search controls

| Option | Default | Meaning |
| --- | ---: | --- |
| `--trials` | **256** | Maximum global SCO trials per crystal. Allowed caps are 8, 24, 64, 128, 200 and 256. |
| `--relax-steps` | 200 | Maximum FIRE steps per local relaxation block. |
| `--devices` | 0 | Comma-separated GPU indices relative to `CUDA_VISIBLE_DEVICES`. |
| `--workers` | 8 | CPU worker processes per active GPU. |
| `--batch-size` | 125 | Latent vectors per independently resumable batch. |
| `--seed` | 0 | Seed for sampling. Each SCO study uses the seed plus its zero-based row index. |

Generation schedules one batch at a time per GPU. For example, using all six GPUs for 48 inputs requires a batch size of 8 or smaller. Within each batch, the GPU scheduler can mix trials from different crystals.

## Outputs and validation

| Path | Contents |
| --- | --- |
| `structures/*.cif` | Accepted crystals named by zero-based latent row. |
| `latents.npy` | Actual decoder inputs in row order, including the flow transformation when selected. |
| `results.json` | One record per input with decoded CI, status and actual trial count. Successful records include CIF filename, energy per atom, maximum force and pressure. |
| `run.json` | Run settings, adapter, checkpoint hashes or runtime model identifier, and latent hash. |
| `batches/*.json` | Completed batch records and CIF checksums for restart. |

Use the input count as the denominator for both CI validity and end-to-end yield. The status counts reveal where candidates stopped.

```python
import json
from collections import Counter
from pathlib import Path

rows = json.loads(Path("results/normal/results.json").read_text())
valid = sum(r["ci"]["valid"] for r in rows)
accepted = sum(r["status"] == "accepted" for r in rows)
print("CI validity", valid / len(rows))
print("CIF yield", accepted / len(rows))
print("Acceptance given valid CI", accepted / valid if valid else None)
print(Counter(r["status"] for r in rows))
```

A valid CI may still fail cell construction, exceed the potential's element coverage or relax to a structure that fails the [acceptance checks](scgen/search.py). The final checks include the following.

- **Identity and shape.** Preserve the requested space group, conventional composition, primitive atom count and reduced formula. Relative changes in the two axial ratios must be below 1% and angular changes below 0.5°.
- **Convergence.** Require a maximum raw force below 0.01 eV/Å and absolute pressure at most 0.1 GPa. Reject nonfinite predictions and energies below the numerical guard of −20 eV/atom.
- **Bulk geometry.** Check three-dimensional connectivity at 5 Å, a minimum contact of 0.5 Å, a maximum empty planar gap of 3.5 Å and a three-dimensional component under the ASE dimensionality test at 1.3.

An accepted CIF is a relaxed candidate under the selected potential. Assessing decomposition into competing phases requires a convex-hull calculation. Dynamical stability requires a separate vibrational analysis.

To resume generation, repeat the command with the same output directory. SCGEN checks run identity, latent values and completed CIF checksums, then requeues unfinished batches. The device list and CPU worker count can change. For a comparison across potentials, reuse `latents.npy` and the same seed in a **new** output directory. Asynchronous trials may finish in different orders and change subsequent proposals.

## Code and tests

| Component | Implementation |
| --- | --- |
| CIF preparation and graph encoding | [Dataset](scgen/civae/data.py) · [CGTNet-XG](scgen/civae/cgtnet/) |
| CIVAE learning and sampling | [Model](scgen/civae/model.py) · [Objectives](scgen/civae/objectives.py) · [Training](scgen/civae/train.py) · [Prior and calibration](scgen/civae/prior.py) |
| Wyckoff search space | [Enumeration](scgen/wyckoff.py) · [Indexed assignments](scgen/indexed_wyckoff.py) · [Feasible starting points](scgen/feasible_candidates.py) |
| Global and local optimization | [SCO](scgen/sco.py) · [Trial feedback](scgen/worker_actors.py) · [GPU scheduler](scgen/device/continuous_device_sco.py) · [Adaptive budget](scgen/device/adaptive_device_sco.py) · [Volume refinement](scgen/device/incumbent_polish.py) |
| End-to-end execution | [CLI](scgen/cli.py) · [Generation and acceptance](scgen/search.py) · [Potential adapters](scgen/device/adapters.py) |

The CPU tests include CIF preparation, encoder gradients, constrained decoding, adapter routing, large Wyckoff sets and restart checks. Set `SCGEN_TEST_MODEL` to include the optional trained-checkpoint test.

```bash
python -m pip install '.[test]'
python -m pytest -q
```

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

SCGEN is released under the [MIT license](LICENSE). The [CGTNet-XG training components](scgen/civae/cgtnet/NOTICE.md) retain their [CC BY-NC 4.0 license](scgen/civae/cgtnet/LICENSE). Check the terms of your chosen potential and dataset separately.
