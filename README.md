# SCGEN

**Stable and Controllable Crystal Structure Generation**

SCGEN generates periodic crystals from 256-dimensional latent vectors. It separates crystal information from atomic coordinates.

- **CIVAE** (Crystal Information Variational Autoencoder) uses a Transformer to decode the space group, composition and lattice parameters. The decoder enforces crystal-system constraints and checks Wyckoff multiplicities and oxidation-state compatibility. It outputs no atomic coordinates.
- **SCO** (Stable Coordinates Optimizer) searches Wyckoff assignments and free positional parameters. It evaluates candidates with NequIP-OAM-L and relaxes the coordinates under symmetry constraints. The cell can change volume while retaining its shape.

## Install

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

## Model files

Supply both files locally. The repository contains the code only.

| Argument | Expected file |
| --- | --- |
| `--model` | SCGEN CIVAE checkpoint with Transformer weights and fitted lattice statistics |
| `--checkpoint` | NequIP-OAM-L `.nequip.pt2` model compiled for batched energy, force and stress predictions |

Use a potential compiled for your GPU and installed PyTorch version. The examples below assume the files are in `weights/`.

## Generate crystals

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
| `run.json` | Run settings and model and input hashes |
| `batches/*.json` | Completed batch records used for restart |

The number of CIF files can be smaller than the number of input vectors. Use the `id` field in `results.json` to retrieve the corresponding row of `latents.npy`.

To resume, repeat the same command with the same output directory. SCGEN verifies completed batches and their CIF checksums, then reruns unfinished batches.

For comparisons across runs, reuse `latents.npy` with `--latents` and keep the same seed. Parallel SCO trials can finish in different orders, so the final structures and CIF count can vary.

## License

[MIT](LICENSE)
