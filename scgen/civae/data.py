"""Prepare paired periodic graphs and conventional-cell supervision from CIF files."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..interaction_coverage import interaction_coverage
from ..quality import write_json
from .model import MAX_COUNT, MAX_SLOTS, SYSTEM_OF_SG, compatible, valence_class


def save(value, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse(path):
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    s = Structure.from_file(path)
    if not s.is_ordered:
        raise ValueError("partial occupancy")
    nig = s.get_reduced_structure()
    if len(nig) > 80 or max(nig.atomic_numbers) > 94:
        raise ValueError("atom or element limit")
    if min(s.lattice.abc) < 0.5 or (s.distance_matrix + np.eye(len(s))).min() < 0.5:
        raise ValueError("short contact")
    if not interaction_coverage(s, 5.0)["all_components_3d"]:
        raise ValueError("not a connected bulk crystal")
    analyzer = SpacegroupAnalyzer(s, symprec=0.01, angle_tolerance=5)
    sg = analyzer.get_space_group_number()
    conv = analyzer.get_conventional_standard_structure()
    species, counts = np.unique(conv.atomic_numbers, return_counts=True)
    if len(conv) > MAX_COUNT or len(species) > MAX_SLOTS or set(nig.atomic_numbers) != set(species):
        raise ValueError("conventional cell outside model limits")
    # Keep graph positions in a Niggli cell. Only the targets use conventional counts.
    frac = nig.frac_coords.astype(np.float32) % 1
    cell = Lattice.from_parameters(*nig.lattice.parameters).matrix.astype(np.float32)
    graph = Structure(cell, nig.atomic_numbers, frac)
    dst, src, offset, r = graph.get_neighbor_list(6.0, numerical_tol=1e-8, exclude_self=True)
    if not len(r) or not np.isfinite(r).all() or r.min() < 0.5:
        raise ValueError("invalid graph")
    order = np.lexsort((offset[:, 2], offset[:, 1], offset[:, 0], src, r, dst))
    centers = dst[order]
    starts = np.maximum.accumulate(np.where(np.diff(centers, prepend=-1) != 0, np.arange(len(r)), 0))
    keep = order[np.arange(len(r)) - starts < 16]
    pad = (0, MAX_SLOTS - len(species))
    pairs = tuple(zip(species.tolist(), counts.tolist(), strict=True))
    return dict(
        atom_types=np.asarray(nig.atomic_numbers),
        frac_coords=frac,
        cell=cell,
        edge_index=np.stack([src[keep], dst[keep]]),
        cell_offsets=np.rint(offset[keep]).astype(np.int64),
        sg=sg - 1,
        system=SYSTEM_OF_SG[sg - 1],
        vcls=valence_class(pairs),
        num_atoms_conv=len(conv),
        conv_lengths=np.asarray(conv.lattice.abc, np.float32),
        conv_angles=np.asarray(conv.lattice.angles, np.float32),
        species=np.pad(species, pad),
        counts_conv=np.pad(counts, pad),
    )


def read_one(path):
    try:
        return parse(path), None
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        OSError,
    ) as e:
        return None, str(e)[:200]


def pack(rows):
    ptr = np.cumsum([0] + [len(r["atom_types"]) for r in rows])
    eptr = np.cumsum([0] + [len(r["cell_offsets"]) for r in rows])
    tensors = dict(
        ptr=ptr,
        eptr=eptr,
        edge_index=np.concatenate(
            [r["edge_index"] + i for r, i in zip(rows, ptr[:-1], strict=True)], axis=1
        ),
    )
    for key in rows[0]:
        if key != "edge_index":
            join = np.concatenate if key in ("frac_coords", "atom_types", "cell_offsets") else np.stack
            tensors[key] = join([r[key] for r in rows])
    # Store each distinct space-group / multiplicity-prefix mask once per shard.
    lookup = {}
    masks = [np.zeros(MAX_COUNT + 1, bool)]
    ids = np.zeros((len(rows), MAX_SLOTS), np.int64)
    for i, row in enumerate(rows):
        prefix = ()
        for j, c in enumerate(row["counts_conv"]):
            if not c:
                break
            sg = int(row["sg"]) + 1
            key = sg, prefix
            if key not in lookup:
                lookup[key] = len(masks)
                masks.append(
                    np.array([False] + [compatible(sg, prefix + (k,)) for k in range(1, MAX_COUNT + 1)])
                )
            ids[i, j] = lookup[key]
            prefix += (int(c),)
    tensors.update(mask_ids=ids, masks=np.stack(masks))
    return {k: torch.from_numpy(v) for k, v in tensors.items()}


def batch(db, lo, hi, device):
    a, b = int(db["ptr"][lo]), int(db["ptr"][hi])
    i, j = int(db["eptr"][lo]), int(db["eptr"][hi])
    skip = {
        "ptr",
        "eptr",
        "masks",
        "mask_ids",
        "edge_index",
        "cell_offsets",
        "atom_types",
        "frac_coords",
    }
    values = {k: v[lo:hi] for k, v in db.items() if k not in skip}
    values.update(
        atom_types=db["atom_types"][a:b],
        frac_coords=db["frac_coords"][a:b],
        edge_index=db["edge_index"][:, i:j] - a,
        cell_offsets=db["cell_offsets"][i:j],
        batch=torch.repeat_interleave(torch.arange(hi - lo), db["ptr"][lo : hi + 1].diff()),
        wyckoff_masks=db["masks"][db["mask_ids"][lo:hi]],
    )
    return SimpleNamespace(**{k: v.to(device) for k, v in values.items()})


def load(data, entry):
    path = data / entry["file"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Corrupt shard: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def prepare(args, mapper):
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    seen = set()
    hasher = hashlib.sha256()
    for part in ("train", "validation"):
        folder = getattr(args, part)
        paths = sorted(folder.rglob("*.cif"))
        if not paths:
            raise ValueError(f"No CIFs under {folder}")
        hashes = [digest(p) for p in paths]
        if not seen.isdisjoint(hashes):
            raise ValueError("Training and validation share identical CIFs")
        seen.update(hashes)
        for path, h in zip(paths, hashes, strict=True):
            hasher.update(json.dumps([part, str(path.relative_to(folder)), h]).encode())
        files[part] = paths
    spec = dict(source=hasher.hexdigest(), shard_size=args.shard_size, seed=args.seed, format=1)
    config = args.output / "source.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Changed source or split. Use a new output directory.")
    write_json(config, spec)
    result = dict(source=spec)
    for part, paths in files.items():
        if part == "train":
            np.random.default_rng(args.seed).shuffle(paths)
        entries = []
        for start in range(0, len(paths), args.shard_size):
            name = f"{part}-{start:08d}"
            path = args.output / (name + ".pt")
            record = args.output / (name + ".json")
            if record.exists():
                entry = json.loads(record.read_text())
                if entry["n"] and digest(path) != entry["sha256"]:
                    raise ValueError(f"Checksum mismatch in {path}")
            else:
                rows, errors = [], []
                group = paths[start : start + args.shard_size]
                for file, (row, error) in zip(group, mapper(read_one, group), strict=True):
                    if row is None:
                        errors.append(dict(file=str(file.relative_to(getattr(args, part))), error=error))
                    else:
                        rows.append(row)
                entry = dict(n=len(rows), file=path.name, rejected=len(errors))
                if rows:
                    save(pack(rows), path)
                    entry["sha256"] = digest(path)
                write_json(args.output / (name + ".rejected.json"), errors)
                write_json(record, entry)
            if entry["n"]:
                entries.append(entry)
        if not entries:
            raise ValueError(f"No eligible {part} structures. See rejection logs.")
        result[part] = entries
        print(part, sum(e["n"] for e in entries), "of", len(paths), flush=True)
    write_json(args.output / "manifest.json", result)


def main(argv):
    p = argparse.ArgumentParser(prog="scgen prepare")
    for split in ("train", "validation"):
        p.add_argument("--" + split, type=Path, required=True)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--shard-size", type=int, default=16384)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=20270110)
    args = p.parse_args(argv)
    if min(args.workers, args.shard_size) < 1:
        p.error("Positive shard size and workers required")
    if args.workers == 1:
        prepare(args, map)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            prepare(args, pool.imap)
