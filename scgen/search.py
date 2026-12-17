"""Batch coordinate search for a frozen CIVAE and a batched interatomic potential."""

import signal

import numpy as np

from .device.potentials import COVERAGE_CUTOFF


def _timeout(*_):
    raise TimeoutError("Crystal construction exceeded 45 seconds")


def _build(spec):
    from .pipeline_stages import build_decoded_case

    old = signal.signal(signal.SIGALRM, _timeout)
    try:
        signal.alarm(45)
        return build_decoded_case(spec)
    except TimeoutError as exc:
        return dict(spec, status="build_failed", error=str(exc))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _identity(structure):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    analyzer = SpacegroupAnalyzer(structure, symprec=0.001, angle_tolerance=0.1)
    conv = analyzer.get_conventional_standard_structure()
    a, b, c = conv.lattice.abc
    return (
        analyzer.get_space_group_number(),
        {int(el.Z): int(n) for el, n in conv.composition.items()},
        len(analyzer.find_primitive()),
        np.array([b / a, c / a]),
        np.array(conv.lattice.angles),
    )


def _accept(initial, final, ci, q):
    from ase.geometry.dimensionality import analyze_dimensionality
    from pymatgen.io.ase import AseAtomsAdaptor

    if (
        "evaluation_error" in q
        or not q["force_converged"]
        or abs(q["pressure_GPa"]) > 0.1
        or q["energy_per_atom"] < -20
        or not q["coverage"]["all_components_3d"]
    ):
        return False
    x, y = _identity(initial), _identity(final)
    target = dict(zip(ci["atom_types"], ci["atom_counts"], strict=True))
    if (
        x[:3] != y[:3]
        or x[0] != ci["spacegroup"]
        or x[1] != target
        or initial.composition.reduced_composition != final.composition.reduced_composition
        or np.max(abs(y[3] / x[3] - 1)) >= 0.01
        or np.max(abs(y[4] - x[4])) >= 0.5
    ):
        return False
    distances = final.distance_matrix
    np.fill_diagonal(distances, min(final.lattice.abc))
    if distances.min() < 0.5 or max(plane_gaps(final)) > 3.5:
        return False
    intervals = analyze_dimensionality(AseAtomsAdaptor.get_atoms(final), method="RDA")
    return any("3" in iv.dimtype and iv.a <= 1.3 < iv.b for iv in intervals)


def _evaluate(job):
    from .quality import quality_record

    initial, final, ci, prediction = job
    try:
        q = quality_record(final, prediction, 0.01, COVERAGE_CUTOFF)
        keep = _accept(initial, final, ci, q)
        return dict(
            status="accepted" if keep else "rejected",
            **{
                k: q[k]
                for k in ("formula", "raw_fmax", "pressure_GPa", "energy_per_atom", "evaluation_error")
                if k in q
            },
        )
    except (ValueError, TypeError, RuntimeError, AttributeError) as exc:
        return dict(status="evaluation_failed", error=str(exc))


def optimize(structures, seeds, backend, pool, trials, relax_steps):
    from .device.continuous_device_sco import ContinuousDeviceSCO
    from .device.incumbent_polish import polish_incumbents
    from .device.isotropic_device_sco import verify_isotropic_ci
    from .pipeline_stages import enumerate_case

    enumerated = pool.map(
        enumerate_case,
        [(j, dict(structure=s, geometry_policy="atomic")) for j, s in enumerate(structures)],
    )
    assignments = [enumerated[j].get("assignments", []) for j in range(len(structures))]
    engine = ContinuousDeviceSCO(
        structures,
        assignments,
        backend,
        seeds,
        relax_steps,
        0.01,
        worker_pool=pool,
        native_math=True,
        geometry_policy="atomic",
        require_interaction_coverage=True,
        geometry_feedback=True,
        max_slots=96,
        max_atoms=4096,
        startup_parallel=50,
        tpe_parallel=6,
        force_cap=1.0,
    )
    for spec in engine.specifications.values():
        spec.update(
            interaction_cutoff=COVERAGE_CUTOFF,
            geometry_feedback=True,
            feasible_starts=16,
            feasible_attempts=8192,
            require_3d_coverage=False,
        )
    found = engine.run(trials)
    found, _ = polish_incumbents(
        found, backend, blocks=4, max_steps=relax_steps, fmax=0.01, pressure_tolerance=0.1
    )
    for j, r in enumerate(found):
        if "structure" in r:
            verify_isotropic_ci(structures[j], r["structure"])
        if "error" in enumerated[j]:
            r["error"] = enumerated[j]["error"]
    return found


def generate_batch(z, start, args, model, backend, pool, dest):
    from hashlib import sha256

    from pymatgen.io.ase import AseAtomsAdaptor

    rows = []
    jobs = []
    for i, ci in enumerate(model.decode(z), start):
        row = dict(id=i, seed=args.seed + i, ci=ci, trials=0, status="invalid_ci")
        rows.append(row)
        if not ci["valid"]:
            continue
        if (
            backend.supported_elements is not None
            and not set(ci["atom_types"]) <= backend.supported_elements
        ):
            row["status"] = "unsupported_species"
            continue
        jobs.append((i, dict(id=i, seed=row["seed"], decoded=ci)))
    built = pool.map(_build, jobs) if jobs else {}
    indices = []
    for i, b in built.items():
        if b["status"] == "built":
            indices.append(i)
        else:
            rows[i - start].update(status=b["status"], error=b.get("error"))
    if not indices:
        return rows

    structures = [built[i]["structure"] for i in indices]
    seeds = [built[i]["seed"] for i in indices]
    found = optimize(structures, seeds, backend, pool, args.trials, args.relax_steps)
    successful = {}
    for i, r in zip(indices, found, strict=True):
        row = rows[i - start]
        row.update(status=r["status"], trials=len(r["trial_trace"]))
        if "error" in r:
            row["error"] = str(r["error"])
        if r["status"] == "completed":
            successful[i] = r["structure"]
    if successful:
        values = backend.evaluate_many([AseAtomsAdaptor.get_atoms(s) for s in successful.values()])
        results = pool.map(
            _evaluate,
            [
                (i, (built[i]["structure"], s, rows[i - start]["ci"], v))
                for (i, s), v in zip(successful.items(), values, strict=True)
            ],
        )
        for i, result in results.items():
            row = rows[i - start]
            row.update(result)
            if row["status"] == "accepted":
                path = dest / f"{i:08d}.cif"
                successful[i].to(filename=str(path))
                row.update(file=path.name, sha256=sha256(path.read_bytes()).hexdigest())
    return rows


def _spacing(matrix, i):
    j, k = [x for x in range(3) if x != i]
    return abs(np.linalg.det(matrix)) / np.linalg.norm(np.cross(matrix[j], matrix[k]))


def plane_gaps(structure):
    """Widest empty slab (A) along each lattice direction: the largest gap of fractional
    coordinate i times the spacing of the planes spanned by the other two vectors."""
    m = structure.lattice.matrix
    out = []
    for i in range(3):
        f = np.sort(structure.frac_coords[:, i] % 1.0)
        out.append(float(np.diff(np.concatenate([f, [f[0] + 1.0]])).max() * _spacing(m, i)))
    return out
