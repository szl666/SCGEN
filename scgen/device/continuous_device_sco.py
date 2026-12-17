"""Continuous batching of independent SCO studies with asynchronous CPU proposals and GPU FIRE."""

import copy
import time
from multiprocessing.connection import wait as connection_wait

from scgen.device.device_relax import FIRE_SOURCES, fire_types
from scgen.device.incumbent_polish import IncumbentDeviceSCOActor
from scgen.device.safe_device_relax import (
    PREDICTION_ERROR,
    PROJECTION_ERROR,
    STATE_ERROR,
    _json_tensor,
    cap_projected_forces,
)
from scgen.device.safe_device_sco import SafeDeviceParallelSCO

N_STARTUP_TRIALS = 50
TRIAL_FIELDS = ("trial", "atoms", "dynamics", "relaxed", "converged", "_pending_device_trial")


class ContinuousSCOActor(IncumbentDeviceSCOActor):
    """Original incumbent actor holding several in-flight trials of its study.

    Per-trial attributes are swapped in before the original methods run, so
    begin/accept/finish themselves are not reimplemented.
    """

    def __init__(self, spec):
        super().__init__(spec)
        import optuna

        sampler = self.study.sampler
        if (
            type(sampler) is not optuna.samplers.TPESampler
            or getattr(sampler, "_n_startup_trials", None) != N_STARTUP_TRIALS
        ):
            raise ValueError(
                "Continuous scheduling assumes the original TPESampler(n_startup_trials=50)"
            )
        self.trial_budget = spec["trial_budget"]
        self.startup_parallel = spec.get("startup_parallel", N_STARTUP_TRIALS)
        self.tpe_parallel = spec.get("tpe_parallel", 1)
        if (
            type(self.trial_budget) is not int
            or self.trial_budget < 1
            or type(self.startup_parallel) is not int
            or self.startup_parallel < 1
            or type(self.tpe_parallel) is not int
            or self.tpe_parallel < 1
        ):
            raise ValueError("Positive integer trial budget and parallelism limits required")
        self._asked = 0
        self._inflight = {}

    def _save(self, number):
        self._inflight[number] = {name: getattr(self, name, None) for name in TRIAL_FIELDS}

    def _load(self, number):
        if number not in self._inflight:
            raise ValueError(f"Trial {number} is not in flight")
        for name, value in self._inflight[number].items():
            setattr(self, name, value)

    def _may_ask(self):
        if self.status != "running" or self._asked >= self.trial_budget:
            return False
        if self._asked < N_STARTUP_TRIALS:
            return len(self._inflight) < self.startup_parallel
        return len(self._inflight) < self.tpe_parallel

    def begin_many(self, limit):
        """Begin trials while allowed, until `limit` of them need relaxation."""
        results, active = [], 0
        while active < limit and self._may_ask():
            result = self.begin(None)
            self._asked += 1
            result["trial_number"] = self.trial.number
            if result["kind"] == "active":
                self._save(self.trial.number)
                active += 1
            results.append(result)
        return results

    def accept(self, packet):
        number = packet["trial_number"]
        self._load(number)
        result = self.accept_relaxation(packet)
        if result["kind"] == "ready":
            self._save(number)
        else:
            self._inflight.pop(number)
        result["trial_number"] = number
        return result

    def finish_number(self, value):
        number, efs = value
        self._load(number)
        previous = self.optimizer.best_energies.get(0, float("inf"))
        try:
            result = self.finish(efs)
        finally:
            self._inflight.pop(number, None)
        result["trial_number"] = number
        if self.optimizer.best_energies.get(0, float("inf")) < previous:
            result["best"] = self.best(None)
        return result

    def dispatch(self, ops):
        out = []
        for op, payload in ops:
            if op == "accept":
                out.append(self.accept(payload))
            elif op == "finish":
                out.append(self.finish_number(payload))
            elif op == "begin":
                out.extend(self.begin_many(payload))
            else:
                raise ValueError(f"Unknown continuous actor operation {op}")
        return dict(
            results=out,
            may_ask=self._may_ask(),
            inflight=len(self._inflight),
            asked=self._asked,
            status=self.status,
        )

    def drop_inflight(self, _):
        """Terminal study failure: forget in-flight trials (no tell, no trace)."""
        dropped = sorted(self._inflight)
        self._inflight.clear()
        return dropped

    def result(self, value):
        result = super().result(value)
        result["trial_trace"] = sorted(result["trial_trace"], key=lambda record: record["number"])
        result["continuous"] = dict(asked=self._asked, inflight_at_end=len(self._inflight))
        return result


class AsyncPool:
    """Non-blocking requests on an existing ActorPool's processes.

    At most one outstanding request per worker; a worker answers in order.
    Never mix with the pool's own synchronous calls while requests are pending.
    """

    def __init__(self, pool):
        self.pool = pool
        self.busy = [None] * pool.workers
        self.metrics = dict(requests=0, items=0, worker_seconds=0.0, wait_seconds=0.0)

    def idle_workers(self):
        return [w for w, job in enumerate(self.busy) if job is None]

    def outstanding(self):
        return sum(job is not None for job in self.busy)

    def submit(self, worker, operation, argument, items):
        if self.busy[worker] is not None:
            raise RuntimeError("Worker already has an outstanding request")
        if any(index % self.pool.workers != worker for index, _ in items):
            raise ValueError("Actor shard mismatch")
        self.pool.connections[worker].send((operation, argument, items))
        self.busy[worker] = (operation, [index for index, _ in items])
        self.metrics["requests"] += 1
        self.metrics["items"] += len(items)

    def poll(self, timeout=0.0):
        pending = [self.pool.connections[w] for w, job in enumerate(self.busy) if job is not None]
        if not pending:
            return []
        tick = time.perf_counter()
        ready = connection_wait(pending, timeout)
        self.metrics["wait_seconds"] += time.perf_counter() - tick
        out = []
        for connection in ready:
            worker = self.pool.connections.index(connection)
            try:
                response = connection.recv()
            except EOFError as error:
                raise RuntimeError(f"CPU worker {worker} closed its pipe") from error
            operation, ids = self.busy[worker]
            self.busy[worker] = None
            self.metrics["worker_seconds"] += response.get("seconds", 0.0)
            if "error" in response:
                raise RuntimeError(
                    f"worker {worker}: {response['error']}\n{response.get('traceback', '')}"
                )
            if set(response["values"]) != set(ids):
                raise RuntimeError("Worker response identity mismatch")
            out.append((worker, operation, response["values"]))
        return out

    def drain(self):
        while self.outstanding():
            self.poll(1.0)


class SlotFIRE:
    """Fixed-capacity slot pool driven by the frozen BatchedFIRE functions."""

    TENSORS3 = ("positions", "vel")

    def __init__(self, capacity, nmax, mmax, device):
        import torch

        BatchedFIRE, _ = fire_types()
        self.BatchedFIRE = BatchedFIRE
        self.device = torch.device(device)
        self.count, self.nmax, self.mmax = capacity, nmax, mmax
        f64 = dict(dtype=torch.float64, device=self.device)
        c, n, m = capacity, nmax, mmax
        self.positions = torch.zeros((c, n, 3), **f64)
        self.vel = torch.zeros((c, n, 3), **f64)
        self.cell = torch.eye(3, **f64).repeat(c, 1, 1)
        self.Jacobian = torch.zeros((c, 3 * n, m), **f64)
        self.Jacobian_inv = torch.zeros((c, m, 3 * n), **f64)
        self.Jcart = torch.zeros((c, 3 * n, m), **f64)
        self.Jcart_inv = torch.zeros((c, m, 3 * n), **f64)
        self.const_shift = torch.zeros((c, 3 * n), **f64)
        self.indices = torch.arange(n, device=self.device).repeat(c, 1)
        self.inverse_indices = self.indices.clone()
        self.natoms = torch.ones(c, dtype=torch.int64, device=self.device)
        self.atom_mask = torch.zeros((c, n), dtype=torch.bool, device=self.device)
        self.case_ids = torch.full((c,), -1, dtype=torch.int64, device=self.device)
        self.active = torch.zeros(c, dtype=torch.bool, device=self.device)
        self.converged = torch.zeros_like(self.active)
        self.termination = torch.zeros(c, dtype=torch.int64, device=self.device)
        self.vel_initialized = torch.zeros_like(self.active)
        self.nsteps = torch.zeros(c, dtype=torch.int64, device=self.device)
        self.Nsteps = torch.zeros_like(self.nsteps)
        self.Nmin = torch.zeros_like(self.nsteps)
        self.last_power = torch.full((c,), float("nan"), **f64)
        for name in ("dt", "dtmax", "maxstep", "finc", "fdec", "astart", "fa", "a"):
            setattr(self, name, torch.ones(c, **f64))
        # Model-side per-slot data (torch_sim conventions from atoms_to_state).
        self.model_cell = torch.eye(3, **f64).repeat(c, 1, 1)
        self.masses = torch.zeros((c, n), **f64)
        self.numbers = torch.zeros((c, n), dtype=torch.int64, device=self.device)
        self.last_energy = torch.zeros(c, **f64)
        self.last_force = torch.zeros((c, n, 3), **f64)
        self.last_projected = torch.zeros((c, n, 3), **f64)
        self.last_stress = torch.zeros((c, 3, 3), **f64)
        self.clipped_steps = torch.zeros(c, dtype=torch.int64, device=self.device)

    # Frozen formulas, bound to this pool (duck-typed BatchedFIRE state).
    def project_forces(self, raw):
        return self.BatchedFIRE.project_forces(self, raw)

    def project_positions(self, proposed):
        return self.BatchedFIRE.project_positions(self, proposed)

    def _check_tensor(self, value):
        return self.BatchedFIRE._check_tensor(self, value)

    def retire(self, mask):
        return self.BatchedFIRE.retire(self, mask)

    def step(self, projected_force):
        return self.BatchedFIRE.step(self, projected_force)

    def grow(self, nmax, mmax):
        """Reallocate with larger padding; existing slot contents are kept."""
        import torch

        if nmax <= self.nmax and mmax <= self.mmax:
            return
        nmax, mmax = max(nmax, self.nmax), max(mmax, self.mmax)
        old = self.__dict__.copy()
        self.__init__(self.count, nmax, mmax, self.device)
        n = old["nmax"]
        for name, value in old.items():
            if not isinstance(value, torch.Tensor):
                continue
            target = getattr(self, name)
            if name in ("indices", "inverse_indices"):
                target[:, :n] = value
                continue
            target[tuple(slice(0, s) for s in value.shape)] = value

    def insert(self, slots, batch, model_state, natoms):
        """Copy members of a CPU BatchedFIRE (and their model data) into slots."""
        import torch

        index = torch.tensor(slots, dtype=torch.int64, device=self.device)
        n, m = self.nmax, self.mmax
        k = len(slots)

        def padded(value, shape, fill=0.0):
            out = torch.full((k, *shape), fill, dtype=value.dtype)
            out[tuple([slice(None)] + [slice(0, s) for s in value.shape[1:]])] = value
            return out

        values = dict(
            positions=padded(batch.positions, (n, 3)),
            vel=padded(batch.vel, (n, 3)),
            cell=batch.cell,
            Jacobian=padded(batch.Jacobian, (3 * n, m)),
            Jacobian_inv=padded(batch.Jacobian_inv, (m, 3 * n)),
            Jcart=padded(batch.Jcart, (3 * n, m)),
            Jcart_inv=padded(batch.Jcart_inv, (m, 3 * n)),
            const_shift=padded(batch.const_shift, (3 * n,)),
            natoms=batch.natoms,
            vel_initialized=batch.vel_initialized,
            nsteps=batch.nsteps,
            Nsteps=batch.Nsteps,
            Nmin=batch.Nmin,
            last_power=batch.last_power,
            dt=batch.dt,
            dtmax=batch.dtmax,
            maxstep=batch.maxstep,
            finc=batch.finc,
            fdec=batch.fdec,
            astart=batch.astart,
            fa=batch.fa,
            a=batch.a,
        )
        indices = torch.arange(n).repeat(k, 1)
        for row, count in enumerate(natoms):
            indices[row, :count] = batch.indices[row, :count]
        values["indices"] = indices
        values["inverse_indices"] = torch.argsort(indices, dim=1)
        values["atom_mask"] = torch.arange(n)[None, :] < torch.tensor(natoms)[:, None]
        values["model_cell"] = model_state["cell"]
        values["masses"] = padded(model_state["masses"], (n,))
        values["numbers"] = padded(model_state["numbers"], (n,))
        for name, value in values.items():
            target = getattr(self, name)
            target.index_copy_(0, index, value.to(device=self.device, dtype=target.dtype))
        zero = dict(converged=False, termination=0, last_energy=0.0, clipped_steps=0)
        for name, value in zero.items():
            getattr(self, name).index_fill_(0, index, value)
        for name in ("last_force", "last_projected", "last_stress"):
            getattr(self, name).index_fill_(0, index, 0.0)
        self.case_ids.index_copy_(0, index, index)
        self.active.index_fill_(0, index, True)


class TorchSimModel:
    """Production adapter: packed tensors -> SimState -> TorchSim model."""

    def __init__(self, backend, graph="production"):
        from torch_sim.io import atoms_to_state
        from torch_sim.state import SimState

        self.backend, self.atoms_to_state, self.SimState = backend, atoms_to_state, SimState
        self.graph, self.planned = graph, None

    def describe(self, atoms):
        import torch

        state = self.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
        counts = [len(a) for a in atoms]
        nmax = max(counts)
        k = len(atoms)
        masses = torch.zeros((k, nmax), dtype=torch.float64)
        numbers = torch.zeros((k, nmax), dtype=torch.int64)
        positions = torch.zeros((k, nmax, 3), dtype=torch.float64)
        offset = 0
        for row, count in enumerate(counts):
            masses[row, :count] = state.masses[offset : offset + count]
            numbers[row, :count] = state.atomic_numbers[offset : offset + count]
            positions[row, :count] = state.positions[offset : offset + count]
            offset += count
        return dict(
            cell=state.cell.clone(),
            masses=masses,
            numbers=numbers,
            positions=positions,
            pbc=state.pbc.clone(),
            state=state,
        )

    def __call__(self, positions, masses, cell, pbc, numbers, system_idx, natoms=None):
        state = self.SimState(
            positions=positions,
            masses=masses,
            cell=cell,
            pbc=pbc,
            atomic_numbers=numbers,
            system_idx=system_idx,
        )
        return self.backend.model(state)


class ContinuousDeviceSCO(SafeDeviceParallelSCO):
    """Same constructor and results as the incumbent device SCO; continuous run()."""

    def __init__(
        self,
        *args,
        max_slots=100,
        max_atoms=4096,
        startup_parallel=N_STARTUP_TRIALS,
        tpe_parallel=1,
        model_adapter=None,
        force_cap=1.0,
        round_callback_seconds=0.0,
        begin_batch=4,
        max_finals=64,
        max_final_atoms=2048,
        graph="production",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if (
            type(max_slots) is not int
            or max_slots < 1
            or type(max_atoms) is not int
            or max_atoms < 1
            or type(startup_parallel) is not int
            or startup_parallel < 1
            or type(tpe_parallel) is not int
            or tpe_parallel < 1
            or type(begin_batch) is not int
            or begin_batch < 1
        ):
            raise ValueError("Positive integer slot, atom, parallelism and batch limits required")
        self.max_slots, self.max_atoms = max_slots, max_atoms
        self.startup_parallel, self.tpe_parallel = startup_parallel, tpe_parallel
        self.model_adapter, self.force_cap = model_adapter, float(force_cap)
        self.round_callback_seconds, self.begin_batch = round_callback_seconds, begin_batch
        if (
            type(max_finals) is not int
            or max_finals < 1
            or type(max_final_atoms) is not int
            or max_final_atoms < 1
        ):
            raise ValueError("Positive integer final-evaluation limits required")
        self.max_finals, self.max_final_atoms = max_finals, max_final_atoms
        self.graph = graph
        self._best_cache = {}
        self.device_metrics.update(
            scheduler="continuous",
            max_slots=max_slots,
            max_atoms=max_atoms,
            startup_parallel=startup_parallel,
            tpe_parallel=tpe_parallel,
            tpe_search_semantics_changed=tpe_parallel > 1,
            fire_source_sha256=dict(FIRE_SOURCES),
            iterations=0,
            model_calls=0,
            step_members=0,
            final_members=0,
            batch_sizes={},
            insertions=0,
            exits=dict(converged=0, max_steps=0, numerical_trial_failed=0),
            force_clipped_steps=0,
            iteration_seconds=0.0,
            model_seconds=0.0,
            host_seconds=0.0,
            cpu_wait_seconds=0.0,
            status_sync_seconds=0.0,
            export_seconds=0.0,
            insert_seconds=0.0,
        )

    def best_snapshot(self):
        return copy.deepcopy(self._best_cache)

    # ------------------------------------------------------------------ run
    def run(self, trials, on_round=None):
        if trials < 1:
            raise ValueError("Positive number of SCO trials required")
        if self._started:
            raise RuntimeError(
                "ParallelSCO is one-shot; create a new coordinator for another complete search"
            )
        self._started = True
        if self.pool is None:
            raise ValueError("Continuous SCO requires the caller-owned ActorPool")
        model = self.model_adapter or TorchSimModel(self.backend, graph=self.graph)
        self.model = model
        pool = AsyncPool(self.pool)
        self.async_pool = pool
        dm, studies = self.device_metrics, {}
        started = time.perf_counter()
        specs = {
            i: dict(
                spec,
                device_index=i,
                trial_budget=trials,
                startup_parallel=self.startup_parallel,
                tpe_parallel=self.tpe_parallel,
            )
            for i, spec in self.specifications.items()
        }
        for i in specs:
            studies[i] = dict(
                may_ask=True,
                status="running",
                inflight=0,
                asked=0,
                finished=0,
                steps=0,
                relaxations=0,
                ops=[],
                requested_begin=False,
            )
        try:
            # Asynchronous actor construction: a worker that is ready proposes at once.
            shards = {}
            for i, spec in specs.items():
                shards.setdefault(i % self.pool.workers, []).append((i, spec))
            for worker in range(self.pool.workers):
                pool.submit(
                    worker,
                    "reset",
                    "scgen.device.continuous_device_sco:ContinuousSCOActor",
                    shards.get(worker, []),
                )
            ready_workers = set()
            self._run_loop(trials, on_round, pool, model, studies, ready_workers, started)
        except BaseException:
            try:
                pool.drain()
            except Exception:
                pass
            raise
        tick = time.perf_counter()
        final = self.pool.call("result", [(i, None) for i in self.specifications])
        for i, result in final.items():
            for name, value in result.pop("functions").items():
                total = self.functions.setdefault(name, dict(calls=0, seconds=0.0))
                total["calls"] += value["calls"]
                total["seconds"] += value["seconds"]
            self.results[i].update(result)
        self.timings["collect"] += time.perf_counter() - tick
        self.worker_metrics = dict(copy.deepcopy(self.pool.metrics), asynchronous=dict(pool.metrics))
        dm["wall_seconds"] = time.perf_counter() - started
        planned = getattr(model, "planned", None)
        dm["graph"] = dict(
            mode=self.graph, stats=copy.deepcopy(planned.stats) if planned is not None else None
        )
        return self.results

    def _run_loop(self, trials, on_round, pool, model, studies, ready_workers, started):
        import torch
        from ase.optimize import FIRE
        from ase.stress import full_3x3_to_voigt_6_stress

        BatchedFIRE, _ = fire_types()
        dm = self.device_metrics
        workers = self.pool.workers
        waiting = []  # (priority key, study, trial_number, relaxation atoms)
        finals = []  # (study, trial_number, inference atoms)
        slots = {}  # slot -> (study, trial_number, natoms)
        free = list(range(self.max_slots))
        fire = None
        pbc = None
        membership_version, cached_pack = 0, None
        progress_min, last_round_time = -1, time.perf_counter()
        mean_steps_prior = 30.0

        def priority(i):
            s = studies[i]
            mean = (s["steps"] + mean_steps_prior) / (s["relaxations"] + 1)
            return (trials - s["finished"]) * (mean + 2)

        def handle(i, out):
            s = studies[i]
            s.update(
                may_ask=out["may_ask"],
                inflight=out["inflight"],
                asked=out["asked"],
                status=out["status"],
            )
            for result in out["results"]:
                kind = result["kind"]
                self._record(i, result)
                if "best" in result and result["best"]:
                    self._best_cache[i] = result["best"]
                if kind == "active":
                    waiting.append((i, result["trial_number"], result["relaxation_atoms"]))
                elif kind == "ready":
                    finals.append((i, result["trial_number"], result["atoms"]))
                elif kind in ("penalized", "finished", "trial_failed"):
                    s["finished"] += 1
                elif kind == "failed":
                    s["finished"] += 1
                    s["status"] = "potential_failed"
                else:
                    raise ValueError(f"Unknown actor result kind {kind}")
            if s["status"] != "running":
                # Terminal study failure: remove its other trials everywhere.
                waiting[:] = [w for w in waiting if w[0] != i]
                finals[:] = [f for f in finals if f[0] != i]
                for slot, (j, _, _) in list(slots.items()):
                    if j == i:
                        fire.active[slot] = False
                        del slots[slot]
                        free.append(slot)
                s["ops"].append(("__drop__", None))

        def compose_requests():
            # One outstanding request per worker; feedback first, then proposals.
            capacity_left = self.max_slots - len(slots) - len(waiting)
            for worker in pool.idle_workers():
                if worker not in ready_workers:
                    continue
                items = []
                begin_budget = self.begin_batch
                mine = [i for i in studies if i % workers == worker]
                for i in mine:
                    s = studies[i]
                    if any(op == "__drop__" for op, _ in s["ops"]):
                        s["ops"] = []
                        continue
                    ops = list(s["ops"])
                    s["ops"] = []
                    # Feedback may free this study's next trial; the actor itself
                    # decides whether it may start, so piggyback one proposal.
                    if (
                        s["status"] == "running"
                        and s["asked"] < trials
                        and (ops or (s["may_ask"] and capacity_left > 0))
                    ):
                        ops.append(("begin", 1))
                    if ops:
                        items.append((i, ops))
                # Additional proposals for the highest-priority studies of this worker.
                extra = sorted(
                    (
                        i
                        for i in mine
                        if studies[i]["status"] == "running"
                        and studies[i]["may_ask"]
                        and studies[i]["asked"] < trials
                    ),
                    key=priority,
                    reverse=True,
                )
                chosen = {i for i, _ in items}
                for i in extra:
                    if begin_budget <= 0 or capacity_left <= 0:
                        break
                    if i in chosen:
                        continue
                    items.append((i, [("begin", 2)]))
                    begin_budget -= 2
                    capacity_left -= 2
                if items:
                    for i, ops in items:
                        studies[i]["may_ask"] = False  # refreshed by the answer
                    pool.submit(worker, "call", "dispatch", items)

        def all_done():
            return (
                all(
                    s["status"] != "running"
                    or (s["asked"] >= trials and s["inflight"] == 0 and not s["ops"])
                    for s in studies.values()
                )
                and not waiting
                and not finals
                and not slots
            )

        def insert_waiting():
            nonlocal fire, pbc, membership_version
            if not waiting or not free:
                return
            tick = time.perf_counter()
            waiting.sort(key=lambda w: priority(w[0]), reverse=True)
            atoms_in_use = sum(n for _, _, n in slots.values())
            chosen = []
            while waiting and len(chosen) < len(free):
                i, number, atoms = waiting[0]
                if atoms_in_use + len(atoms) > self.max_atoms and (slots or chosen):
                    break
                waiting.pop(0)
                chosen.append((i, number, atoms))
                atoms_in_use += len(atoms)
            if not chosen:
                return
            copies = [a.copy() for _, _, a in chosen]
            dynamics = []
            for a in copies:
                dyn = FIRE(a, logfile=None)
                dyn.fmax, dyn.max_steps = self.device_fmax, self.device_max_steps
                dynamics.append(dyn)
            ids = [i for i, _, _ in chosen]
            batch = BatchedFIRE(dynamics, list(range(len(ids))), device="cpu")
            for name in ("cell", "Jacobian", "Jacobian_inv", "Jcart", "Jcart_inv"):
                if not bool(torch.isfinite(getattr(batch, name)).all()):
                    raise ValueError(f"Nonfinite fixed constraint matrix: {name}")
            described = model.describe(copies)
            same = (batch.positions == described["positions"]) | (
                torch.isnan(batch.positions) & torch.isnan(described["positions"])
            )
            if not bool(same.all()):
                raise RuntimeError("Device optimizer and model bridge initial geometry differs")
            if pbc is None:
                pbc = described["pbc"].to(self.backend.device)
            elif not torch.equal(described["pbc"].to(pbc.device), pbc):
                raise ValueError("All slots must share the original periodic boundary flags")
            if fire is None:
                fire = SlotFIRE(self.max_slots, batch.nmax, batch.mmax, self.backend.device)
            fire.grow(batch.nmax, batch.mmax)
            # Original state_before_evaluation check for check 0, on exact host copies.
            healthy = []
            for row, (i, number, a) in enumerate(chosen):
                state = [
                    batch.positions[row],
                    batch.vel[row],
                    batch.const_shift[row],
                    batch.dt[row],
                    batch.a[row],
                ]
                if all(bool(torch.isfinite(v).all()) for v in state):
                    healthy.append(row)
                else:
                    packet = dict(
                        id=i,
                        error=STATE_ERROR,
                        local_steps=int(batch.nsteps[row]),
                        diagnostics=dict(
                            phase="state_before_evaluation",
                            check_index=0,
                            atomic_numbers=a.numbers.tolist(),
                        ),
                        trial_number=number,
                    )
                    studies[i]["ops"].append(("accept", packet))
                    dm["exits"]["numerical_trial_failed"] += 1
            if healthy:
                target = [free.pop() for _ in healthy]
                sub = {
                    name: getattr(batch, name)[healthy]
                    for name in (
                        "positions",
                        "vel",
                        "cell",
                        "Jacobian",
                        "Jacobian_inv",
                        "Jcart",
                        "Jcart_inv",
                        "const_shift",
                        "natoms",
                        "vel_initialized",
                        "nsteps",
                        "Nsteps",
                        "Nmin",
                        "last_power",
                        "dt",
                        "dtmax",
                        "maxstep",
                        "finc",
                        "fdec",
                        "astart",
                        "fa",
                        "a",
                        "indices",
                    )
                }
                view = type("View", (), sub)
                model_state = dict(
                    cell=described["cell"][healthy],
                    masses=described["masses"][healthy],
                    numbers=described["numbers"][healthy],
                )
                natoms = [len(chosen[row][2]) for row in healthy]
                fire.insert(target, view, model_state, natoms)
                for slot, row, n in zip(target, healthy, natoms):
                    slots[slot] = (chosen[row][0], chosen[row][1], n)
                membership_version += 1
                dm["insertions"] += len(healthy)
            dm["insert_seconds"] += time.perf_counter() - tick

        def pack():
            nonlocal cached_pack
            if cached_pack is not None and cached_pack[0] == membership_version:
                return cached_pack[1]
            order = sorted(slots)
            atom_slots, atom_index, system = [], [], []
            for k, slot in enumerate(order):
                n = slots[slot][2]
                atom_slots.extend([slot] * n)
                atom_index.extend(range(n))
                system.extend([k] * n)
            device = fire.device
            value = dict(
                order=order,
                slots=torch.tensor(order, dtype=torch.int64, device=device),
                atom_slots=torch.tensor(atom_slots, dtype=torch.int64, device=device),
                atom_index=torch.tensor(atom_index, dtype=torch.int64, device=device),
                system=torch.tensor(system, dtype=torch.int64, device=device),
            )
            cached_pack = (membership_version, value)
            return value

        def gpu_iteration():
            nonlocal membership_version
            tick = time.perf_counter()
            members = pack() if slots else None
            # Final feedback evaluations ride along with their own limits, so a
            # full slot pool never delays a finished relaxation's evaluation.
            take, final_atoms = [], 0
            finals.sort(key=lambda f: priority(f[0]), reverse=True)
            while (
                finals
                and len(take) < self.max_finals
                and (final_atoms + len(finals[0][2]) <= self.max_final_atoms or not take)
            ):
                item = finals.pop(0)
                take.append(item)
                final_atoms += len(item[2])
            device = fire.device
            parts = []
            if members is not None:
                parts.append(
                    dict(
                        positions=fire.positions[members["atom_slots"], members["atom_index"]],
                        masses=fire.masses[members["atom_slots"], members["atom_index"]],
                        numbers=fire.numbers[members["atom_slots"], members["atom_index"]],
                        cell=fire.model_cell[members["slots"]],
                        system=members["system"],
                        count=len(members["order"]),
                    )
                )
            final_counts = [len(a) for _, _, a in take]
            if take:
                described = model.describe([a for _, _, a in take])
                state = described["state"]
                offset = parts[0]["count"] if parts else 0
                system = (
                    torch.repeat_interleave(torch.arange(len(take)), torch.tensor(final_counts)) + offset
                )
                parts.append(
                    dict(
                        positions=state.positions.to(device),
                        masses=state.masses.to(device),
                        numbers=state.atomic_numbers.to(device=device, dtype=torch.int64),
                        cell=state.cell.to(device),
                        system=system.to(device),
                        count=len(take),
                    )
                )

            def cat(key):
                return torch.cat([p[key] for p in parts]) if len(parts) > 1 else parts[0][key]

            total = sum(p["count"] for p in parts)
            positions = cat("positions")
            self.backend.metrics["calls"] += 1
            self.backend.metrics["batch_sizes"][str(total)] += 1
            self.backend.metrics["structures"] += total
            mtick = time.perf_counter()
            natoms = (
                [slots[slot][2] for slot in members["order"]] if members is not None else []
            ) + final_counts
            prediction = model(
                positions, cat("masses"), cat("cell"), pbc, cat("numbers"), cat("system"), natoms
            )
            for name, shape in dict(
                energy=(total,), forces=(int(positions.shape[0]), 3), stress=(total, 3, 3)
            ).items():
                value = prediction[name]
                if (
                    not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != shape
                    or value.dtype != torch.float64
                ):
                    raise ValueError(f"Model {name} shape/dtype differs from original bridge contract")
            model_seconds = time.perf_counter() - mtick
            dm["model_calls"] += 1
            dm["batch_sizes"][str(total)] = dm["batch_sizes"].get(str(total), 0) + 1
            exits, failures = [], []
            if members is not None:
                k = len(members["order"])
                natoms_step = int(members["atom_slots"].numel())
                raw = torch.zeros_like(fire.positions)
                raw[members["atom_slots"], members["atom_index"]] = prediction["forces"][
                    :natoms_step
                ].detach()
                fire.last_energy[members["slots"]] = prediction["energy"][:k].detach()
                fire.last_stress[members["slots"]] = prediction["stress"][:k].detach()
                active = fire.active
                finite = (
                    torch.isfinite(fire.last_energy)
                    & torch.isfinite(fire.last_stress).all(dim=(1, 2))
                    & torch.isfinite(raw).all(dim=(1, 2))
                )
                bad_pred = active & ~finite
                active = active & ~bad_pred
                raw = torch.where(active[:, None, None], raw, 0.0)
                fire.last_force = torch.where(active[:, None, None], raw, fire.last_force)
                fire.active = active
                projected = fire.project_forces(raw)
                bad_proj = active & ~torch.isfinite(projected).all(dim=(1, 2))
                active = active & ~bad_proj
                fire.active = active
                projected = torch.where(active[:, None, None], projected, 0.0)
                fire.last_projected = torch.where(active[:, None, None], projected, fire.last_projected)
                maximum = torch.linalg.vector_norm(projected, dim=2).amax(dim=1)
                converged = active & (maximum < self.device_fmax)
                exhausted = active & ~converged & (fire.nsteps >= self.device_max_steps)
                fire.converged |= converged
                fire.termination = torch.where(converged, 1, torch.where(exhausted, 2, fire.termination))
                fire.retire(converged | exhausted)
                step_force, clipped = cap_projected_forces(projected, self.force_cap)
                step_force = torch.where(fire.active[:, None, None], step_force, 0.0)
                fire.clipped_steps += (clipped & fire.active).to(torch.int64)
                fire.step(step_force)
                finite_state = torch.ones_like(fire.active)
                for name in ("positions", "vel", "const_shift", "dt", "a"):
                    finite_state &= (
                        torch.isfinite(getattr(fire, name)).reshape(fire.count, -1).all(dim=1)
                    )
                bad_state = fire.active & ~finite_state
                fire.retire(bad_state)
                status = (
                    converged.to(torch.int8)
                    + 2 * exhausted.to(torch.int8)
                    + 3 * bad_pred.to(torch.int8)
                    + 4 * bad_proj.to(torch.int8)
                    + 5 * bad_state.to(torch.int8)
                )
                stick = time.perf_counter()
                status_cpu = status[members["slots"]].cpu().numpy()
                dm["status_sync_seconds"] += time.perf_counter() - stick
                dm["step_members"] += k
                etick = time.perf_counter()
                leaving = [(slot, int(code)) for slot, code in zip(members["order"], status_cpu) if code]
                if leaving:
                    self._export(
                        fire,
                        leaving,
                        slots,
                        exits,
                        failures,
                        full_3x3_to_voigt_6_stress,
                        dict(raw=raw, projected=projected),
                    )
                    for slot, _ in leaving:
                        del slots[slot]
                        free.append(slot)
                    membership_version += 1
                dm["export_seconds"] += time.perf_counter() - etick
            if take:
                k0 = parts[0]["count"] if members is not None else 0
                a0 = int(members["atom_slots"].numel()) if members is not None else 0
                energy = prediction["energy"][k0:].detach().cpu().numpy()
                forces = prediction["forces"][a0:].detach().cpu().numpy()
                stress = prediction["stress"][k0:].detach().cpu().numpy()
                offset = 0
                for row, ((i, number, a), n) in enumerate(zip(take, final_counts)):
                    value = dict(
                        energy=float(energy[row]),
                        forces=forces[offset : offset + n].copy(),
                        stress=full_3x3_to_voigt_6_stress(stress[row]).copy(),
                    )
                    offset += n
                    studies[i]["ops"].append(("finish", (number, value)))
                dm["final_members"] += len(take)
            for i, packet in exits + failures:
                studies[i]["ops"].append(("accept", packet))
            elapsed = time.perf_counter() - tick
            dm["iterations"] += 1
            dm["iteration_seconds"] += elapsed
            dm["model_seconds"] += model_seconds
            self.timings["inference"] += model_seconds
            dm["host_seconds"] += elapsed - model_seconds

        # ---------------------------------------------------------------- loop
        while True:
            for worker, operation, values in pool.poll(0.0):
                if operation == "reset":
                    ready_workers.add(worker)
                    continue
                for i, out in values.items():
                    handle(i, out)
            compose_requests()
            insert_waiting()
            if slots or finals:
                gpu_iteration()
            elif all_done() and not pool.outstanding():
                break
            else:
                tick = time.perf_counter()
                for worker, operation, values in pool.poll(1.0):
                    if operation == "reset":
                        ready_workers.add(worker)
                        continue
                    for i, out in values.items():
                        handle(i, out)
                dm["cpu_wait_seconds"] += time.perf_counter() - tick
            if on_round:
                running = [s["finished"] for s in studies.values() if s["status"] == "running"]
                level = min(running) if running else trials
                now = time.perf_counter()
                if level > progress_min and now - last_round_time >= self.round_callback_seconds:
                    record = dict(
                        round=level - 1,
                        active_studies=len(running),
                        finished_trials=[studies[i]["finished"] for i in sorted(studies)],
                        wall_seconds=now - last_round_time,
                        scheduler="continuous",
                        slots=len(slots),
                        waiting=len(waiting),
                        finals=len(finals),
                    )
                    progress_min, last_round_time = level, now
                    ctick = time.perf_counter()
                    on_round(record)
                    self.timings["callbacks"] += time.perf_counter() - ctick
        self.timings["relaxation"] = dm["iteration_seconds"]
        if fire is not None:
            dm["force_clipped_steps"] = int(fire.clipped_steps.sum().item()) + dm["force_clipped_steps"]

    def _export(self, fire, leaving, slots, exits, failures, voigt, masks):
        """One host copy of every leaving member's state, original packet layout."""
        import torch

        index = torch.tensor([slot for slot, _ in leaving], dtype=torch.int64, device=fire.device)
        exported = {
            name: getattr(fire, name).index_select(0, index).cpu().numpy()
            for name in (
                "positions",
                "vel",
                "vel_initialized",
                "const_shift",
                "nsteps",
                "converged",
                "dt",
                "a",
                "Nsteps",
                "last_energy",
                "last_force",
                "last_stress",
                "clipped_steps",
            )
        }
        dm = self.device_metrics
        for row, (slot, code) in enumerate(leaving):
            i, number, n = slots[slot]
            dm["force_clipped_steps"] += int(exported["clipped_steps"][row])
            if code in (1, 2):
                packet = dict(
                    id=i,
                    trial_number=number,
                    positions=exported["positions"][row, :n].copy(),
                    const_shift=exported["const_shift"][row, : 3 * n].copy(),
                    local_steps=int(exported["nsteps"][row]),
                    converged=bool(exported["converged"][row]),
                    velocity=(
                        exported["vel"][row, :n].reshape(-1).copy()
                        if exported["vel_initialized"][row]
                        else None
                    ),
                    dt=float(exported["dt"][row]),
                    a=float(exported["a"][row]),
                    Nsteps=int(exported["Nsteps"][row]),
                    last_evaluation=dict(
                        energy=float(exported["last_energy"][row]),
                        free_energy=float(exported["last_energy"][row]),
                        forces=exported["last_force"][row, :n].copy(),
                        stress=voigt(exported["last_stress"][row]).copy(),
                    ),
                )
                exits.append((i, packet))
                dm["exits"]["converged" if code == 1 else "max_steps"] += 1
            else:
                error, phase = {
                    3: (PREDICTION_ERROR, "potential_prediction"),
                    4: (PROJECTION_ERROR, "force_projection"),
                    5: (STATE_ERROR, "state_before_evaluation"),
                }[code]
                steps = int(exported["nsteps"][row])
                values = dict(
                    positions=fire.positions[slot, :n],
                    velocity=fire.vel[slot, :n],
                    const_shift=fire.const_shift[slot, : 3 * n],
                    cell=fire.cell[slot],
                )
                if code in (3, 4):
                    values.update(
                        energy=fire.last_energy[slot],
                        forces=masks["raw"][slot, :n],
                        stress=fire.last_stress[slot],
                    )
                if code == 4:
                    values["projected_forces"] = masks["projected"][slot, :n]
                evidence, nonfinite = {}, {}
                for key, value in values.items():
                    evidence[key], bad = _json_tensor(value)
                    if bad:
                        nonfinite[key] = bad
                packet = dict(
                    id=i,
                    trial_number=number,
                    error=error,
                    local_steps=steps,
                    diagnostics=dict(
                        phase=phase, check_index=steps, values=evidence, nonfinite=nonfinite
                    ),
                )
                self.backend.metrics["failed_members"].append(dict(id=i, atoms=n, error=error))
                failures.append((i, packet))
                dm["exits"]["numerical_trial_failed"] += 1
