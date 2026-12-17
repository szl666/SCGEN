"""Persistent CPU-only actors with ordered, batched pipe communication.

Only newly proposed geometries and feedback cross the process boundary each
round. No CUDA objects or models belong in an actor specification.
"""

import importlib
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path


def _resolve(value):
    if not isinstance(value, str):
        return value
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)


def _serve(connection, native_math, log_path, actor_overrides=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = "1"
    from contextlib import ExitStack, redirect_stderr, redirect_stdout

    from .tpe_math import tpe_math_context

    with ExitStack() as stack:
        if log_path:
            stream = stack.enter_context(open(log_path, "a", buffering=1))
            stack.enter_context(redirect_stdout(stream))
            stack.enter_context(redirect_stderr(stream))
        metadata = stack.enter_context(tpe_math_context(native_math))
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        connection.send(dict(ready=True, pid=os.getpid(), math=metadata))
        actors = {}
        while True:
            try:
                operation, argument, items = connection.recv()
            except EOFError:
                break
            if operation == "close":
                break
            start = time.perf_counter()
            try:
                if operation == "reset":
                    factory = _resolve(
                        actor_overrides.get(argument, argument)
                        if actor_overrides and isinstance(argument, str)
                        else argument
                    )
                    actors = {index: factory(value) for index, value in items}
                    values = {index: None for index, _ in items}
                elif operation == "map":
                    function = _resolve(argument)
                    values = {index: function(value) for index, value in items}
                elif operation == "call":
                    values = {index: getattr(actors[index], argument)(value) for index, value in items}
                else:
                    raise ValueError(f"Unknown worker operation {operation}")
                connection.send(dict(values=values, seconds=time.perf_counter() - start))
            except Exception as exc:
                connection.send(
                    dict(
                        error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(),
                        seconds=time.perf_counter() - start,
                    )
                )
    connection.close()


class ActorPool:
    """One fixed CPU process per shard; states persist across phase barriers.

    ``map(function, [(id, value), ...])`` and ``call(method, ...)`` return an
    insertion-ordered dict matching request order, independent of completion
    order. ``reset`` replaces actor instances without replacing processes.
    """

    def __init__(self, workers, *, native_math=False, log_dir=None, actor_overrides=None):
        if workers < 1:
            raise ValueError("Positive worker count required")
        self.workers, self.closed = workers, False
        self.processes, self.connections = [], []
        self.metrics = dict(
            startup_seconds=0.0, wall_seconds=0.0, worker_seconds=0.0, calls=0, workers=workers, math=[]
        )
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        context = mp.get_context("spawn")
        start = time.perf_counter()
        try:
            for index in range(workers):
                parent, child = context.Pipe()
                log = str(Path(log_dir) / f"worker-{index:02d}.log") if log_dir else None
                process = context.Process(target=_serve, args=(child, native_math, log, actor_overrides))
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            for index in range(workers):
                self.metrics["math"].append(self._receive(index)["math"])
        except BaseException:
            self.close()
            raise
        self.metrics["startup_seconds"] = time.perf_counter() - start

    def _receive(self, index):
        pipe, process = self.connections[index], self.processes[index]
        while not pipe.poll(0.25):
            if not process.is_alive():
                raise RuntimeError(f"CPU worker {index} exited with code {process.exitcode}")
        try:
            return pipe.recv()
        except EOFError as exc:
            raise RuntimeError(f"CPU worker {index} closed its pipe") from exc

    def _request(self, operation, argument, items):
        if self.closed:
            raise RuntimeError("Actor pool is closed")
        items = list(items)
        if len({i for i, _ in items}) != len(items):
            raise ValueError("Unique actor indices required per request")
        if not items and operation != "reset":
            return {}
        shards = [[] for _ in self.processes]
        for index, value in items:
            shards[index % self.workers].append((index, value))
        start = time.perf_counter()
        active = [i for i, s in enumerate(shards) if s or operation == "reset"]
        for i in active:
            self.connections[i].send((operation, argument, shards[i]))
        values, errors = {}, []
        for i in active:
            response = self._receive(i)
            self.metrics["worker_seconds"] += response["seconds"]
            if "error" in response:
                errors.append(f"worker {i}: {response['error']}\n{response['traceback']}")
            else:
                values.update(response["values"])
        self.metrics["calls"] += 1
        self.metrics["wall_seconds"] += time.perf_counter() - start
        if errors:
            raise RuntimeError("\n".join(errors))
        if set(values) != {i for i, _ in items}:
            raise RuntimeError("Worker response cardinality/identity mismatch")
        return {i: values[i] for i, _ in items}

    def reset(self, factory, specifications):
        return self._request("reset", factory, specifications.items())

    def call(self, method, items):
        return self._request("call", method, items)

    def map(self, function, items):
        return self._request("map", function, items)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for pipe, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    pipe.send(("close", None, []))
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()  # Only this pool's child, on failed shutdown.
                process.join(timeout=5)
        for pipe in self.connections:
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
