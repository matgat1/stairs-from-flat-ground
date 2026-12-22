"""Capture a training update or a simulation step as a CUDA graph, and replay it afterwards."""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from stairs_from_flat_ground.sim.simulator import Simulator

WARMUP_CALLS = 3
"""Eager calls before a capture (CUDA graphs need the memory allocations of a warm run)."""


class GraphedStep:
    """A simulation step (torch and Warp work): eager for the first WARMUP_CALLS calls, then captured and replayed.

    ``step`` must return a dict of tensors; replays return clones of them (the graph overwrites its outputs)."""

    def __init__(
        self,
        simulator: Simulator,
        step: Callable[[], dict[str, torch.Tensor]],
        name: str,
        log=print,
    ):
        """``name``: of the step, for the log."""
        self.simulator = simulator
        self.step = step
        self.name = name
        self.log = log
        self.calls = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: dict[str, torch.Tensor] = {}
        self.captured: dict = {}
        """Keeps the Warp graph alive: it holds the captured kernels' modules."""

    def __call__(self) -> dict[str, torch.Tensor]:
        self.calls += 1
        if self.calls <= WARMUP_CALLS:
            return self.step()
        if self.graph is None:
            torch.cuda.synchronize()
            start = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with self.simulator.graph_capture(self.graph) as self.captured:
                self.outputs = self.step()
            torch.cuda.synchronize()
            self.log(f"{self.name}: captured one step in {time.time() - start:.1f} s")
        self.graph.replay()
        return {name: output.clone() for name, output in self.outputs.items()}


class GraphedUpdate:
    """Runs ``update`` eagerly until ``ready()``; then eagerly on a side stream for WARMUP_CALLS
    calls, captures it on the next call and replays the graph from then on.

    ``update`` must return a dict of tensors (named logs); replays return clones of them (the graph overwrites its
    outputs)."""

    def __init__(
        self,
        update: Callable[[], dict[str, torch.Tensor]],
        ready: Callable[[], bool],
        log=print,
    ):
        self.update = update
        self.ready = ready
        self.log = log
        self.calls = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: dict[str, torch.Tensor] | None = None

    def __call__(self) -> dict[str, torch.Tensor]:
        if self.graph is None and not self.ready():
            return self.update()
        self.calls += 1
        if self.calls <= WARMUP_CALLS:
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                outputs = self.update()
            torch.cuda.current_stream().wait_stream(side_stream)
            # The caching allocator keeps the freed blocks of this stream for it alone: give them back, or each
            # warm-up holds its own copy of the update's memory (3 x ~7 GB for the policy update with a height scan)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return outputs
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # give back the eager phase's cached blocks before the graph takes its own pool
            start = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self.update()
            torch.cuda.synchronize()
            reserved = torch.cuda.memory_reserved() / 2**30
            self.log(f"cuda graph: captured {self.update.__name__} in {time.time() - start:.1f} s, {reserved:.1f} GB")
        self.graph.replay()
        return {name: output.clone() for name, output in self.outputs.items()}
