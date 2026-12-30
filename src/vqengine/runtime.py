"""Small helpers that each part of the engine uses: the clock, the compile step, the compile counters, and statistics of times."""
import copy
import time

import torch


def now_ms():
    return time.monotonic() * 1000


def stats(ms: list) -> dict:
    if not ms:
        return {"n": 0}
    xs = sorted(ms)
    q = lambda p: round(xs[min(len(xs) - 1, int(p * len(xs)))], 2)
    return {"n": len(xs), "p50": q(0.50), "p95": q(0.95), "p99": q(0.99), "p999": q(0.999), "max": round(xs[-1], 2),
            "mean": round(sum(xs) / len(xs), 2)}


def compile_counters() -> dict:
    """The compile counters of PyTorch: compiled frames, graphs, and graph breaks. After the warm-up, a new one is an error."""
    try:
        import torch._dynamo.utils as u
        return {"frames": int(u.counters["frames"]["total"]), "graphs": int(u.counters["stats"]["unique_graphs"]),
                "graph_breaks": int(sum(u.counters["graph_break"].values()))}
    except Exception as e:                      # the counters are not a public interface
        return {"error": f"{type(e).__name__}: {e}"}


def new_compiles(before: dict, after: dict) -> dict:
    if "error" in before or "error" in after:
        return {"error": before.get("error") or after.get("error")}
    return {k: after[k] - before[k] for k in before}


def device_used_mib(device) -> int:
    """The memory in use on the GPU, by each program. It needs no `nvidia-smi`, which some systems do not install."""
    free, total = torch.cuda.mem_get_info(device)
    return round((total - free) / 2**20)


def compiled(mode, module):
    torch._dynamo.config.recompile_limit = 64        # each module object of one class counts as a recompile of the same code
    return torch.compile(module, mode=mode, fullgraph=True) if mode != "none" else module


def step_begin(mode, device):
    if device.type == "cuda" and mode == "reduce-overhead":
        torch.compiler.cudagraph_mark_step_begin()


def graph_counters(device=None):
    """The compile counters, and the CUDA graphs: each recording, each call that did not use a recorded graph, and the number of
    different programs with a recording. One program has a recording for each program that can run before it."""
    out = compile_counters()
    if device is None or device.type != "cuda" or "error" in out:
        return out
    try:
        from torch._dynamo.utils import counters
        from torch._inductor.cudagraph_trees import get_manager
        m = get_manager(device.index or 0, create_if_none_exists=False)
        out["graph_recordings"] = 0 if m is None else next(copy.copy(m.graph_counter))
        out["calls_without_a_graph"] = int(counters["inductor"]["cudagraph_skips"])
        found, look = set(), [n for nodes in (m.roots.values() if m else ()) for n in nodes]
        while look:
            node = look.pop()
            found.add(node.wrapped_function.id)
            look += [n for nodes in node.children.values() for n in nodes]
        out["programs_recorded"] = len(found)
    except Exception as e:                                    # these counters are not a public interface
        return {"error": f"{type(e).__name__}: {e}"}
    return out
