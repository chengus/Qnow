"""Optional MLX CPU-stream routing for sequential target forwards."""
from __future__ import annotations

from functools import cache
from pathlib import Path
import subprocess
import sysconfig

import numpy as np


@cache
def load_extension():
    import mlx.core as mx
    from qnow.native import _ensure_built

    root = Path(__file__).resolve().parent
    mlx = Path(mx.__file__).parent
    native = _ensure_built()
    if native is None:
        raise RuntimeError("Graph routing requires the native slot bank")
    src = root / "csrc"
    output = root / ("_route" + sysconfig.get_config_var("EXT_SUFFIX"))
    sources = [src / "route.cpp", src / "route_bindings.cpp"]
    deps = [*sources, src / "route.h", native, Path(mx.__file__)]
    if not output.exists() or any(p.stat().st_mtime > output.stat().st_mtime for p in deps):
        try:
            import nanobind
        except ImportError as exc:
            raise RuntimeError("Run uv sync to install nanobind") from exc
        nb = Path(nanobind.__file__).parent
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-bundle", "-undefined", "dynamic_lookup",
            "-fvisibility=hidden", "-DNDEBUG", "-DNB_DOMAIN=mlx", "-I" + sysconfig.get_path("include"),
            "-I" + str(nb / "include"), "-I" + str(nb / "ext/robin_map/include"),
            "-I" + str(mlx / "include"), *sources, nb / "src/nb_combined.cpp",
            native, "-L" + str(mlx / "lib"), "-lmlx", "-Wl,-rpath," + str(mlx / "lib"),
            "-o", output,
        ], check=True)
    from qnow import _route
    return _route


class GraphRoutes:
    """Transfer ownership of eligible layers to native code for one decode."""
    def __init__(self, cache_bank, runtime, max_routes):
        self.cache = cache_bank
        self.runtime = runtime
        self.states = {}
        store = cache_bank.store
        if (runtime is None or cache_bank.policy_name != "learned"
                or store.num_experts_per_layer != 256 or store._native is None):
            raise ValueError("Graph routing requires native Qwen4 learned eviction")
        self.ext = load_extension()
        for key, cap in cache_bank.capacities.items():
            # Chunked prefill/verify must finish a gather before reusing its slots.
            if not key.isdigit() or cap < max_routes:
                continue
            bank = cache_bank.get_bank(key)
            if bank._mtl_base_ptrs is None or sum(bank._mtl_tensor_bytes) != store.expert_bytes:
                continue
            pol = cache_bank._policies[key]
            r = self.ext.create()
            r.pool, r.fd, r.bytes = store._native_pool, store._fds[key], store.expert_bytes
            r.bases, r.sizes = list(bank._mtl_base_ptrs), list(bank._mtl_tensor_bytes)
            r.slots = [bank.eid_to_slot.get(i, -1) for i in range(256)]
            r.free_slots = bank.free_slots
            r.scores, r.last = pol._scores.tolist(), pol._last_t.tolist()
            r.clock, r.decay, r.weight = pol._clock, pol.decay_lambda, pol.w_ctx
            if pol._p_ctx is not None:
                r.context = pol._p_ctx.tolist()
            r.since, r.interval = runtime._calls_since_eval[int(key)], runtime.refresh_interval
            self.states[key] = r
        if self.states:
            print(f"[Qnow] Graph routing enabled for {len(self.states)} target layers")

    def resolve(self, key, indices):
        import mlx.core as mx
        r = self.states[key]
        inputs = [mx.contiguous(indices.astype(mx.uint32))]
        # The previous target forward has completed. Predict only if the next
        # eviction would refresh context. The worker commits it only on eviction.
        if r.since + 1 >= r.interval:
            probs = self.runtime.score_graph(int(key))
            if probs is not None:
                inputs.append(mx.contiguous(probs.astype(mx.float32)))
        return self.ext.resolve(r, inputs)

    def check(self):
        for key, r in self.states.items():
            if r.error:
                raise OSError(-r.error, f"Graph routing failed at layer {key}")

    def finish(self):
        stats = self.cache.stats
        for key, r in self.states.items():
            bank, pol = self.cache.get_bank(key), self.cache._policies[key]
            bank.clear()
            pol.clear()
            if r.error:
                continue
            bank.free_slots = r.free_slots
            for eid, slot in enumerate(r.slots):
                if slot >= 0:
                    bank.eid_to_slot[eid] = slot
                    bank.slot_to_eid[slot] = eid
                    pol._resident[eid] = True
            pol._scores[:], pol._last_t[:], pol._clock = r.scores, r.last, r.clock
            if r.context:
                pol.set_context_scores(np.asarray(r.context))
            stats.hits += r.hits
            stats.misses += r.misses
            stats.per_layer_hits[key] = r.hits
            stats.per_layer_misses[key] = r.misses
            stats.pread_calls += r.misses
            stats.bytes_read += r.misses * r.bytes
            stats.pread_seconds += r.seconds
