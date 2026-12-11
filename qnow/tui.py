"""Live telemetry and terminal dashboard for a single inline inference request."""

from __future__ import annotations

import curses
from dataclasses import dataclass
import json
import math
from threading import Lock
import textwrap
import time
from typing import TYPE_CHECKING, Any, Collection, Iterator, TextIO

if TYPE_CHECKING:
    from qnow.cache import ExpertSlotBank
    from qnow.prefetcher import AsyncExpertPrefetcher


MIB = 1024**2
GIB = 1024**3


@dataclass(frozen=True)
class LayerView:
    key: str
    resident: int
    capacity: int
    hits: int
    misses: int
    last_lookup: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Frame:
    phase: str
    elapsed: float
    prefill_seconds: float
    tokens: int
    tok_s: float
    cache_hits: int
    demand_misses: int
    claimed: int
    demand_mib: float
    demand_ms: float
    prefetch: dict[str, int | float] | None
    mtp: dict[str, int] | None
    active_gib: float
    peak_gib: float
    layers: tuple[LayerView, ...]


class LiveStats:
    """Collect worker telemetry for terminal snapshots and optional JSONL recording."""

    refresh_seconds = 0.125

    def __init__(
        self,
        slot_bank: ExpertSlotBank,
        prefetcher: AsyncExpertPrefetcher | None,
        prompt_tokens: int,
        max_tokens: int,
        budget_gib: float,
        *,
        dashboard: bool = True,
        trace: TextIO | None = None,
    ) -> None:
        self.slot_bank = slot_bank
        self.prefetcher = prefetcher
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.budget_gib = budget_gib
        self.dashboard = dashboard
        self.trace = trace
        self.num_experts = slot_bank.store.num_experts_per_layer
        self.phase = "Prefill"
        self.phase_start = 0.0
        self.prefill_seconds = 0.0
        self.tokens = 0
        self.mtp_enabled = False
        self.drafts = 0
        self.accepted = 0
        self.claimed = 0
        self.lookups: dict[str, tuple[tuple[int, ...], ...]] = {}
        self.next_sample = 0.0
        self._lock = Lock()
        self._frame: Frame | None = None
        self.forward_id = 0
        self._record(
            "run", version=1, prompt_tokens=prompt_tokens, max_tokens=max_tokens,
            budget_gib=budget_gib, policy=slot_bank.policy_name,
            num_experts=self.num_experts, layer_capacities=slot_bank.capacities,
        )

    def start_phase(self, phase: str, started_at: float) -> None:
        self.phase = phase
        self.phase_start = started_at
        self.claimed = 0
        self.lookups.clear()
        self._sample(force=True)
        if self.trace is not None:
            self._record_frame("phase_start", layers=self.slot_bank.capacities)

    def record_forward(self, kind: str, input_ids: list[int], input_start: int) -> int:
        self.forward_id += 1
        self._record(
            "forward", kind=kind, forward_id=self.forward_id, input_ids=input_ids,
            input_start=input_start, phase=self.phase,
        )
        return self.forward_id

    def record_lookup(
        self, layer: str, hits: list[int], prefetched: Collection[int], misses: list[int]
    ) -> None:
        self.claimed += len(prefetched)
        self.lookups[layer] = (
            tuple(hits),
            tuple(prefetched),
            tuple(eid for eid in misses if eid not in prefetched) if prefetched else tuple(misses),
        )
        self._sample()

    def record_layer(self, layer: str, expert_ids: list[int], experts_per_token: int) -> None:
        # Cache outcomes apply to the union of IDs in this layer call. Keep the
        # router's input rows so each position can be matched to those outcomes.
        self._record_frame(
            "layer", layers=(layer,), forward_id=self.forward_id,
            expert_ids_by_input=[
                expert_ids[start : start + experts_per_token]
                for start in range(0, len(expert_ids), experts_per_token)
            ],
        )

    def record_token(
        self, count: int, accepted: int, drafts: int, token_id: int, text: str, forward_id: int,
    ) -> None:
        self.tokens = count
        self.accepted = accepted
        self.drafts = drafts
        self._sample()
        if self.trace is not None:
            self._record_frame("token", token_id=token_id, text=text, forward_id=forward_id)

    def finish_prefill(self, elapsed: float) -> None:
        self.prefill_seconds = elapsed
        if self.trace is not None:
            self._record_frame("phase_end", elapsed=elapsed)

    def finish(self, decode_seconds: float, accepted: int, drafts: int) -> None:
        self.accepted = accepted
        self.drafts = drafts
        self._sample(force=True, elapsed=decode_seconds)
        if self.trace is not None:
            self._record_frame("phase_end", elapsed=decode_seconds)

    def record_result(self, event: dict[str, Any]) -> None:
        if self.trace is not None:
            self._record("result", result=event)
            self.trace.flush()

    def _record(self, event: str, **fields: Any) -> None:
        if self.trace is not None:
            self.trace.write(json.dumps({"event": event, **fields}, separators=(",", ":")) + "\n")

    def _record_frame(
        self, event: str, *, layers: Collection[str] = (), elapsed: float | None = None, **fields: Any,
    ) -> None:
        now = time.perf_counter()
        if elapsed is None:
            elapsed = now - self.phase_start
        frame = self._make_frame(self.phase, elapsed, layers)
        snapshot = {**vars(frame), "layers": [vars(layer) for layer in frame.layers]}
        self._record(event, **snapshot, **fields)

    def _sample(self, *, force: bool = False, elapsed: float | None = None) -> None:
        if not self.dashboard:
            return
        now = time.perf_counter()
        if not force and now < self.next_sample:
            return
        self.next_sample = now + self.refresh_seconds

        phase = self.phase if elapsed is None else "Complete"
        if elapsed is None:
            elapsed = now - self.phase_start
        frame = self._make_frame(phase, elapsed, self.slot_bank.capacities)
        with self._lock:
            self._frame = frame

    def _make_frame(self, phase: str, elapsed: float, layers: Collection[str]) -> Frame:
        import mlx.core as mx

        bank = self.slot_bank
        stats = bank.stats
        prefetch = None
        if self.prefetcher is not None:
            p = self.prefetcher.stats
            prefetch = {
                "wait_ms": p.wait_seconds * 1000, "mib": p.bytes_prefetched / MIB,
                "useful": p.useful, "wasted": p.wasted, "cancelled": p.cancelled,
            }
        return Frame(
            phase=phase,
            elapsed=elapsed,
            prefill_seconds=self.prefill_seconds,
            tokens=self.tokens,
            tok_s=max(0, self.tokens - 1) / elapsed if elapsed > 0 else 0.0,
            cache_hits=stats.hits - self.claimed,
            demand_misses=stats.misses,
            claimed=self.claimed,
            demand_mib=stats.bytes_read / MIB,
            demand_ms=stats.pread_seconds * 1000,
            prefetch=prefetch,
            mtp={"accepted": self.accepted, "drafted": self.drafts} if self.mtp_enabled else None,
            active_gib=mx.get_active_memory() / GIB,
            peak_gib=mx.get_peak_memory() / GIB,
            layers=tuple(
                LayerView(
                    key, bank.get_bank(key).resident_count, bank.capacities[key],
                    stats.per_layer_hits.get(key, 0), stats.per_layer_misses.get(key, 0),
                    self.lookups.get(key, ()),
                )
                for key in layers
            ),
        )

    def snapshot(self) -> Frame | None:
        with self._lock:
            return self._frame


class Dashboard:
    def __init__(self, screen: curses.window, live: LiveStats) -> None:
        self.screen = screen
        self.live = live
        self.selected = 0
        self.first_row = 0
        self.output = ""
        self.complete = False

    def draw(self) -> None:
        scr = self.screen
        height, width = scr.getmaxyx()
        scr.erase()

        def line(row: int, value: str, attr: int = 0) -> None:
            if row < height:
                # Wide characters can use the last cell even after slicing by code point.
                try:
                    scr.addnstr(row, 0, value, width - 1, attr)
                except curses.error:
                    pass

        frame = self.live.snapshot()
        if height < 24 or width < 68:
            line(0, "Qnow · Resize to at least 68 columns × 24 rows")
        elif frame is None:
            line(0, "Qnow · Starting inference", curses.A_BOLD)
        else:
            title = f"Qnow   /   {frame.phase}     {self.live.slot_bank.policy_name} · {self.live.budget_gib:g} GiB budget"
            line(0, title, curses.A_BOLD)
            if frame.phase == "Prefill":
                progress = f"Prefill   {self.live.prompt_tokens:,} prompt tokens · {frame.elapsed:.1f}s"
            else:
                prefill_rate = self.live.prompt_tokens / frame.prefill_seconds if frame.prefill_seconds else 0
                progress = (
                    f"Decode   {frame.tokens:,}/{self.live.max_tokens:,} tokens · {frame.tok_s:.2f} tok/s"
                    f"   |   Prefill {prefill_rate:.1f} tok/s"
                )
            line(1, progress)
            hits = frame.cache_hits + frame.claimed
            total = hits + frame.demand_misses
            rate = f"{hits / total:.1%} served" if total else "—"
            cache = (
                f"{frame.cache_hits:,} resident · {frame.claimed:,} claimed · "
                f"{frame.demand_misses:,} demand · {rate}"
            )
            line(2, f"Cache     {cache}")
            mtp = "off"
            if frame.mtp is not None:
                accepted, drafted = frame.mtp["accepted"], frame.mtp["drafted"]
                mtp = f"{accepted}/{drafted} accepted"
                if drafted:
                    mtp += f" ({accepted / drafted:.0%})"
            prefetch = "off"
            if frame.prefetch is not None:
                p = frame.prefetch
                prefetch = (
                    f"{p['wait_ms']:,.0f} ms wait · {p['mib']:,.1f} MiB · "
                    f"{p['useful']:,} used · {p['wasted']:,} wasted · {p['cancelled']:,} cancelled"
                )
            line(3, f"SSD       {frame.demand_mib:,.1f} MiB demand · {frame.demand_ms:,.0f} ms read   |   MTP {mtp}")
            line(4, f"Prefetch  {prefetch}")
            line(5, f"MLX RAM   {frame.active_gib:.2f} GiB active · {frame.peak_gib:.2f} GiB peak")

            line(7, "Layer     Slots used    Served    Experts (hit / prefetch / miss)", curses.A_BOLD)
            experts_per_line = min(64, width - 10)
            map_rows = math.ceil(self.live.num_experts / experts_per_line)
            visible = min(len(frame.layers), max(1, min(height // 3, height - map_rows - 13)))
            self.first_row = max(0, min(self.first_row, self.selected, len(frame.layers) - visible))
            self.first_row = max(self.first_row, self.selected - visible + 1)
            for index, layer in enumerate(frame.layers[self.first_row : self.first_row + visible], self.first_row):
                lookups = layer.hits + layer.misses
                served = f"{layer.hits / lookups:.1%}" if lookups else "—"
                latest = " / ".join(str(len(ids)) for ids in layer.last_lookup) or "—"
                slots = f"{layer.resident}/{layer.capacity}"
                line(
                    8 + index - self.first_row,
                    f"{layer.key:<10}{slots:<14}{served:<10}{latest}",
                    curses.A_REVERSE if index == self.selected else 0,
                )

            layer = frame.layers[self.selected]
            row = 8 + visible
            line(row, f"Layer {layer.key}   Expert IDs   H resident · P prefetch · M demand · . idle", curses.A_BOLD)
            markers = ["."] * self.live.num_experts
            for marker, ids in zip("HPM", layer.last_lookup):
                for expert_id in ids:
                    markers[expert_id] = marker
            for start in range(0, self.live.num_experts, experts_per_line):
                row += 1
                stop = min(start + experts_per_line, self.live.num_experts)
                line(row, f"{start:03d}–{stop - 1:03d}  " + "".join(markers[start:stop]))

            line(row + 1, "Generated text", curses.A_BOLD)
            available = height - row - 3
            if available > 0:
                output = [
                    part
                    for value in self.output.split("\n")
                    for part in textwrap.wrap(value, width - 2) or [""]
                ]
                for i, value in enumerate(output[-available:]):
                    line(row + 2 + i, value)

        hint = "↑/↓ layer   PgUp/PgDn jump   q close" if self.complete else "↑/↓ layer   PgUp/PgDn jump   q stop"
        line(height - 1, hint, curses.A_DIM)
        scr.refresh()

    def handle_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q")) or (self.complete and key in (10, 13, curses.KEY_ENTER)):
            return False
        movement = {
            curses.KEY_UP: -1, curses.KEY_DOWN: 1,
            curses.KEY_PPAGE: -10, curses.KEY_NPAGE: 10,
        }
        self.selected = min(
            len(self.live.slot_bank.capacities) - 1,
            max(0, self.selected + movement.get(key, 0)),
        )
        return True


def run_dashboard(live: LiveStats, stream: Iterator[dict[str, Any]], *, starts_in_think: bool) -> None:
    def show(screen: curses.window) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        screen.nodelay(True)
        dashboard = Dashboard(screen, live)
        if starts_in_think:
            dashboard.output = "<think>\n"
        dashboard.draw()
        next_draw = 0.0
        for event in stream:
            if not dashboard.handle_key(screen.getch()):
                return
            if event["type"] == "token":
                visible = "".join(c for c in event["text"] if c.isprintable() or c in "\n\t")
                dashboard.output = (dashboard.output + visible)[-4096:]
            elif event["type"] == "done":
                dashboard.complete = True
                break
            now = time.perf_counter()
            if now >= next_draw:
                dashboard.draw()
                next_draw = now + live.refresh_seconds

        screen.nodelay(False)
        while True:
            dashboard.draw()
            if not dashboard.handle_key(screen.getch()):
                break

    curses.wrapper(show)
