"""One event loop's quota admission ledger; no platform or worker
dependencies."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import floor, isfinite
from typing import cast


@dataclass(frozen=True)
class QuotaSnapshot:
    at: float
    free: tuple[float, float, float]  # CPU cores, GiB, sandbox count.
    hbox: bool = False


class QuotaUnavailable(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(eq=False)
class Ticket:
    started: float
    ended: float | None = None


class AdaptiveConcurrencyGate:
    def __init__(
        self,
        maximum: int,
        cost: tuple[float, float, int] | None,
        probe: Callable[[], Awaitable[QuotaSnapshot]] | None,
        *,
        mono: Callable[[], float] = time.monotonic,
        utc: Callable[[], float] = time.time,
        unseen_ttl_s: float = 180.0,
        context: dict | None = None,
    ):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("maximum must be a positive integer")
        if probe is not None and (cost is None or len(cost) != 3 or any(not isfinite(v) or v <= 0 for v in cost)):
            raise ValueError("quota admission requires three positive finite costs")
        self.max, self.cost, self.probe = maximum, cost, probe
        self.mono, self.utc, self.unseen_ttl_s = mono, utc, unseen_ttl_s
        self.context = dict(context or {})
        self.logger = logging.getLogger(__name__)
        self.limit, self.n, self.waiters = (0 if probe else 1), 0, 0
        self.credit: int | None
        self.mode, self.credit = ("cold", 0) if probe else ("passive", None)
        self.next_tick = self.cool_until = 0.0
        self.last_stamp: float | None = None
        self.last_raw: int | None = None
        self.last_k: int | None = None
        self.last_free: tuple[float, float, float] | None = None
        self.observed_zero = False
        self.unseen: set[Ticket] = set()
        self.polling = self.success = False
        self.alarm = None
        self.changed = asyncio.Event()
        self.health = None
        self.rate_limited_count = 0
        self.ssthresh: int | None = None  # 429 减半后的线性恢复阈值；None 表示尚未拥塞。

    def pulse(self):
        old, self.changed = self.changed, asyncio.Event()
        old.set()

    def tick_due(self):
        self.alarm = None
        self.pulse()

    def control(self, mode, limit, reason):
        if self.mono() < self.cool_until:
            limit = min(limit, self.limit)
        health = "ok" if reason in {"fresh", "same_snapshot", "no_reader", "create_429"} else reason
        if (mode, limit, health) != (self.mode, self.limit, self.health) or reason == "create_429":
            event = {
                **self.context,
                "event": "adaptive_sandbox_admission",
                "old_mode": self.mode,
                "mode": mode,
                "reason": reason,
                "old_limit": self.limit,
                "limit": limit,
                "in_flight": self.n,
                "waiters": self.waiters,
                "free": self.last_free,
                "cost": self.cost,
                "credit": self.credit,
                "unseen": len(self.unseen),
                "snapshot_at": self.last_stamp,
                "age_s": None if self.last_stamp is None else self.utc() - self.last_stamp,
                "cooldown_s": max(0, self.cool_until - self.mono()),
                "rate_limited_count": self.rate_limited_count,
            }
            self.logger.info(f"sandbox admission {self.mode} -> {mode} {json.dumps(event, sort_keys=True)}")
        self.mode, self.limit, self.health = mode, limit, health

    def fresh(self, snapshot: QuotaSnapshot):
        if self.last_stamp is not None and snapshot.at < self.last_stamp:
            raise QuotaUnavailable("out_of_order")
        if snapshot.at == self.last_stamp:
            self.control("quota", self.limit, "same_snapshot")
            return
        # 只有构造时已验证成本的探测器才会交付水位。
        cost = cast(tuple[float, float, int], self.cost)
        raw = min(floor(f / d) for f, d in zip(snapshot.free, cost))
        k = min(raw, self.last_raw or 0) if snapshot.hbox else raw
        if raw == 0 or k > 0:
            self.observed_zero = raw == 0
        cut = snapshot.at - 2
        # 新合法水位才清除过老预留：平台可能已计账，但外部释放掩盖了余量下降。
        self.unseen = {
            t for t in self.unseen if (t.ended is None or t.ended > cut) and t.started > cut - self.unseen_ttl_s
        }
        eligible = sorted((t for t in self.unseen if t.started <= cut), key=lambda t: t.started)
        # 合法水位同时记录 raw 与 k，比较时使用同一份水位。
        fall = max(0, cast(int, self.last_k) - raw) if self.last_raw is not None else 0
        self.unseen.difference_update(eligible[:fall])
        self.last_stamp, self.last_raw, self.last_k = snapshot.at, raw, k
        self.last_free = snapshot.free
        usable = max(1, k * 9 // 10) if k else 0
        spare = usable - len(self.unseen)
        self.credit = max(0, spare)
        # 冷启动倍增爬坡：首步 32，随后逐轮翻倍（0->32->64->128->160 仅 4 个 20s tick）；
        # 429 减半后改回线性 +8，避免冷却结束一跳翻倍造成锯齿振荡。
        step = max(32, self.limit) if self.ssthresh is None or self.limit < self.ssthresh else 8
        self.control("quota", max(0, min(self.max, self.n + spare, self.limit + step)), "fresh")

    def passive(self, ceiling, reason):
        first = self.mode != "passive"
        base = 1 if first else self.limit + int(self.success and self.mono() >= self.cool_until)
        self.credit = None
        self.control("passive", min(self.max, ceiling, max(1, base)), reason)

    async def refresh(self):
        if self.probe is None:
            self.passive(self.max, "no_reader")
            return
        try:
            self.fresh(await self.probe())
        except QuotaUnavailable as exc:
            # 坏快照不能认领活票，也不能解除已确认的零容量。
            self.unseen = {t for t in self.unseen if t.ended is None or t.ended > self.utc() - 92}
            self.last_raw = None
            recent = self.last_stamp is not None and self.utc() - self.last_stamp <= 90
            if self.observed_zero or recent:
                self.credit = (self.credit or 0) if recent else 0
                self.control("hold", self.limit if self.credit else min(self.limit, self.n), exc.reason)
            else:
                self.passive(4, exc.reason)

    @asynccontextmanager
    async def acquire(self):
        self.waiters += 1
        try:
            while True:
                if not self.polling and self.mono() >= self.next_tick:
                    self.polling, self.next_tick = True, self.mono() + 20
                    try:
                        await self.refresh()
                        self.success = False
                    finally:
                        self.polling = False
                        self.pulse()
                    continue
                credit_ok = self.credit is None or (
                    self.credit > 0 and self.last_stamp is not None and self.utc() - self.last_stamp <= 90
                )
                if not self.polling and self.mono() >= self.cool_until and self.n < self.limit and credit_ok:
                    ticket = Ticket(started=self.utc())
                    if self.probe is not None:
                        self.unseen.add(ticket)
                    if self.credit is not None:
                        self.credit -= 1
                    self.n += 1  # 检查与扣票之间不 await，全部样本共享这一笔本地额度。
                    break
                if not self.polling and self.alarm is None:
                    wake_at = min(self.next_tick, self.cool_until) if self.mono() < self.cool_until else self.next_tick
                    self.alarm = asyncio.get_running_loop().call_later(max(0, wake_at - self.mono()), self.tick_due)
                await self.changed.wait()
        finally:
            self.waiters -= 1
            if not self.waiters and self.alarm is not None:
                self.alarm.cancel()
                self.alarm = None
        try:
            yield
        finally:
            ticket.ended = self.utc()
            self.n -= 1
            self.pulse()

    def on_rate_limited(self):
        first = self.mono() >= self.cool_until
        self.cool_until, self.success = self.mono() + 40, False
        self.rate_limited_count += 1
        if first:
            self.ssthresh = max(1, self.limit // 2)
            self.control(self.mode, max(1, self.limit // 2) if self.limit else 0, "create_429")
        self.pulse()

    def on_success(self):
        if self.mono() >= self.cool_until:
            self.success = True
