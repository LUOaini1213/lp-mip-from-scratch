# -*- coding: utf-8 -*-
"""班车调度：最少用多少辆车跑完一张时刻表？

这不是随便挑的教科书题。上一个仓（campus-bus-routing）里车队规模是用
`ceil((环线时间 + 折返) / 发车间隔)` 这个**天花板函数**估的——那只在"所有班次
同构、首末站相同"时才对。真实时刻表里班次起讫点不同、接续要留时间，
最小车队数是一个**最小路径覆盖**问题，得建模求解。

两种建模，答案相同、难度天差地别：

`model_assignment`（好）
    x[i][j] = 1 表示车跑完班次 i 之后接着跑班次 j。这是二分图上的**指派/流**问题，
    约束矩阵**全幺模**，所以**线性松弛的最优解天然是整数**——分支定界一个节点都不用分。
    车辆数 = 班次数 − 接续数，最大化接续即可。

`model_by_vehicle`（坏）
    给车编号：一组 0/1 变量表示每辆车用没用，另一组表示每个班次派给哪辆车，时间冲突的
    两个班次不能派给同一辆。同一个最优值，但线性松弛可以把每个班次平摊到几辆车上，
    下界只有 1，分支定界要多探一个数量级的节点（bench 里 1 对 21–31）。

**这是"写法比求解器开关重要"最干净的一个例子**：`bench/bench_all.py` 的 `bench_formulations()`
量的是默认设置；分支规则、搜索顺序、开不开割的八种设置由 `tests/test_all.py` 逐个跑，都在
21–31 个节点之间（开割的四种和不开完全一样，因为根节点试的 Gomory 割没有一条能抬高这个界）。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpmip.model import Model                                    # noqa: E402


@dataclass(frozen=True)
class Trip:
    tid: int
    start: float          # 发车时刻（分）
    end: float            # 到站时刻（分）
    frm: str
    to: str


def can_follow(a: Trip, b: Trip, layover_min: float = 5.0,
               deadhead: dict | None = None) -> bool:
    """跑完 a 的车能不能接着跑 b：要够时间，含空驶与折返。"""
    dh = 0.0 if deadhead is None else deadhead.get((a.to, b.frm), 0.0)
    return a.end + layover_min + dh <= b.start + 1e-9


def instance(n_trips: int = 12, seed: int = 1) -> list[Trip]:
    """确定性生成一张小时刻表（纯标准库随机，跨机器一致）。"""
    import random
    rng = random.Random(seed)
    stops = ["gate_w", "gate_e", "dorm", "teach"]
    trips = []
    t = 420.0
    for i in range(n_trips):
        frm = stops[rng.randrange(len(stops))]
        to = stops[(stops.index(frm) + 1 + rng.randrange(len(stops) - 1)) % len(stops)]
        dur = rng.choice([12.0, 15.0, 18.0, 22.0])
        trips.append(Trip(i, t, t + dur, frm, to))
        t += rng.choice([6.0, 8.0, 10.0])
    return trips


# ---------------------------------------------------------------- 好模型
def model_assignment(trips: list[Trip], layover_min: float = 5.0) -> Model:
    """最小车队 = 班次数 − 最大接续数。指派型，约束矩阵全幺模。"""
    m = Model("fleet_assignment", sense="max")
    pairs = [(a.tid, b.tid) for a in trips for b in trips
             if a.tid != b.tid and can_follow(a, b, layover_min)]
    x = {p: m.add_var("x_%d_%d" % p, 0, 1, integer=True) for p in pairs}
    for t in trips:                                   # 每个班次最多被接一次
        outs = [x[p] for p in pairs if p[0] == t.tid]
        ins = [x[p] for p in pairs if p[1] == t.tid]
        if outs:
            m.add_constraint(sum(outs[1:], outs[0]) <= 1, "out_%d" % t.tid)
        if ins:
            m.add_constraint(sum(ins[1:], ins[0]) <= 1, "in_%d" % t.tid)
    if x:
        vs = list(x.values())
        m.set_objective(sum(vs[1:], vs[0]))
    return m


def fleet_from_assignment(trips: list[Trip], obj: float) -> int:
    return int(round(len(trips) - obj))


# ---------------------------------------------------------------- 坏模型
def model_by_vehicle(trips: list[Trip], n_buses: int | None = None,
                     layover_min: float = 5.0) -> Model:
    """给车编号，逐个班次指定由哪辆车跑；时间冲突的两个班次不能同车。"""
    n = len(trips)
    k = n_buses if n_buses is not None else n
    m = Model("fleet_by_vehicle", sense="min")
    y = [m.add_var("y%d" % v, 0, 1, integer=True) for v in range(k)]          # 车 v 用了没
    a = {(i, v): m.add_var("a_%d_%d" % (i, v), 0, 1, integer=True)
         for i in range(n) for v in range(k)}                                 # 班次 i 派给车 v
    for i in range(n):                                    # 每个班次恰好派一辆车
        row = [a[(i, v)] for v in range(k)]
        m.add_constraint(sum(row[1:], row[0]) == 1, "assign_%d" % i)
    for i in range(n):
        for v in range(k):
            m.add_constraint(a[(i, v)] <= y[v], "use_%d_%d" % (i, v))
    for i in range(n):                                    # 冲突班次不能同车
        for j in range(n):
            if i < j and not can_follow(trips[i], trips[j], layover_min) \
                     and not can_follow(trips[j], trips[i], layover_min):
                for v in range(k):
                    m.add_constraint(a[(i, v)] + a[(j, v)] <= 1, "conf_%d_%d_%d" % (i, j, v))
    m.add_constraint(sum(y[1:], y[0]) >= 1)
    m.set_objective(sum(y[1:], y[0]))
    return m


def model_by_vehicle_symmetry_broken(trips: list[Trip], **kw) -> Model:
    """同一个按车编号的模型，只加一条对称性破除：y0 >= y1 >= y2 ...

    车是互换的，所以每个解都有 k! 个等价副本，分支定界会把它们一个个探一遍。
    只给 3 辆车（正好是最优车数）时，每个可行解都把车用满，这条链一个副本也去不掉；
    它省掉的是"停用哪一辆"这类重复分支：4、5、6 个班次的节点数从 29/31/21 降到 11/11/17。
    """
    m = model_by_vehicle(trips, **kw)
    ys = [v for v in m.vars if v.name.startswith("y")]
    for i in range(len(ys) - 1):
        m.add_constraint(ys[i] >= ys[i + 1], "sym_%d" % i)
    return m
