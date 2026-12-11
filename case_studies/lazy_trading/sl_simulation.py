# -*- coding: utf-8 -*-
"""止损事件驱动模拟：WF+CPCV 体系上的每日净值监控 + 事件触发重搜。

定位：既有 WF+CPCV 嵌套搜索（wf_cpcv_search.nested_adaptive_search）已
产出每折自适应最优参数（folds），每折 test 段为固定样本外。本模块在其上
做"实盘语义"的模拟测试——**不再套 WalkForward 固定切分**（止损触发时点
由数据事件决定、epoch 长度异构，固定切分无法表达），而是逐日推进：

* 每日收盘按当前 epoch 的冻结头寸计算组合收益，增量监控净值 / 回撤 /
  滚动波动（口径与 skfolio 属性逐点一致，见下）；
* epoch 上限 = test_size 天：走满 -> "到期"换仓；期间任一止损条件命中 ->
  当日收盘提前重搜（搜索逻辑与 wf-cpcv 相同：外层窗口 = 截至决策日最近
  outer_train_size 天，内层 CPCV + Optuna 与嵌套搜索同构），次日建仓新
  参数（计时重启语义）；两类 epoch 结束时都进入下一轮(重)搜；
* 决策日与预计算 folds 折位对齐（= 该折 train 段末日）时零成本复用其
  参数与审计（无止损事件的模拟即"预计算参数的重放"）；否则现场 CPCV
  重搜并写入运行内缓存（同决策日重复求解直接命中）。

口径（热路径 O(1)/天，不构建对象；与 skfolio 1.x 实测逐点一致）：
* 净值     net_t = net_{t-1} * (1 + r_t)，r_t = 当日收益行 x 冻结权重
           （NaN->0：停牌 / 缺数按 0 收益处理）；
* 回撤     dd_t = net_t / max(1.0, cummax(net_{0..t})) - 1（峰值 = 初始净值
           1.0 与 epoch 内净值运行最大——与 skfolio 1.x compounded=True 的
           Portfolio.drawdowns 逐点一致；起始峰值为初始财富，故入场首日
           下跌即计为回撤）；
* 滚动波动 窗口内日收益样本 std（ddof=1，非年化；与 rolling_measure(
           STANDARD_DEVIATION, W) 一致；条件 annualize 选项按 x sqrt(252)）。
冷路径（每个 epoch 结束一次）：构建该 epoch 的 Portfolio(block, weights,
compounded=True)，并断言热路径序列与其属性（returns / drawdowns /
cumulative_returns / rolling_measure）allclose；收尾用 MultiPeriodPortfolio
(legs, compounded=True) 出全套官方指标（净值 / 几何回撤 / summary）。

注意（与原 WF 折位的 1 天差异）：WF 折在决策日与 test 起点之间留
purged_size 个间隔日；本模拟为"决策日次交易日建仓"（触发止损 = 下一日
执行新策略），无间隔日 -> 无止损重放相对原折 test 段整体前移 1 天
（purged_size=1 时）。对照基线请使用"同一模拟器 conditions=[]"的结果。

用法::

    import sys; sys.path.insert(0, r"case_studies/lazy_trading")
    from sl_simulation import (fresh_model, load_sl_config, simulate_fixed,
                               simulate_sl, simulate_wf, summarize_sl)

    cfg = load_sl_config()                    # 止损条件 + 模拟调度（搜索配置读嵌套 toml）
    res  = simulate_sl(X, folds=folds, cfg=cfg)                  # SL 模拟
    base = simulate_sl(X, folds=folds, cfg=cfg, conditions=[])   # 无止损基线
    fix  = simulate_fixed(X, params, test_size=126)              # 固定参数：只 refit 不搜索
    wf   = simulate_wf(X, params, test_size=126, prices=prices)  # 对拍口径（WalkForward 原生）
    print(summarize_sl(res, base))            # 对比表
    print(res["epochs"]); print(res["triggers"])
    fm = fresh_model(X, params_list)          # 多参数预筛：并集/交集/选中频次

冒烟 CLI（小预算自检；--dd-threshold 覆盖 drawdown 阈值以便自动触发止损路径）::

    D:\\Anaconda3\\envs\\ml4t\\python.exe sl_simulation.py --n-trials 3 --tail-days 1500 --dd-threshold -0.01
"""

from __future__ import annotations

import argparse
import math
import operator
import sys
import tomllib
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from skfolio import MultiPeriodPortfolio, Portfolio, RiskMeasure
from skfolio.model_selection import WalkForward, cross_val_predict
from sklearn import set_config

from cpcv_analysis import empirical_deflate
from cpcv_search_base import build_pipeline
from wf_cpcv_search import load_nested_config, search_inner_params

# Metadata routing：build_pipeline 的 TrendPreSelection 需要 prices 输入
# （已 .set_fit_request(prices=True)）。sklearn 全局开关：未启用时
# cross_val_predict(params={"prices": ...}) 会把 prices 当作未知 fit 参数
# 直接传给 Pipeline.fit 而报错。
set_config(enable_metadata_routing=True)

# Windows GBK 控制台打印中文安全兜底（与同目录脚本一致）
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "sl_simulation_config.toml"
DEFAULT_NESTED_CONFIG = BASE_DIR / "cpcv_parameter_search_config.toml"

MIN_TRAIN_DAYS = 252      # 决策日重搜的最短训练窗口（与嵌套搜索 X_tr<252 跳过同口径）
ANNUAL_FACTOR = 252       # 年化因子（Portfolio 参数 annualization_factor，滚动波动年化用）

# search_inner_params 接受的键（从 load_nested_config 的 search_kwargs 过滤）
_SEARCH_KEYS = ("n_test_folds", "inner_purged_size", "inner_embargo_size",
                "n_jobs", "cv_n_jobs", "n_trials", "sampler", "patience",
                "min_delta", "seed", "verbose")


# ---------------------------------------------------------------------------
# 配置加载：止损条件 + 模拟调度（搜索配置与 wf-cpcv 同源，不重复定义）
# ---------------------------------------------------------------------------
def load_sl_config(config_path=DEFAULT_CONFIG,
                   nested_config_path=DEFAULT_NESTED_CONFIG) -> dict:
    """读取止损模拟配置，并合并嵌套搜索配置（空间 / 窗口 / 搜索参数同源）。

    Returns
    -------
    dict : {"sim": {start_date/end_date/max_hold_days},
            "stop_loss": {min_epoch_days, conditions: [条件配置 dict...]},
            "space": 参数空间（含 train_size），
            "search_kwargs": 嵌套搜索参数（test_size/train_size/n_trials/...），
            "outer_wf": 外层窗口快照}
    """
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)
    nested = load_nested_config(nested_config_path)
    sim = dict(cfg.get("sim", {}))
    sl = dict(cfg.get("stop_loss", {}))
    return {"sim": sim, "stop_loss": sl,
            "space": nested["space"], "search_kwargs": nested["search_kwargs"],
            "outer_wf": nested["outer_wf"]}


# ---------------------------------------------------------------------------
# 止损条件（可插拔）+ 增量滚动标准差
# ---------------------------------------------------------------------------
class StopLossCondition:
    """单条止损条件（配置驱动，可插拔）。

    metric : "drawdown"（入场以来净值运行最大回撤，负值；峰值含初始净值
        1.0，入场首日下跌即计回撤，与 skfolio 1.x Portfolio.drawdowns
        同口径）/ "cum_return"
        （epoch 累计收益）/ "rolling_std"（epoch 内 W 日滚动日波动，条件自持窗口）。
    op : "<=" | ">="（如 drawdown <= -0.10 触发、rolling_std >= 阈值触发）。
    annualize : 仅 rolling_std 生效——按 x sqrt(252) 年化后与阈值比较。
    check(dd, cum, vols) : vols 为 {window: 滚动std}（窗口未满 None -> 不判）。
    """

    VALID_METRICS = ("drawdown", "cum_return", "rolling_std")

    def __init__(self, name, metric, op, threshold, window=0, annualize=False):
        if metric not in self.VALID_METRICS:
            raise ValueError(f"未知指标 {metric!r}（可选 {self.VALID_METRICS}）")
        if op not in ("<=", ">="):
            raise ValueError(f"未知比较符 {op!r}（可选 '<=', '>='）")
        self.name = str(name)
        self.metric = metric
        self.threshold = float(threshold)
        self.window = int(window or 0)
        self.annualize = bool(annualize)
        self._cmp = operator.le if op == "<=" else operator.ge
        if metric == "rolling_std" and self.window < 2:
            raise ValueError("rolling_std 条件需 window >= 2")

    def check(self, dd, cum, vols) -> bool:
        """单日收盘判定：命中返回 True。"""
        if self.metric == "drawdown":
            v = dd
        elif self.metric == "cum_return":
            v = cum
        else:
            v = vols.get(self.window)
            if v is None:                      # 窗口未满：不判（避免建仓初期误触发）
                return False
            if self.annualize:
                v = v * math.sqrt(ANNUAL_FACTOR)
        return bool(self._cmp(v, self.threshold))

    def __repr__(self):
        extra = f", window={self.window}, annualize={self.annualize}" \
            if self.metric == "rolling_std" else ""
        return f"StopLossCondition({self.name}: {self.metric}{extra})"


class _RollingStd:
    """O(1) 增量滚动标准差（ddof=1，与 skfolio rolling_measure 同口径）。

    push(x) 追加观测并自动滑出超窗样本；std() 窗口满才返回值（否则 None）。
    """

    def __init__(self, window):
        self.window = int(window)
        self.buf = deque()
        self._s = 0.0
        self._s2 = 0.0

    def push(self, x):
        self.buf.append(x)
        self._s += x
        self._s2 += x * x
        if len(self.buf) > self.window:
            y = self.buf.popleft()
            self._s -= y
            self._s2 -= y * y

    def std(self):
        n = len(self.buf)
        if n < self.window or n < 2:
            return None
        var = (self._s2 - self._s * self._s / n) / (n - 1)
        return math.sqrt(max(var, 0.0))


def make_conditions(conds_cfg) -> list:
    """配置列表（dict）或已构建对象列表 -> StopLossCondition 列表。"""
    out = []
    for i, c in enumerate(conds_cfg or []):
        if isinstance(c, StopLossCondition):
            out.append(c)
            continue
        out.append(StopLossCondition(name=str(c.get("name") or f"cond{i + 1}"),
                                     metric=c["metric"], op=c["op"],
                                     threshold=c["threshold"],
                                     window=c.get("window", 0),
                                     annualize=c.get("annualize", False)))
    return out


# ---------------------------------------------------------------------------
# 决策日取参：folds 对齐复用（零成本）/ 现场 CPCV 重搜（写回缓存）
# ---------------------------------------------------------------------------
def seed_cache_from_folds(folds) -> dict:
    """预计算 folds -> 决策日缓存（决策日 = 该折 train 段末日 = 其搜索 X_tr 末日）。

    折位对齐即零成本复用：决策日 d 的搜索窗口（截至 d 最近 outer_train_size
    天）与 fold 内层搜索的 X_tr 完全一致（外层层展窗同长、同数据）。
    """
    cache = {}
    for f in folds or []:
        d_day = pd.Timestamp(f["train"].returns_df.index[-1])
        cache[d_day] = {"params": dict(f["params"]), "score": float(f["score"]),
                        "n_trials": int(f["n_trials"]), "p_luck": float(f["p_luck"]),
                        "source": "fold_reuse", "study": f.get("study"),
                        "decision_day": d_day}
    return cache


def _decide_params(X, decision_pos, cache, space, test_size, outer_train_size,
                   search_kwargs, verbose, warns):
    """决策日 d 取参：缓存命中直接返回；否则现场 CPCV 重搜。数据不足返回 None。

    现场搜索与 wf-cpcv 同构：X_tr = 截至决策日（含）最近 outer_train_size 天，
    search_inner_params 内部按 trial 采样 train_size 子窗口 + 内层 CPCV 评分。
    """
    d_day = pd.Timestamp(X.index[decision_pos])
    rec = cache.get(d_day)
    if rec is not None:
        return rec
    X_tr = X.iloc[:decision_pos + 1].tail(outer_train_size)
    if len(X_tr) < MIN_TRAIN_DAYS:
        warns.append(f"决策日 {d_day.date()}: 训练窗口 {len(X_tr)} 天 < "
                     f"{MIN_TRAIN_DAYS}，跳过重搜（保留原参数）")
        return None
    if verbose:
        print(f"决策日 {d_day.date()}: fresh CPCV 重搜 | 外层窗口 {len(X_tr)} 天 | "
              f"test_size={test_size} | n_trials={search_kwargs.get('n_trials')}")
    best, score, study = search_inner_params(X_tr, space, test_size, **search_kwargs)
    audit = empirical_deflate(study)
    rec = {"params": best, "score": float(score), "n_trials": int(audit["n_trials"]),
           "p_luck": float(audit["p_luck"]), "source": "fresh", "study": study,
           "decision_day": d_day}
    cache[d_day] = rec
    return rec


def _fit_epoch_targets(X, decision_pos, params):
    """决策日拟合：最近 params['train_size'] 天 -> 冻结头寸 (assets, weights)。

    与 run_params_on_fold 折末应用同口径：fit 用内层训练子窗口，
    predict 只应用已拟合权重（不再重训）。
    """
    ts = int(params["train_size"])
    win = X.iloc[decision_pos + 1 - ts:decision_pos + 1]
    m = build_pipeline(params)
    m.fit(win)
    probe = m.predict(win)                 # 冻结权重视图（predict 不重训）
    assets = list(probe.assets)
    w = np.asarray(probe.weights, dtype=float)
    return assets, w


# ---------------------------------------------------------------------------
# epoch 冷路径：leg 对象构建 + 热路径口径自检
# ---------------------------------------------------------------------------
def _verify_epoch(leg, epoch_id, hot_r, hot_dd, hot_net, vol_windows):
    """断言热路径逐日序列与 Portfolio 属性一致（防口径静默漂移）。"""
    lr = np.asarray(leg.returns, dtype=float)
    np.testing.assert_allclose(lr, np.asarray(hot_r, dtype=float),
                               rtol=1e-9, atol=1e-12,
                               err_msg=f"epoch {epoch_id}: returns 与热路径不一致")
    np.testing.assert_allclose(np.asarray(leg.drawdowns, dtype=float),
                               np.asarray(hot_dd, dtype=float), rtol=1e-9, atol=1e-12,
                               err_msg=f"epoch {epoch_id}: drawdowns 与热路径不一致")
    np.testing.assert_allclose(np.asarray(leg.cumulative_returns, dtype=float),
                               np.asarray(hot_net, dtype=float), rtol=1e-9, atol=1e-12,
                               err_msg=f"epoch {epoch_id}: 净值与热路径不一致")
    for W in vol_windows:
        s = leg.rolling_measure(measure=RiskMeasure.STANDARD_DEVIATION, window=W)
        s = s.to_numpy() if hasattr(s, "to_numpy") else np.asarray(s, dtype=float)
        hot = pd.Series(hot_r, dtype=float).rolling(W).std(ddof=1).to_numpy()
        np.testing.assert_allclose(s, hot, rtol=1e-9, atol=1e-12, equal_nan=True,
                                   err_msg=f"epoch {epoch_id}: 滚动波动(W={W}) 与热路径不一致")


# ---------------------------------------------------------------------------
# 模拟主循环
# ---------------------------------------------------------------------------
def simulate_sl(X, folds=None, cfg=None, conditions=None, start_date=None,
                end_date=None, search_overrides=None, verify=True, verbose=True,
                bench=None) -> dict:
    """止损事件驱动模拟主函数（逐日推进，见模块 docstring 语义说明）。

    Parameters
    ----------
    X : pd.DataFrame，与 WF+CPCV 同口径收益数据（DatetimeIndex 升序）
    folds : list | None（可选），nested_adaptive_search 结果：决策日与之对齐时
        零成本复用其参数；None 则全程现场重搜。起点优先级：start_date > folds
        首折决策日 > 第 outer train_size 天收盘（建仓 = 次一交易日）
    cfg : dict | None，load_sl_config() 结果（None 时现场加载默认配置）
    conditions : list | None，止损条件（StopLossCondition / 配置 dict 均可）；
        None -> 用 cfg["stop_loss"]["conditions"]（唯一生效入口）；
        显式传 [] 即"无止损基线"（同循环同缓存）
    start_date / end_date : 覆盖 cfg["sim"] 的模拟起止（start_date = 首个建仓日）
    search_overrides : dict | None，覆盖现场重搜参数（冒烟用，如 n_trials=3）
    verify : bool，每 epoch 结束断言热路径与 Portfolio 属性一致
    verbose : bool，打印 epoch / 搜索摘要
    bench : pd.Series | None，基准收益序列（可选；仅原样放入返回 dict，
        供 notebook 画净值对比图，不参与任何模拟逻辑）

    Returns
    -------
    dict :
        daily    : DataFrame 逐日监控（net_global/net_epoch/cum_epoch/dd_epoch/
                   vol_<W>/hit_<条件名>/trigger）
        epochs   : DataFrame 一行一 epoch（决策日/建仓/退出/天数/exit_reason/
                   search_source/n_trials/p_luck/参数/fit_ts/epoch 指标/换手率）
        triggers : DataFrame 止损触发明细（触发日/条件/触发时指标值）
        legs     : list[Portfolio]（每 epoch 一个 leg，compounded=True）
        mpt      : MultiPeriodPortfolio（全路径官方指标 / 净值 / 几何回撤）
        searches : dict 决策日 -> 取参记录（参数/来源/审计/study）
        warnings : list[str]（数据不足跳过重搜等）
        conditions/cfg : 条件名列表与配置快照
        bench    : 基准收益序列（调用方传入则原样带回，供画图）
    """
    cfg = load_sl_config() if cfg is None else cfg
    search_kwargs = dict(cfg["search_kwargs"])
    if search_overrides:
        search_kwargs.update(search_overrides)
    test_size = int(search_kwargs["test_size"])
    outer_train_size = int(search_kwargs["train_size"])
    space = cfg["space"]
    sk = {k: search_kwargs[k] for k in _SEARCH_KEYS if k in search_kwargs}

    sim_cfg = cfg.get("sim", {})
    max_hold = int(sim_cfg.get("max_hold_days") or test_size)
    min_epoch_days = int(cfg.get("stop_loss", {}).get("min_epoch_days", 0) or 0)
    conditions = make_conditions(cfg.get("stop_loss", {}).get("conditions")) \
        if conditions is None else make_conditions(conditions)
    if len({c.name for c in conditions}) != len(conditions):
        raise ValueError("止损条件名重复（hit_<name> 列名冲突）")
    start_date = start_date if start_date is not None else sim_cfg.get("start_date")
    end_date = end_date if end_date is not None else sim_cfg.get("end_date")

    X = X.sort_index()
    dates = X.index
    n_obs = len(X)
    Xf = X.fillna(0.0)                 # 热路径 / leg 统一 NaN->0（停牌按 0 收益）

    warns = []
    cache = seed_cache_from_folds(folds)

    # ---- 起止位置 ----
    end_pos = n_obs - 1
    if end_date is not None:
        end_pos = int(dates.searchsorted(pd.Timestamp(end_date), side="right") - 1)
        if end_pos < 0:
            raise ValueError(f"end_date={end_date} 早于数据起点")
    if start_date is not None:
        entry_pos = int(dates.searchsorted(pd.Timestamp(start_date), side="left"))
        if entry_pos >= n_obs:
            raise ValueError(f"start_date={start_date} 晚于数据末端")
    elif folds:
        d0 = pd.Timestamp(folds[0]["train"].returns_df.index[-1])
        entry_pos = int(dates.searchsorted(d0, side="right"))   # 决策日次交易日
    else:
        # 无 folds：起点由 train_size 自然给定——前 train_size 天作首个训练
        # 窗口，决策日 = 第 train_size 天收盘，建仓 = 第 train_size+1 天
        entry_pos = outer_train_size
        if entry_pos >= n_obs:
            raise ValueError(
                f"未传 folds：默认起点 = 第 {outer_train_size + 1} 天"
                f"（train_size+1），数据仅 {n_obs} 天")
    if entry_pos < 1:
        raise ValueError("模拟起点需至少留 1 天作为决策日")
    if entry_pos > end_pos:
        raise ValueError("模拟起点晚于终点（检查 start_date / end_date）")

    vol_windows = sorted({c.window for c in conditions if c.metric == "rolling_std"})

    epochs, daily_rows, trigger_rows = [], [], []
    legs = []
    prev_assets, prev_w = None, None
    last_rec = None
    epoch_id = 0
    net_global = 1.0

    while entry_pos <= end_pos:
        decision_pos = entry_pos - 1
        rec = _decide_params(X, decision_pos, cache, space, test_size,
                             outer_train_size, sk, verbose, warns)
        if rec is None:
            if last_rec is None:
                raise ValueError(
                    f"起始决策日 {dates[decision_pos].date()} 数据不足（<{MIN_TRAIN_DAYS} 天）"
                    f"且缓存未命中：请提供 folds 或指定更晚的 start_date")
            rec = {**last_rec, "source": "no_search"}       # 保留原参数继续
        last_rec = rec
        params = rec["params"]
        assets, w = _fit_epoch_targets(X, decision_pos, params)
        Xa = Xf[assets].to_numpy()

        # ---- 逐日热路径 ----
        epoch_end_limit = min(entry_pos + max_hold - 1, end_pos)
        rolls = {W: _RollingStd(W) for W in vol_windows}
        # peak 从初始净值 1.0 起：首日亏损即计回撤（与 skfolio 1.x
        # get_drawdowns 的起始峰值口径一致）
        net, peak = 1.0, 1.0
        hot_r, hot_dd, hot_net = [], [], []
        exit_pos, trig = epoch_end_limit, None
        exit_reason = "expired" if entry_pos + max_hold - 1 <= end_pos else "end_of_data"

        for pos in range(entry_pos, epoch_end_limit + 1):
            r = float(Xa[pos] @ w)
            net *= (1.0 + r)
            if net > peak:
                peak = net
            dd = net / peak - 1.0
            cum = net - 1.0
            net_global *= (1.0 + r)
            day_in = pos - entry_pos + 1
            vols = {}
            for W, rs in rolls.items():
                rs.push(r)
                vols[W] = rs.std()

            hits = [c for c in conditions
                    if day_in >= min_epoch_days and c.check(dd=dd, cum=cum, vols=vols)]
            hit = hits[0] if hits else None
            row = {"date": dates[pos], "epoch": epoch_id, "day_in_epoch": day_in,
                   "ret": r, "net_global": net_global, "net_epoch": net,
                   "cum_epoch": cum, "dd_epoch": dd}
            for W in vol_windows:
                row[f"vol_{W}"] = vols.get(W)
            for c in conditions:
                row[f"hit_{c.name}"] = c in hits
            row["trigger"] = hit.name if hit else ""
            daily_rows.append(row)
            hot_r.append(r)
            hot_dd.append(dd)
            hot_net.append(net)

            if hit is not None:
                exit_pos, trig, exit_reason = pos, hit, f"sl:{hit.name}"
                trigger_rows.append(
                    {"epoch": epoch_id, "date": dates[pos], "day_in_epoch": day_in,
                     "condition": hit.name, "dd_epoch": dd, "cum_epoch": cum,
                     **{f"vol_{W}": vols.get(W) for W in vol_windows}})
                break

        # ---- 冷路径：leg 构建 + 口径自检 ----
        block = Xf.loc[dates[entry_pos]:dates[exit_pos], assets]
        leg = Portfolio(X=block, weights=w, compounded=True, name=f"Ep{epoch_id}")
        if verify:
            _verify_epoch(leg, epoch_id, hot_r, hot_dd, hot_net, vol_windows)
        legs.append(leg)

        # 换手率（相邻 leg 权重 union 对齐，与 cpcv_analysis.turnover_series 同口径）
        if prev_assets is not None:
            common = np.union1d(prev_assets, assets)
            w1 = np.zeros(len(common))
            w1[np.isin(common, prev_assets)] = prev_w
            w2 = np.zeros(len(common))
            w2[np.isin(common, assets)] = w
            turnover = float(0.5 * np.abs(w1 - w2).sum())
        else:
            turnover = float("nan")
        prev_assets, prev_w = assets, w

        p = dict(params)
        fitness = str(p.pop("nondomin__fitness_measures", ""))
        epoch_ret = float(np.asarray(leg.cumulative_returns, dtype=float)[-1] - 1.0)
        epochs.append({"epoch": epoch_id, "decision_day": dates[decision_pos],
                       "entry": dates[entry_pos], "exit": dates[exit_pos],
                       "n_days": exit_pos - entry_pos + 1, "exit_reason": exit_reason,
                       "search_source": rec["source"], "n_trials": rec["n_trials"],
                       "is_score": round(rec["score"], 4), "p_luck": round(rec["p_luck"], 4),
                       "fit_ts": p.pop("train_size", None), "fitness": fitness, **p,
                       "epoch_cum_return": round(epoch_ret, 4),
                       "epoch_max_drawdown": round(float(leg.max_drawdown), 4),
                       "epoch_annualized_mean": round(float(leg.annualized_mean), 4),
                       "epoch_annualized_sharpe": round(float(leg.annualized_sharpe_ratio), 4),
                       "epoch_annualized_std": round(float(leg.annualized_standard_deviation), 4),
                       "rebalance_turnover": round(turnover, 4) if np.isfinite(turnover) else np.nan})
        if verbose:
            print(f"Epoch {epoch_id}: {dates[entry_pos].date()} -> {dates[exit_pos].date()} "
                  f"({exit_pos - entry_pos + 1}d, {exit_reason}) | src={rec['source']} | "
                  f"ASR={float(leg.annualized_sharpe_ratio):.3f} | 累计={epoch_ret:.2%}")

        epoch_id += 1
        entry_pos = exit_pos + 1

    if not legs:
        raise ValueError("无有效 epoch（检查 start_date / end_date / 数据长度）")

    daily = pd.DataFrame(daily_rows)
    epochs_df = pd.DataFrame(epochs)
    trig_cols = ["epoch", "date", "day_in_epoch", "condition", "dd_epoch",
                 "cum_epoch"] + [f"vol_{W}" for W in vol_windows]
    triggers_df = pd.DataFrame(trigger_rows, columns=trig_cols) if trigger_rows \
        else pd.DataFrame(columns=trig_cols)
    mpt = MultiPeriodPortfolio(legs, compounded=True)
    return {"daily": daily, "epochs": epochs_df, "triggers": triggers_df,
            "legs": legs, "mpt": mpt, "searches": cache, "warnings": warns,
            "conditions": [c.name for c in conditions], "cfg": cfg, "bench": bench}


# ---------------------------------------------------------------------------
# 固定参数模拟：不搜索，只 refit（simulate_sl 的取参对偶版）
# ---------------------------------------------------------------------------
def simulate_fixed(X, params, reduce_test=True, test_size=126, conditions=None,
                   min_epoch_days=0, verify=True, verbose=True, bench=None) -> dict:
    """固定参数止损事件驱动模拟：不搜索，只 refit（不读配置文件，参数显式传入）。

    与 simulate_sl 的两点差异：①决策日取参——不做 folds 复用 / 现场 CPCV
    重搜，而是**全程冻结同一组策略参数**：每个 epoch 结束时以该参数在最新
    决策日的最近 params["train_size"] 天窗口 refit 管道（滚动重训、参数
    不变），次日按新冻结头寸建仓；②不读配置文件——epoch 上限由 test_size
    直接给定，止损条件显式传入（None/[] 即无止损基线）。其余（逐日热路径 /
    冷路径 leg 构建与口径自检 / 返回结构）与 simulate_sl 一致（summarize_sl
    可直接消费）。用途：一组策略参数（如嵌套搜索赢家 / CSCV 冠军邻域）在
    “无搜索”下的止损模拟对照——与 simulate_sl 的差值即“自适应重搜”的贡献。

    Parameters
    ----------
    X : pd.DataFrame，与 WF+CPCV 同口径收益数据（DatetimeIndex 升序）
    params : dict，一组完整 pipeline 参数（契约同 build_pipeline），示例：
        {'nondomin__min_n_assets': 85, 'nondomin__threshold': -0.4,
         'correlate__threshold': 0.1, 'extremes__k': 0.6,
         'nondomin__fitness_measures': 'mean-variance-maxdd-kurt',
         'train_size': 252}
    reduce_test : bool，尾段语义（与 WalkForward.reduce_test 同构）：
        True  -> 数据尾段不足一个完整 epoch（test_size 天）时缩短保留
                 （exit_reason="end_of_data"，同 simulate_sl 缺省行为）；
        False -> 不产出不完整尾段：剩余天数不足即停止建仓
                 （止损提前触发的短 epoch 不受影响）
    test_size : int，epoch 上限（天）：走满即“到期”换仓，同 simulate_sl
        的 max_hold_days 缺省口径（= 外层 test_size）
    conditions : list | None，止损条件（StopLossCondition / 配置 dict 均可）；
        None / [] -> 无止损基线（不读配置文件，条件须显式传入）
    min_epoch_days : int，epoch 前 N 个交易日禁用止损（0 = 不限制；
        防重入后阈值边缘反复触发）
    verify : bool，每 epoch 结束断言热路径与 Portfolio 属性一致
    verbose : bool，打印 epoch 摘要
    bench : pd.Series | None，基准收益序列（仅原样放入返回 dict，
        供 notebook 画净值对比图，不参与任何模拟逻辑）

    Returns
    -------
    dict : 与 simulate_sl 同构（daily/epochs/triggers/legs/mpt/searches/
        warnings/conditions/bench）；searches 为决策日 -> refit 记录
        {"params", "n_assets", "assets", "source": "fixed", "decision_day"}
        （本函数不搜索，无 study / trial 字段）。
    """
    params = dict(params)                        # 冻结副本（防调用方后续改动）
    ts = int(params["train_size"])

    max_hold = int(test_size)
    if max_hold < 1:
        raise ValueError(f"test_size 需 >= 1（当前 {test_size}）")
    min_epoch_days = int(min_epoch_days or 0)
    conditions = make_conditions(conditions)     # None / [] -> 空条件（无止损）
    if len({c.name for c in conditions}) != len(conditions):
        raise ValueError("止损条件名重复（hit_<name> 列名冲突）")

    X = X.sort_index()
    dates = X.index
    n_obs = len(X)
    Xf = X.fillna(0.0)                 # 热路径 / leg 统一 NaN->0（停牌按 0 收益）

    # ---- 起点：前 train_size 天作首个训练窗口（决策日 = 第 train_size 天
    # 收盘，建仓 = 次一交易日），与 simulate_sl 无 folds 分支同一自然约定 ----
    entry_pos = ts
    if entry_pos >= n_obs:
        raise ValueError(f"数据仅 {n_obs} 天，不足首个训练窗口（train_size={ts}）"
                         f"+ 1 天建仓")
    end_pos = n_obs - 1

    vol_windows = sorted({c.window for c in conditions if c.metric == "rolling_std"})

    epochs, daily_rows, trigger_rows = [], [], []
    legs, refits = [], {}
    prev_assets, prev_w = None, None
    epoch_id = 0
    net_global = 1.0

    while entry_pos <= end_pos:
        # reduce_test=False：不产出不完整尾段（WalkForward 同构语义）
        if not reduce_test and entry_pos + max_hold - 1 > end_pos:
            break
        decision_pos = entry_pos - 1
        assets, w = _fit_epoch_targets(X, decision_pos, params)    # 只 refit，不搜索
        d_day = dates[decision_pos]
        refits[d_day] = {"params": dict(params), "n_assets": len(assets),
                         "assets": assets, "source": "fixed", "decision_day": d_day}
        Xa = Xf[assets].to_numpy()

        # ---- 逐日热路径（与 simulate_sl 同构，口径见模块 docstring）----
        epoch_end_limit = min(entry_pos + max_hold - 1, end_pos)
        rolls = {W: _RollingStd(W) for W in vol_windows}
        # peak 从初始净值 1.0 起：首日亏损即计回撤（与 skfolio 1.x
        # get_drawdowns 的起始峰值口径一致）
        net, peak = 1.0, 1.0
        hot_r, hot_dd, hot_net = [], [], []
        exit_pos, trig = epoch_end_limit, None
        exit_reason = "expired" if entry_pos + max_hold - 1 <= end_pos else "end_of_data"

        for pos in range(entry_pos, epoch_end_limit + 1):
            r = float(Xa[pos] @ w)
            net *= (1.0 + r)
            if net > peak:
                peak = net
            dd = net / peak - 1.0
            cum = net - 1.0
            net_global *= (1.0 + r)
            day_in = pos - entry_pos + 1
            vols = {}
            for W, rs in rolls.items():
                rs.push(r)
                vols[W] = rs.std()

            hits = [c for c in conditions
                    if day_in >= min_epoch_days and c.check(dd=dd, cum=cum, vols=vols)]
            hit = hits[0] if hits else None
            row = {"date": dates[pos], "epoch": epoch_id, "day_in_epoch": day_in,
                   "ret": r, "net_global": net_global, "net_epoch": net,
                   "cum_epoch": cum, "dd_epoch": dd}
            for W in vol_windows:
                row[f"vol_{W}"] = vols.get(W)
            for c in conditions:
                row[f"hit_{c.name}"] = c in hits
            row["trigger"] = hit.name if hit else ""
            daily_rows.append(row)
            hot_r.append(r)
            hot_dd.append(dd)
            hot_net.append(net)

            if hit is not None:
                exit_pos, trig, exit_reason = pos, hit, f"sl:{hit.name}"
                trigger_rows.append(
                    {"epoch": epoch_id, "date": dates[pos], "day_in_epoch": day_in,
                     "condition": hit.name, "dd_epoch": dd, "cum_epoch": cum,
                     **{f"vol_{W}": vols.get(W) for W in vol_windows}})
                break

        # ---- 冷路径：leg 构建 + 口径自检 ----
        block = Xf.loc[dates[entry_pos]:dates[exit_pos], assets]
        leg = Portfolio(X=block, weights=w, compounded=True, name=f"Ep{epoch_id}")
        if verify:
            _verify_epoch(leg, epoch_id, hot_r, hot_dd, hot_net, vol_windows)
        legs.append(leg)

        # 换手率（相邻 leg 权重 union 对齐，与 cpcv_analysis.turnover_series 同口径）
        if prev_assets is not None:
            common = np.union1d(prev_assets, assets)
            w1 = np.zeros(len(common))
            w1[np.isin(common, prev_assets)] = prev_w
            w2 = np.zeros(len(common))
            w2[np.isin(common, assets)] = w
            turnover = float(0.5 * np.abs(w1 - w2).sum())
        else:
            turnover = float("nan")
        prev_assets, prev_w = assets, w

        p = dict(params)
        fitness = str(p.pop("nondomin__fitness_measures", ""))
        epoch_ret = float(np.asarray(leg.cumulative_returns, dtype=float)[-1] - 1.0)
        epochs.append({"epoch": epoch_id, "decision_day": d_day,
                       "entry": dates[entry_pos], "exit": dates[exit_pos],
                       "n_days": exit_pos - entry_pos + 1, "exit_reason": exit_reason,
                       "search_source": "fixed", "n_trials": 0,
                       "is_score": np.nan, "p_luck": np.nan,
                       "fit_ts": p.pop("train_size", None), "fitness": fitness,
                       "n_assets": len(assets), **p,
                       "epoch_cum_return": round(epoch_ret, 4),
                       "epoch_max_drawdown": round(float(leg.max_drawdown), 4),
                       "epoch_annualized_mean": round(float(leg.annualized_mean), 4),
                       "epoch_annualized_sharpe": round(float(leg.annualized_sharpe_ratio), 4),
                       "epoch_annualized_std": round(float(leg.annualized_standard_deviation), 4),
                       "rebalance_turnover": round(turnover, 4) if np.isfinite(turnover) else np.nan})
        if verbose:
            print(f"Epoch {epoch_id}: {dates[entry_pos].date()} -> {dates[exit_pos].date()} "
                  f"({exit_pos - entry_pos + 1}d, {exit_reason}) | fixed | "
                  f"ASR={float(leg.annualized_sharpe_ratio):.3f} | 累计={epoch_ret:.2%}")

        epoch_id += 1
        entry_pos = exit_pos + 1

    if not legs:
        raise ValueError("无有效 epoch（reduce_test=False 时数据需至少 "
                         f"train_size + max_hold = {ts + max_hold} 天，"
                         f"当前 {n_obs} 天）")

    daily = pd.DataFrame(daily_rows)
    epochs_df = pd.DataFrame(epochs)
    trig_cols = ["epoch", "date", "day_in_epoch", "condition", "dd_epoch",
                 "cum_epoch"] + [f"vol_{W}" for W in vol_windows]
    triggers_df = pd.DataFrame(trigger_rows, columns=trig_cols) if trigger_rows \
        else pd.DataFrame(columns=trig_cols)
    mpt = MultiPeriodPortfolio(legs, compounded=True)
    return {"daily": daily, "epochs": epochs_df, "triggers": triggers_df,
            "legs": legs, "mpt": mpt, "searches": refits, "warnings": [],
            "conditions": [c.name for c in conditions], "bench": bench}


# ---------------------------------------------------------------------------
# WalkForward 原生对照实现：simulate_fixed 的独立对拍口径（无止损）
# ---------------------------------------------------------------------------
def _align_prices(X, prices):
    """把 prices 对齐到 X 的行（只对齐行；列对齐由 TrendPreSelection 按名完成）。

    metadata routing 切片 prices 用的是 train 的**位置**索引，不做索引对齐，
    因此入口处必须保证 prices 与 X 行同序同长：DataFrame 按 X.index 取出重排，
    ndarray 无索引可比则要求形状一致。列只要求覆盖（顺序不限），缺失列由
    TrendPreSelection 报错。
    """
    if prices is None:
        raise ValueError("prices 为必填：build_pipeline 的 TrendPreSelection 经 "
                         "metadata routing 接收价格面板（需与 X 逐行对齐）")
    if isinstance(X, pd.DataFrame) and isinstance(prices, pd.DataFrame):
        missing = X.index.difference(prices.index)
        if len(missing):
            raise ValueError(f"prices 缺少 X 的 {len(missing)} 个交易日"
                             f"（首个缺失 {missing[0].date()}）")
        return prices.loc[X.index]
    if np.asarray(prices).shape != np.asarray(X).shape:
        raise ValueError(f"prices 形状 {np.asarray(prices).shape} 与 X 形状 "
                         f"{np.asarray(X).shape} 不一致")
    return prices


def simulate_wf(X, params, reduce_test=True, test_size=126, n_jobs=None,
                verbose=True, portfolio_params=None,
                entry_rebalancing_params=None, prices=None) -> dict:
    """WalkForward + cross_val_predict 版固定参数滚动模拟（simulate_fixed 的独立对拍实现）。

    与 simulate_fixed(conditions=[]) 语义同构——固定参数、每折结束只 refit
    不搜索、无止损——但实现路径完全独立：切分交给 skfolio 原生
    WalkForward(test_size, train_size=params["train_size"], purged_size=0,
    reduce_test, expand_train=False)，逐折 fit/predict 交给 cross_val_predict
    （clone + fit 训练段 + predict 测试段 + 拼接 MultiPeriodPortfolio）。
    purged_size=0 时折位与 simulate_fixed 的 epoch 调度逐位同构：首折
    train=X[0:ts] / test=X[ts:ts+test_size]，后续折整体滑动 test_size，
    train 段与 test 段相邻（决策日 = train 段末日，建仓 = 次一交易日）；
    reduce_test 尾段语义同构（True 缩短保留 / False 丢弃不完整尾段）。
    用途：与 simulate_fixed 同输入对拍——同一数据、同一参数、同一 test_size
    下两者应逐点 allclose；出现差异即模拟器或本函数存在 bug 的信号。

    与 simulate_fixed 的已知口径差异（正常数据下不影响对拍结论）：
    * NaN：simulate_fixed 热路径 NaN->0；skfolio Portfolio 对"非零权重资产
      的 NaN"保留 NaN（仅零权重资产的 NaN 被忽略）。价格已 ffill 的数据
      中 NaN 仅为上市前导、保留资产在 test 段无 NaN，两者应完全一致；
      若现差异优先排查此项；
    * 浮点求和顺序（1D@1D vs 1D@2D）可能带来末位差，对比用
      np.testing.assert_allclose / np.allclose 判定，勿用严格相等。

    Parameters
    ----------
    X : pd.DataFrame，与 WF+CPCV 同口径收益数据（DatetimeIndex 升序）
    params : dict，一组完整 pipeline 参数（契约同 build_pipeline），含 train_size
    prices : pd.DataFrame | array-like，与 X 逐行对齐的价格面板（覆盖 X 的
        全部资产列，列顺序不限）。TrendPreSelection 的口径输入，经 metadata
        routing 传给管道。必填（build_pipeline 含 TrendPreSelection）。
    reduce_test : bool，尾段语义（与 WalkForward.reduce_test 同构，语义同
        simulate_fixed 同名参数）
    test_size : int，折长（天）
    n_jobs : int | None，cross_val_predict 折级并行度（None = 1，-1 = 全核）；
        传入 entry_rebalancing_params 或让 portfolio_params 开 weight_drift 时，
        skfolio 会强制走顺序路径并禁用折级并行（会发警告）
    portfolio_params : dict | None，透传给 cross_val_predict 的组合参数（仅影响
        度量口径，不影响优化）。默认 None 时等价于 {"compounded": True}；此处
        传入的值逐键覆盖优化器 optimization__portfolio_params 的同名项：

        * Portfolio 与 MultiPeriodPortfolio 共享的度量参数（compounded /
          risk_free_rate / annualization_factor / fitness_measures / 各风险度量
          beta）同时作用于 mpt 与其内部每个 leg；
        * weight_drift=True 时各 test 窗口内权重随资产收益漂移，路径改为顺序
          执行（上一折 ending_weights 作为下一折 previous_weights），mpt 内部
          leg 不再是“每折独立静态权重”口径；
        * name / tag / sample_weight / check_observations_order 仅作用于 mpt；
        * transaction_costs / management_fees / previous_weights 属优化器参数，
          不接受（应设在 build_pipeline 的 optimization 上）。
    entry_rebalancing_params : dict | None，只作用于每条顺序路径**首折**的优化器
        参数（键名同 optimizer 参数，如 max_turnover / transaction_costs），用于
        “从零持仓建仓”阶段放宽约束；首折组合计入结果，后续折仍用常规优化器
        参数。首折 previous_weights 保持缺省 None（空仓起步），无需也不应在此
        传入 previous_weights——从第二折起由 skfolio 自动链式使用上一折
        ending_weights。传入后 cross_val_predict 会评估一条顺序策略路径并在
        组合间传播 previous_weights；仅支持顺序型 CV（WalkForward /
        TimeSeriesSplit / MultipleRandomizedCV）
    verbose : bool，打印每折摘要

    Returns
    -------
    dict :
        mpt    : MultiPeriodPortfolio（compounded=True，官方指标可直接与
                 simulate_fixed 的 mpt 对比）
        legs   : list[Portfolio]（每折 cross_val_predict 输出，compounded=True）
        daily  : DataFrame 逐日（date/epoch/day_in_epoch/ret/net_global，
                 与 simulate_fixed["daily"] 的核心列同构，可直接逐点对拍）
        epochs : DataFrame 一行一折（epoch/decision_day/entry/exit/n_days/
                 exit_reason，exit_reason ∈ {expired, end_of_data}）
        splits : list[(train_idx, test_idx)]（WalkForward 原始折位索引）

    Notes
    -----
    成本不在本函数内扣：对返回结果调用 :func:`apply_transaction_costs`
    可得净收益 ``daily_net`` 与净组合 ``mpt_net``（折首日一次扣，不进入
    优化器）。

    对拍示例::

        fix = simulate_fixed(X, params, test_size=126, conditions=[], verbose=False)
        wf  = simulate_wf(X, params, test_size=126, verbose=False, prices=prices)
        np.testing.assert_allclose(fix["daily"]["ret"], wf["daily"]["ret"],
                                   rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(fix["daily"]["net_global"],
                                   wf["daily"]["net_global"], rtol=1e-9, atol=1e-12)
    """
    params = dict(params)                        # 冻结副本（防调用方后续改动）
    ts = int(params["train_size"])
    test_size = int(test_size)
    if test_size < 1:
        raise ValueError(f"test_size 需 >= 1（当前 {test_size}）")

    X = X.sort_index()
    dates = X.index
    n_obs = len(X)
    if ts >= n_obs:
        raise ValueError(f"数据仅 {n_obs} 天，不足首个训练窗口（train_size={ts}）"
                         f"+ 1 天建仓")
    # 行对齐必须在切折之前完成：cross_val_predict 用位置索引切片 train 段
    prices = _align_prices(X, prices)

    # 折位与 simulate_fixed 的 epoch 调度同构：无 purge（决策日次一交易日建仓）、
    # 固定窗（expand_train=False）、尾段语义同 reduce_test
    cv = WalkForward(test_size=test_size, train_size=ts, purged_size=0,
                     reduce_test=bool(reduce_test), expand_train=False)
    splits = list(cv.split(X))
    if not splits:
        raise ValueError("无有效折（reduce_test=False 时数据需至少 train_size + "
                         f"test_size = {ts + test_size} 天，当前 {n_obs} 天）")

    model = build_pipeline(params)
    # 每折 Portfolio 与 simulate_fixed 的 leg 同口径（几何累计/回撤）；
    # 调用方传入的 portfolio_params 逐键覆盖默认的 compounded=True
    model.set_params(optimization__portfolio_params=dict(compounded=True))
    eval_portfolio_params = {"compounded": True, **(portfolio_params or {})}
    mpt = cross_val_predict(model, X, cv=cv, n_jobs=n_jobs,
                            portfolio_params=eval_portfolio_params,
                            entry_rebalancing_params=entry_rebalancing_params,
                            params={"prices": prices})

    legs = list(mpt.portfolios)
    rows, epochs = [], []
    net_global = 1.0
    for k, ((tr_idx, te_idx), leg) in enumerate(zip(splits, legs)):
        r = np.asarray(leg.returns, dtype=float)
        if len(r) != len(te_idx):
            raise RuntimeError(f"fold {k}: leg 收益长度 {len(r)} 与 test 段长度 "
                               f"{len(te_idx)} 不一致（cross_val_predict 输出异常）")
        entry, exit = dates[te_idx[0]], dates[te_idx[-1]]
        exit_reason = "expired" if len(te_idx) == test_size else "end_of_data"
        epochs.append({"epoch": k, "decision_day": dates[tr_idx[-1]],
                       "entry": entry, "exit": exit, "n_days": len(te_idx),
                       "exit_reason": exit_reason})
        for i, pos in enumerate(te_idx):
            net_global *= (1.0 + r[i])
            rows.append({"date": dates[pos], "epoch": k, "day_in_epoch": i + 1,
                         "ret": float(r[i]), "net_global": net_global})
        if verbose:
            ep_ret = float(np.asarray(leg.cumulative_returns, dtype=float)[-1] - 1.0)
            print(f"Fold {k}: {entry.date()} -> {exit.date()} ({len(te_idx)}d, "
                  f"{exit_reason}) | wf | "
                  f"ASR={float(leg.annualized_sharpe_ratio):.3f} | 累计={ep_ret:.2%}")

    return {"mpt": mpt, "legs": legs, "daily": pd.DataFrame(rows),
            "epochs": pd.DataFrame(epochs), "splits": splits}


def _rebalance_notionals(legs: list[Portfolio]) -> tuple[np.ndarray, np.ndarray]:
    """每折相对上一折的买入/卖出名义额（权重合计为 1 时两者相等）。

    首折从空仓建仓：买入 = sum(weights)，卖出 = 0，因此只收买入成本。
    资产集变化时按 union 对齐，缺席资产权重按 0 处理（清仓/新开仓）。
    """
    buys, sells = [], []
    prev_w, prev_a = np.array([]), np.array([])
    for k, leg in enumerate(legs):
        a = np.asarray(leg.assets)
        w = np.asarray(leg.weights, dtype=float)
        if not np.isfinite(w).all():
            raise ValueError(f"leg {k} 权重含 NaN，无法计成本")
        common = np.union1d(prev_a, a)
        w_old = np.zeros(len(common))
        w_new = np.zeros(len(common))
        w_old[np.isin(common, prev_a)] = prev_w
        w_new[np.isin(common, a)] = w
        dw = w_new - w_old
        buys.append(float(np.clip(dw, 0, None).sum()))
        sells.append(float(np.clip(-dw, 0, None).sum()))
        prev_w, prev_a = w, a
    return np.asarray(buys), np.asarray(sells)


def apply_transaction_costs(result: dict, buy_cost: float,
                            sell_cost: float) -> dict:
    """对 ``simulate_wf`` 的返回事后扣交易成本（每折首日一次性扣除）。

    与 ``Portfolio(transaction_costs=...)`` 的区别：后者按 ``sum(c*|Δw|)``
    计算且**每日**减一次（日频输入需把一次性成本除以持有天数）；本函数按
    每折实际买卖名义额在折首日扣一次，不进入优化器，也不改变毛收益。

    Parameters
    ----------
    result : dict
        ``simulate_wf`` / ``simulate_fixed`` 的返回，需含 ``legs`` /
        ``daily`` / ``epochs``。
    buy_cost : float
        买入单边费率。股票保守口径：佣金 0.025% + 过户费 0.002% = 0.027%。
    sell_cost : float
        卖出单边费率。股票保守口径：佣金 0.025% + 印花税 0.1% +
        过户费 0.002% = 0.127%。

    Returns
    -------
    dict
        在原 result 基础上新增四个键：

        * ``turnover`` : pd.Series，每折单边换手 = max(买入, 卖出) 名义额，
          索引为各折 entry 日；首折从空仓建仓，值为买入名义额（通常 1.0）；
        * ``cost`` : pd.Series，每折成本率 ``buy*buy_cost + sell*sell_cost``；
        * ``daily_net`` : DataFrame，原 daily 加 ``cost`` / ``ret_net`` /
          ``net_global_net`` 三列；
        * ``mpt_net`` : MultiPeriodPortfolio，由每折净收益重建，可直接
          ``summary()`` 取净口径指标。注意其中每折只有 1 个合成资产，
          ``Avg nb of Assets`` 无意义，只看收益/风险指标。

    Notes
    -----
    成本在折首日按 ``(1-cost)*(1+ret)-1`` 扣；未提供摊到全折的选项，
    按“折首日一次扣”的确认口径执行。
    """
    legs = result["legs"]
    daily = result["daily"].copy()
    epochs = result["epochs"]

    buys, sells = _rebalance_notionals(legs)
    cost = buys * float(buy_cost) + sells * float(sell_cost)
    turnover = np.maximum(buys, sells)

    daily["cost"] = 0.0
    for k in range(len(legs)):
        mask = (daily["epoch"] == k) & (daily["day_in_epoch"] == 1)
        daily.loc[mask, "cost"] = cost[k]
    daily["ret_net"] = (1.0 - daily["cost"]) * (1.0 + daily["ret"]) - 1.0
    daily["net_global_net"] = (1.0 + daily["ret_net"]).cumprod()

    net_legs = []
    for k, leg in enumerate(legs):
        m = daily["epoch"] == k
        net_legs.append(Portfolio(
            X=pd.DataFrame({"net": daily.loc[m, "ret_net"].to_numpy(dtype=float)},
                           index=pd.DatetimeIndex(daily.loc[m, "date"])),
            weights=np.array([1.0]), compounded=True, name=leg.name))

    idx = pd.Index(epochs["entry"], name="entry")
    return {
        **result,
        "turnover": pd.Series(turnover, index=idx),
        "cost": pd.Series(cost, index=idx),
        "daily_net": daily,
        "mpt_net": MultiPeriodPortfolio(net_legs, compounded=True),
    }


# ---------------------------------------------------------------------------
# 汇总对比：SL 模拟 vs 基线（无止损，同循环同缓存）
# ---------------------------------------------------------------------------
def summarize_sl(result, baseline=None) -> pd.DataFrame:
    """核心指标对比表：行 = 场景（SL 模拟 / 无止损基线），列 = 绩效 + 调度统计。

    指标全部取自 mpt（MultiPeriodPortfolio, compounded=True）官方属性；
    调度统计取自 epochs 表（触发次数 / 搜索来源分布）。
    """
    def _row(res):
        mpt = res["mpt"]
        ep = res["epochs"]
        reasons = ep["exit_reason"].astype(str)
        src = ep["search_source"].astype(str)
        return {"年化收益": round(float(mpt.annualized_mean), 4),
                "年化夏普": round(float(mpt.annualized_sharpe_ratio), 4),
                "最大回撤": round(float(mpt.max_drawdown), 4),
                "期末净值": round(float(np.asarray(mpt.cumulative_returns, dtype=float)[-1]), 4),
                "epoch数": int(len(ep)),
                "止损次数": int(reasons.str.startswith("sl:").sum()),
                "到期换仓": int((reasons == "expired").sum()),
                "新搜索(fresh)": int((src == "fresh").sum()),
                "复用(fold)": int((src == "fold_reuse").sum()),
                "跳过重搜": int((src == "no_search").sum()),
                "交易起点": str(pd.Timestamp(ep["entry"].iloc[0]).date()),
                "交易终点": str(pd.Timestamp(ep["exit"].iloc[-1]).date())}

    rows = {"SL模拟": _row(result)}
    if baseline is not None:
        rows["无止损基线"] = _row(baseline)
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# 多模型预筛对比：逐参数 fit -> 资产列表汇总（并集 / 交集 / 选中频次）
# ---------------------------------------------------------------------------
def fresh_model(X, params_list, *, verbose=True) -> dict:
    """一组参数逐个 fit：汇总各模型的冻结头寸资产列表（并集/交集/频次）。

    用途：对候选参数列表（如 CSCV 空间选项或搜索赢家邻域）做“选股稳定性”
    体检——每个参数在截至数据末日的最近 train_size 天窗口 fit（与
    simulate_sl 决策日拟合同口径，直接复用 _fit_epoch_targets），给出每个
    模型的 asset 列表，并汇总全体模型间的交集、并集与逐资产被选中次数。

    Parameters
    ----------
    X : pd.DataFrame，与 WF+CPCV 同口径收益数据（DatetimeIndex 升序）
    params_list : list[dict]，每个元素为一组完整 pipeline 参数（契约同
        build_pipeline），示例：
        {'nondomin__min_n_assets': 55, 'nondomin__threshold': -0.5,
         'correlate__threshold': 0.1, 'extremes__k': 0.5,
         'nondomin__fitness_measures': 'mean-variance-avgdd-cvar',
         'train_size': 252}
    verbose : bool，打印逐模型摘要与汇总行

    Returns
    -------
    dict :
        models       : DataFrame 一行一个参数集（参数展开 + n_assets +
                       assets 列表）
        union        : list 任一模型选中的资产（升序）
        intersection : list 全体模型共同选中的资产（升序）
        counts       : DataFrame（index = 资产；count = 被选中次数；
                       share = 被选中比例；按 count 降序、同频按名称升序）
    """
    if not params_list:
        raise ValueError("params_list 为空")
    X = X.sort_index()
    n = len(X)
    records, sel_sets = [], []
    for i, params in enumerate(params_list):
        p = dict(params)
        ts = int(p["train_size"])
        if not 0 < ts <= n:
            raise ValueError(f"模型 {i}: train_size={ts} 超出可用数据范围 "
                             f"(1~{n})")
        assets, _ = _fit_epoch_targets(X, n - 1, p)
        sel_sets.append(set(assets))
        records.append({"model": i, **p, "n_assets": len(assets),
                        "assets": assets})
        if verbose:
            print(f"模型 {i}: train_size={ts} | 选中 {len(assets)} 只 | "
                  f"fitness={p.get('nondomin__fitness_measures')}")

    models = pd.DataFrame(records)
    all_assets = sorted(set().union(*sel_sets))
    count = pd.Series(0, index=all_assets, dtype=int)
    for s in sel_sets:
        count.loc[list(s)] += 1
    counts = pd.DataFrame({"count": count,
                           "share": (count / len(params_list)).round(4)})
    counts = counts.sort_values("count", ascending=False, kind="stable")

    common = set(sel_sets[0])
    for s in sel_sets[1:]:
        common &= s
    intersection = sorted(common)
    if verbose:
        print(f"[fresh_model] {len(params_list)} 个模型 | 并集 {len(all_assets)} 只"
              f" | 交集 {len(intersection)} 只")

    return {"models": models, "union": all_assets,
            "intersection": intersection, "counts": counts}


# ---------------------------------------------------------------------------
# CLI（冒烟/小预算；完整模拟请在 notebook 会话内复用已完成的 folds）
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="止损事件驱动模拟（冒烟自检）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="SL 配置文件路径")
    parser.add_argument("--n-trials", type=int, default=3, help="冒烟预算：内层 optuna trial 数")
    parser.add_argument("--tail-days", type=int, default=1500, help="只取数据尾部 N 天")
    parser.add_argument("--data", choices=("X", "X_net"), default="X", help="数据口径")
    parser.add_argument("--n-jobs", type=int, default=2, help="trial 级并行度")
    parser.add_argument("--cv-n-jobs", type=int, default=1, help="单 trial 内 CPCV 并行度")
    parser.add_argument("--dd-threshold", type=float, default=None,
                        help="覆盖 drawdown 条件阈值（冒烟触发止损路径用，如 -0.01）")
    args = parser.parse_args(argv)

    import walkforward_parameter_search as wfps
    from wf_cpcv_search import nested_adaptive_search

    X_all, X_net, info = wfps.load_data()
    X_use = X_net if args.data == "X_net" else X_all
    if args.tail_days:
        X_use = X_use.tail(args.tail_days)
    print(f"[smoke] 数据 {len(X_use)} 天 x {X_use.shape[1]} 列 | 口径={args.data}")

    cfg = load_sl_config(args.config)
    sk = {**cfg["search_kwargs"], "n_trials": args.n_trials,
          "n_jobs": args.n_jobs, "cv_n_jobs": args.cv_n_jobs}
    print(f"[smoke] 小预算嵌套搜索产 folds（n_trials={args.n_trials}）...")
    folds = nested_adaptive_search(X_use, space=cfg["space"], **sk)

    conds_cfg = [dict(c) for c in cfg["stop_loss"]["conditions"]]
    if args.dd_threshold is not None:
        for c in conds_cfg:
            if c.get("metric") == "drawdown":
                c["threshold"] = args.dd_threshold
    conditions = make_conditions(conds_cfg)

    overrides = {"n_trials": args.n_trials, "n_jobs": args.n_jobs, "cv_n_jobs": args.cv_n_jobs}
    print("\n[smoke] SL 模拟 ...")
    res = simulate_sl(X_use, folds=folds, cfg=cfg, conditions=conditions,
                      search_overrides=overrides)
    print("\n[smoke] 无止损基线（同循环同缓存）...")
    base = simulate_sl(X_use, folds=folds, cfg=cfg, conditions=[],
                       search_overrides=overrides)

    print("\n==== SL 模拟 vs 无止损基线 ====")
    print(summarize_sl(res, base).to_string())
    print("\n==== epochs ====")
    print(res["epochs"].to_string())
    print("\n==== triggers ====")
    print(res["triggers"].to_string())
    if res["warnings"]:
        print("\n[warn]")
        for w in res["warnings"]:
            print("  -", w)
    print("\n[smoke] 完成（热路径 vs Portfolio 属性自检已通过）")


if __name__ == "__main__":
    main()
