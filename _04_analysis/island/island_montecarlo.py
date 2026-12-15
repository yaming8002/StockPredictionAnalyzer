# -*- coding: utf-8 -*-
"""
〈島型反轉（七）〉挑選組合與蒙地卡羅壓測（分析段，不跑回測）
================================================================
讀 island_exit_sweep.py --official 已存下的逐筆交易，取（六）候選（35 組停損×停利替換＋持有 20 根／頂部島型
兩種基本出場）裡獲利因子前五名，各做蒙地卡羅（用戶 2026-12-14：「只從（六）的出場挑」「只看獲利因子」）。

口徑與〈雙底（八）〉`_04_analysis/double_bottom/double_bottom_montecarlo.py` 一致（用戶 2026-12-14：「用抽後放回」）：
- 部署總筆數區間 T：每個交易日約 3–4 筆 × 5,949 個交易日 → [17,847, 23,796]；歷史筆數不足下限 → T＝歷史筆數，
  一樣有放回（島型五組都不足下限）。
- 每組 10,000 條路徑；起始 100 萬、每筆固定投入約 1 萬（逐筆 real_pnl 本身就是 1 萬部位的淨損益）、定額累加不複利；
  破產＝權益過程曾跌破 50 萬。
- 每條路徑存滿整列：通用 12 欄（同 fast_multi.exact_stats：排除淨損益 0、報酬率用毛報酬、天數用日曆天）
  ＋期末資金／CAGR／MDD／最大連敗／破產，最後彙整中位數、P5、P95（backtest 規則「MC 每次都存滿整列」）。
  analyze_vbt.monte_carlo 只回傳彙總值、拿不到每條路徑抽到哪些交易，所以這裡自己抽；另以它跑一次期末資金分布當交叉核對。

執行：PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python _04_analysis/island/island_montecarlo.py
輸出（RESULT_DIR/single_island_exit_official/）：
  _mc_top5_paths.parquet   每組 × 每條路徑一列
  _mc_top5_summary.csv     每組 × 每欄的中位數／P5／P95，並附歷史原順序實際值
"""
import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _02_strategy.base.vbt import common  # noqa: E402
from _02_strategy.island_strategy.single_island_strategy import RESULT_DIR  # noqa: E402
from _03_multi_strategy.base.fast_multi import EXACT, exact_stats  # noqa: E402
from _04_analysis.analyze_vbt import monte_carlo  # noqa: E402

SRC = os.path.join(RESULT_DIR, "single_island_exit_official")
# （六）候選池的 37 個 tag：35 組替換＋兩種基本出場
STOPS = ("none", "lowclose", "islandlow", "gapfill", "time5")
MAINS = ("trail5", "trail10", "trail15", "trail20", "atr", "ma10", "gapdown")
POOL = ([f"rep__{s}__{m}_liq1000" for m in MAINS for s in STOPS]
        + ["h20_liq1000", "rep__none__topisland_liq1000"])
TOP_N = 5
PATHS = 10_000
CHUNK = 250                       # 一次算幾條路徑（250 × ~1 萬筆 ≈ 250 萬格，記憶體小）
INIT_CASH = 1_000_000.0
RUIN_LEVEL = INIT_CASH * 0.5
YEARS = 24                        # 2002-01-01 ～ 2025-12-31
TRADING_DAYS = 5_949
T_LOW, T_HIGH = TRADING_DAYS * 3, TRADING_DAYS * 4
SEED = 42
COLS = ["交易次數", "勝率%", "平均持有天", "獲利平均%", "虧損平均%", "中位數%", "期望值", "日均獲利(元)",
        "獲利因子(PF)", "日化PF", "總獲利(萬)"]
EXTRA = ["期末資金(萬)", "CAGR%", "MDD%", "最大連敗", "破產"]
OUT_PATHS = os.path.join(SRC, "_mc_top5_paths.parquet")
OUT_SUMMARY = os.path.join(SRC, "_mc_top5_summary.csv")


def load_trades(tag: str) -> pd.DataFrame:
    return common.read_result_csv(os.path.join(SRC, tag, f"single_island_{tag}_trades.csv"))


def rank_pool() -> pd.DataFrame:
    """候選池逐組算精確 12 欄，依獲利因子由高到低排。"""
    rows = []
    for tag in POOL:
        tr = load_trades(tag)
        exs = exact_stats(tr)
        n = int((pd.to_numeric(tr["real_pnl"], errors="coerce").fillna(0) != 0).sum())
        rows.append({"tag": tag, "交易次數": n, **{c: exs[c + EXACT] for c in COLS if c != "交易次數"}})
    return pd.DataFrame(rows).sort_values("獲利因子(PF)", ascending=False, ignore_index=True)


def max_loss_streak(loss: np.ndarray) -> np.ndarray:
    """每列（路徑）最長連續虧損筆數；loss 為 bool 矩陣。"""
    out = np.empty(loss.shape[0], dtype=np.int64)
    for i, row in enumerate(loss):
        # 以 0 包夾後找 True 區段的起訖，區段長度取最大
        padded = np.concatenate(([0], row.view(np.int8), [0]))
        edges = np.flatnonzero(np.diff(padded))
        out[i] = int((edges[1::2] - edges[::2]).max()) if edges.size else 0
    return out


def path_stats(pnl: np.ndarray, rate: np.ndarray, days: np.ndarray) -> dict:
    """一批路徑（列＝路徑、欄＝抽到的第幾筆）的通用 12 欄＋期末／CAGR／MDD／連敗／破產，口徑同 exact_stats。"""
    nz = pnl != 0                                   # 12 欄排除淨損益 0 的交易
    win, lose = pnl > 0, pnl < 0
    n = nz.sum(axis=1)
    win_sum = np.where(win, pnl, 0).sum(axis=1)
    lose_sum = -np.where(lose, pnl, 0).sum(axis=1)
    per_day = pnl / days
    pd_win = np.where(per_day > 0, per_day, 0).sum(axis=1)
    pd_lose = -np.where(per_day < 0, per_day, 0).sum(axis=1)
    total = pnl.sum(axis=1)
    rate_nz = np.where(nz, rate, np.nan)
    equity = INIT_CASH + np.cumsum(pnl, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.full((pnl.shape[0], 1), INIT_CASH), equity], axis=1), axis=1)[:, 1:]
    final = equity[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "交易次數": n,
            "勝率%": win.sum(axis=1) / n * 100,
            "平均持有天": np.where(nz, days, 0).sum(axis=1) / n,
            "獲利平均%": np.nanmean(np.where(win, rate, np.nan), axis=1),
            "虧損平均%": np.nanmean(np.where(lose, rate, np.nan), axis=1),
            "中位數%": np.nanmedian(rate_nz, axis=1),
            "期望值": total / n,
            "日均獲利(元)": total / np.where(nz, days, 0).sum(axis=1),
            "獲利因子(PF)": win_sum / lose_sum,
            "日化PF": pd_win / pd_lose,
            "總獲利(萬)": total / 10_000,
            "期末資金(萬)": final / 10_000,
            "CAGR%": np.where(final > 0, ((np.maximum(final, 1e-9) / INIT_CASH) ** (1 / YEARS) - 1) * 100, -100.0),
            "MDD%": ((peak - equity) / peak).max(axis=1) * 100,
            "最大連敗": max_loss_streak(lose),
            "破產": equity.min(axis=1) < RUIN_LEVEL,
        }


def simulate(tr: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """一組交易跑 PATHS 條有放回抽樣路徑，回傳每條路徑一列。"""
    pnl = pd.to_numeric(tr["real_pnl"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rate = ((tr["sell_price"] - tr["buy_price"]) / tr["buy_price"] * 100).to_numpy(dtype=np.float64)
    days = (pd.to_datetime(tr["sell_date"]) - pd.to_datetime(tr["buy_date"])).dt.days.to_numpy(dtype=np.float64)
    if (days[pnl != 0] <= 0).any():
        raise ValueError("有淨損益非 0、持有日曆天 ≤ 0 的交易，日均獲利／日化PF 無法計算")
    n = len(pnl)
    parts = []
    for start in range(0, PATHS, CHUNK):
        size = min(CHUNK, PATHS - start)
        if n < T_LOW:
            draws = n                                  # 不足部署下限：T＝歷史筆數，不硬灌
            idx = rng.integers(0, n, size=(size, draws))
            part = path_stats(pnl[idx], rate[idx], days[idx])
        else:                                          # 每條路徑長度不同，逐條算
            rows = []
            for _ in range(size):
                idx = rng.integers(0, n, size=(1, int(rng.integers(T_LOW, T_HIGH + 1))))
                rows.append(pd.DataFrame(path_stats(pnl[idx], rate[idx], days[idx])))
            parts.append(pd.concat(rows, ignore_index=True))
            continue
        parts.append(pd.DataFrame(part))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "路徑", np.arange(PATHS))
    return out


def actual_row(tr: pd.DataFrame) -> dict:
    """歷史原順序的實際值：12 欄＋原順序累加的期末／CAGR／MDD／連敗／破產（交易依賣出日排序）。"""
    t = tr.sort_values(["sell_date", "buy_date", "stock_id"], kind="mergesort")
    pnl = pd.to_numeric(t["real_pnl"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[None, :]
    rate = ((t["sell_price"] - t["buy_price"]) / t["buy_price"] * 100).to_numpy(dtype=np.float64)[None, :]
    days = (pd.to_datetime(t["sell_date"]) - pd.to_datetime(t["buy_date"])).dt.days.to_numpy(dtype=np.float64)[None, :]
    return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in path_stats(pnl, rate, days).items()}


def main() -> int:
    ranked = rank_pool()
    print("候選池（獲利因子排序，前 8）：")
    print(ranked.head(8).to_string(index=False))
    top = ranked.head(TOP_N)
    rng = np.random.default_rng(SEED)
    all_paths, summary = [], []
    for rank, tag in enumerate(top["tag"], start=1):
        tr = load_trades(tag)
        sim = simulate(tr, rng)
        sim.insert(0, "名次", rank)
        sim.insert(1, "tag", tag)
        all_paths.append(sim)
        act = actual_row(tr)
        # 逐路徑統計是自寫的向量版：用歷史原順序跟共用 exact_stats 逐欄對過，不一致就停
        ref = top.iloc[rank - 1]
        bad = [c for c in COLS if not np.isclose(float(act[c]), float(ref[c]), rtol=1e-9, atol=1e-9)]
        if bad:
            raise RuntimeError(f"{tag} 的 path_stats 與 exact_stats 不一致：{bad}")
        check = monte_carlo(tr, initial_cash=INIT_CASH, n_sims=PATHS, ruin_ratio=0.5, seed=SEED,
                            t_low=T_LOW, t_high=T_HIGH)
        for col in COLS + EXTRA:
            s = sim[col].astype(float)
            summary.append({"名次": rank, "tag": tag, "欄": col, "歷史實際": float(act[col]),
                            "中位數": float(s.median()), "P5": float(s.quantile(0.05)), "P95": float(s.quantile(0.95))})
        print(f"#{rank} {tag}：歷史 {len(tr):,} 筆｜期末資金中位 {sim['期末資金(萬)'].median():,.1f} 萬"
              f"（analyze_vbt 核對 {check['最終資金_中位'] / 10_000:,.1f} 萬）｜破產 {sim['破產'].mean() * 100:.2f}%")
    pd.concat(all_paths, ignore_index=True).to_parquet(OUT_PATHS, index=False)
    pd.DataFrame(summary).to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"輸出：{OUT_PATHS}\n      {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
