"""
〈島型反轉〉出場篇：讀 island_exit_sweep.py --official 的逐筆交易，算通用回測表 12 欄（同 build_entry_tables 的
exact_stats 口徑，文章表格與 reference 用同一份數字），另附未平倉率、停損／主出場生效率與剔除標記。

分組（用戶 2026-11-28：「都是可成交，混合就好也就是疊加都可以，40跟著個不要」）：
  持有 10 根／持有 20 根／頂部島型三種基本出場各自一組：基準 ＋ 疊一條停損 #1～#4 ＋ 疊一條主出場；
  附錄：替換（拿掉持有 N 根，停損 × 主出場，不含頂部島型那幾組——已在頂部島型組）。

執行：python _04_analysis/island/article/exit_stats.py [--csv 輸出路徑]
"""
import argparse
import json
import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import pandas as pd  # noqa: E402

from _02_strategy.base.vbt import common  # noqa: E402
from _02_strategy.island_strategy.island_exit_sweep import OPEN_MAX, build_jobs  # noqa: E402
from _02_strategy.island_strategy.single_island_strategy import RESULT_DIR, variant_tag  # noqa: E402
from _03_multi_strategy.base.fast_multi import EXACT, exact_stats  # noqa: E402

SRC = os.path.join(RESULT_DIR, "single_island_exit_official")
COLS = ["交易次數", "勝率%", "平均持有天", "獲利平均%", "虧損平均%", "中位數%", "期望值", "日均獲利(元)",
        "獲利因子(PF)", "日化PF", "總獲利(萬)"]
NAMES = {"lowclose": "#1 跌破島內最低收盤", "islandlow": "#2 跌破島底", "gapfill": "#3 回補缺口",
         "time5": "#4 5 根沒漲過買價", "trail5": "#5 回落 5%", "trail10": "#6 回落 10%",
         "trail15": "#7 回落 15%", "trail20": "#8 回落 20%", "atr": "#9 ATR 3 倍", "ma10": "#10 跌破 MA10",
         "ma10switch": "#11 站上 MA10 後跌破出", "gapdown": "#12 向下跳空", "topisland": "#13 頂部島型"}


def group_label(hold, stop, exit_rule, replace) -> tuple:
    """回傳 (組名, 版本名)；頂部島型組＝替換且出場含 topisland。"""
    parts = (exit_rule or "").split("+")
    keep = [p for p in parts if p and not (replace and p == "topisland")]   # 頂部島型組的 topisland 是基準本身
    added = [NAMES[p] for p in ([stop] if stop else []) + keep]
    if replace and "topisland" in parts:
        return "頂部島型", ("基準" if not added else "＋ " + " ＋ ".join(added))
    if replace:
        return "附錄：替換", " ＋ ".join(added)
    return f"持有 {hold} 根", ("基準" if not added else "＋ " + " ＋ ".join(added))


def stats() -> pd.DataFrame:
    rows = []
    for hold, stop, exit_rule, replace in build_jobs(official=True):
        tag = (f"h{hold}_liq1000" if not (stop or exit_rule or replace)
               else variant_tag(hold, True, stop, exit_rule, replace))
        folder = os.path.join(SRC, tag)
        tr = common.read_result_csv(os.path.join(folder, f"single_island_{tag}_trades.csv"))
        exs = exact_stats(tr)
        with open(os.path.join(folder, "diag.json"), encoding="utf-8") as f:
            dg = json.load(f)
        group, name = group_label(hold, stop, exit_rule, replace)
        n = int((pd.to_numeric(tr["real_pnl"], errors="coerce").fillna(0) != 0).sum())
        rows.append({"組": group, "版本": name, "tag": tag, "交易次數": n,
                     **{c: exs[c + EXACT] for c in COLS if c != "交易次數"},
                     "未平倉%": dg["open_at_end"] / dg["entries"] * 100 if dg["entries"] else 0.0,
                     "停損生效%": dg["exit_stop"] / dg["exits"] * 100 if dg["exits"] else 0.0,
                     "主出場生效%": dg["exit_main"] / dg["exits"] * 100 if dg["exits"] else 0.0})
    df = pd.DataFrame(rows)
    df["剔除"] = df["未平倉%"] > OPEN_MAX * 100
    return df


def markdown(df: pd.DataFrame) -> str:
    out = []
    for group in dict.fromkeys(df["組"]):
        sub = df[df["組"] == group]
        out.append(f"\n### {group}\n")
        out.append("| 版本 | " + " | ".join(COLS) + " | 未平倉% | 停損生效% | 主出場生效% | 剔除 |")
        out.append("|" + "---|" * (len(COLS) + 5))
        for _, r in sub.iterrows():
            cells = [f"{r['交易次數']:,}", f"{r['勝率%']:.1f}", f"{r['平均持有天']:.0f}", f"{r['獲利平均%']:.1f}",
                     f"{r['虧損平均%']:.1f}", f"{r['中位數%']:.1f}", f"{r['期望值']:.0f}", f"{r['日均獲利(元)']:.1f}",
                     f"{r['獲利因子(PF)']:.3f}", f"{r['日化PF']:.3f}", f"{r['總獲利(萬)']:,.0f}",
                     f"{r['未平倉%']:.1f}", f"{r['停損生效%']:.1f}", f"{r['主出場生效%']:.1f}",
                     "✗" if r["剔除"] else ""]
            out.append(f"| {r['版本']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="另存完整數字（未四捨五入）")
    a = ap.parse_args()
    df = stats()
    if a.csv:
        df.to_csv(a.csv, index=False, encoding="utf-8-sig")
    print(markdown(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
