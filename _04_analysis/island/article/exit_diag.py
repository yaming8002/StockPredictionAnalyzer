# -*- coding: utf-8 -*-
"""
〈島型反轉（四）（五）（六）〉出場篇的補充檢查：停損看「虧損有沒有變小」、停利看「獲利有沒有變大」。

用戶 2026-12-06：「停損相關的 > 要確認是否有降低虧損；停利相關的 > 要確認是否有提升獲利」；
數字寫在正文、不另外放表（「那個表感覺沒有必要」「A方案」）。

每個版本算：
  分布：最大單筆虧損%、最差 5% 門檻（報酬率 P5）、最好 5% 門檻（P95）、報酬率 ≥ +20% 的筆數與佔比。
  配對：同一檔、同一天買進的交易跟基本版配成一對（stock_id＋buy_date），只看賣出日不同的那幾對＝出場被這條規則改掉的交易：
        改了之後報酬率比基本版高／低的比例、基本版原本是賺錢（毛報酬 > 0）的比例、平均差幾個百分點。
        出場提早後空出來接到的新進場配不到，不算在配對裡。
報酬率一律用毛報酬（賣價 ÷ 買價 − 1），同 12 欄裡「報酬率類用毛報酬」的口徑。

資料來源＝island_exit_sweep.py --official 的逐筆交易（exit_stats.stats() 的 tag 欄）。
執行：PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python _04_analysis/island/article/exit_diag.py
"""
import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import pandas as pd  # noqa: E402

from _02_strategy.base.vbt import common  # noqa: E402
from _04_analysis.island.article.exit_stats import SRC, stats  # noqa: E402

BIG_WIN = 20.0      # 「大賺」門檻：毛報酬 ≥ +20%
BIG_LOSS = -20.0    # 「大虧」門檻：毛報酬 ≤ −20%（用戶附註：「是否有避免大虧損的情況」）
# 最大單筆虧損不上文章：2026-12-06 查到最差幾筆是資料問題（0052 分割未還原 −86%、8476 價格來回跳），
# 改看 P5 與大虧筆數這種不會被少數幾筆決定的數字（資料修正交接模式 3）。


def load_trades(tag: str) -> pd.DataFrame:
    tr = common.read_result_csv(os.path.join(SRC, tag, f"single_island_{tag}_trades.csv"))
    tr = tr.copy()
    tr["ret"] = (pd.to_numeric(tr["sell_price"]) / pd.to_numeric(tr["buy_price"]) - 1) * 100
    return tr


def distribution(tr: pd.DataFrame) -> dict:
    ret = tr["ret"]
    return {"最大虧損%": ret.min(), "P5%": ret.quantile(0.05), "P95%": ret.quantile(0.95),
            "大賺筆數": int((ret >= BIG_WIN).sum()), "大賺佔比%": (ret >= BIG_WIN).mean() * 100,
            "大虧筆數": int((ret <= BIG_LOSS).sum()), "大虧佔比%": (ret <= BIG_LOSS).mean() * 100}


def matched(var: pd.DataFrame, base: pd.DataFrame) -> dict:
    """出場被改掉的配對交易：改了之後跟基本版比。"""
    keys = ["stock_id", "buy_date"]
    m = var[keys + ["sell_date", "ret"]].merge(base[keys + ["sell_date", "ret"]], on=keys, suffixes=("", "_base"))
    ch = m[m["sell_date"] != m["sell_date_base"]]
    if ch.empty:
        return {"改變筆數": 0, "較好%": float("nan"), "較差%": float("nan"), "原本賺%": float("nan"),
                "平均差": float("nan")}
    diff = ch["ret"] - ch["ret_base"]
    return {"改變筆數": len(ch), "改變佔比%": len(ch) / len(m) * 100,
            "較好%": (diff > 0).mean() * 100, "較差%": (diff < 0).mean() * 100,
            "原本賺%": (ch["ret_base"] > 0).mean() * 100, "平均差": diff.mean()}


ALONE = "附錄：替換"


def reference_of(group: str, version: str):
    """配對的比較對象：疊加版→同組基本版；只用一條→持有 20 根基本版；停損＋主出場→只用那條主出場（看加停損的差別）。"""
    if group != ALONE:
        return (group, "基準") if version != "基準" else None
    if " ＋ " in version:
        return ALONE, version.split(" ＋ ", 1)[1]
    return "持有 20 根", "基準"


def diag_table() -> pd.DataFrame:
    """每個版本一列：分布＋跟比較對象的配對比較（比較對象見 reference_of）。"""
    df = stats()
    cache = {}

    def trades_of(group: str, version: str) -> pd.DataFrame:
        if (group, version) not in cache:
            cache[(group, version)] = load_trades(df[(df["組"] == group) & (df["版本"] == version)].iloc[0]["tag"])
        return cache[(group, version)]

    rows = []
    for _, r in df.iterrows():
        tr = trades_of(r["組"], r["版本"])
        out = {"組": r["組"], "版本": r["版本"], **distribution(tr)}
        ref = reference_of(r["組"], r["版本"])
        if ref is not None:
            out["對照"] = " ／ ".join(ref)
            out.update(matched(tr, trades_of(*ref)))
        rows.append(out)
    return pd.DataFrame(rows)


def main() -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 20)
    t = diag_table()
    print(t.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
