# -*- coding: utf-8 -*-
"""
產生〈島型反轉（六）出場組合〉的表格 HTML（基本版、每條主出場一張、獲利因子／日化PF 兩張矩陣）。

做法（用戶 2026-11-28：「省略 我要再另外寫一個 替換的文章」；2026-12-05：「做一個出場組合的文章，我記得有幾個組合是有比較大的優勢」）：
  替換＝拿掉持有 N 根，出場只剩「停損 #1～#4 ＋ 一條主出場」，先觸發者算；只有停損的替換會留下大量未平倉（見（四）），不列。
  每條主出場一張表 5 列：只用這條／4 種停損各疊一次。底色一律跟持有 20 根基本版比（（一）的主要基準）；
  頂部島型基本版只放總覽表、正文另外交代。#11（需要持有 N 根）、#13（單獨＝頂部島型基本版）不適用。

資料來源＝exit_stats.stats() 的「附錄：替換」組（island_exit_sweep.py --official，exact_stats 精確值、一次 half-up）。

執行：PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python _04_analysis/island/article/build_exit_combo_tables.py [--fill|--verify]
--fill：把文章裡的 {{T:<代號>}} 換成表格；--verify：文章裡每張表必須與重算的 HTML 逐字相同。
"""
import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

from _04_analysis.island.article.build_entry_tables import HEAD, fmt  # noqa: E402
from _04_analysis.island.article.build_exit_tables import ALONE, EXIT_NOTE, row, short, tds  # noqa: E402
from _04_analysis.island.article.exit_stats import NAMES, stats  # noqa: E402

SLUG = "island-reversal-exit-combo"
STOPS = ("lowclose", "islandlow", "gapfill", "time5")
MAINS = ("trail5", "trail10", "trail15", "trail20", "atr", "ma10", "gapdown")
BASE = ("持有 20 根", "基準")          # 底色基準


def version(main: str, stop: str = None) -> str:
    """exit_stats 替換組的版本名：「#7 回落 15%」或「#1 跌破島內最低收盤 ＋ #7 回落 15%」。"""
    return NAMES[main] if stop is None else f"{NAMES[stop]} ＋ {NAMES[main]}"


def base_table(df) -> str:
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    for group, name in (("持有 20 根", "持有 20 根"), ("頂部島型", "出現頂部島型")):
        out.append(f"<tr><td>{name}<br>＋ 成交金額 &gt; 1,000 萬</td>{tds(row(df, group, '基準'))}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def main_table(df, main: str) -> str:
    """一條主出場一張表：只用這條＋4 種停損各疊一次，底色跟持有 20 根基本版比。"""
    b = row(df, *BASE)
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    out.append(f"<tr><td>只用<br>{short(main)}</td>{tds(row(df, ALONE, version(main)), b)}</tr>")
    for stop in STOPS:
        out.append(f"<tr><td>{short(stop)}<br>＋ {short(main)}</td>{tds(row(df, ALONE, version(main, stop)), b)}</tr>")
    out.append("</tbody></table></div>")
    out.append(EXIT_NOTE)
    return "\n".join(out)


def matrix(df, col: str) -> str:
    """主出場 × 停損的矩陣（不上色）：一格一個 col 的值。"""
    head = ("<thead><tr><th>停利</th><th>不加停損</th>"
            + "".join(f"<th>＋ {short(s)}</th>" for s in STOPS) + "</tr></thead>")
    out = ['<div class="table-wrap"><table class="bt-table">', head, "<tbody>"]
    for main in MAINS:
        cells = [fmt(col, row(df, ALONE, version(main))[col])]
        cells += [fmt(col, row(df, ALONE, version(main, s))[col]) for s in STOPS]
        out.append(f"<tr><td>{short(main)}</td>{''.join(f'<td>{x}</td>' for x in cells)}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


TOP_N = 5


def top5_table(df) -> str:
    """獲利因子前五名：候選＝35 組替換＋持有 20 根／頂部島型兩種基本出場，底色跟持有 20 根比。

    用戶 2026-12-14：「第六篇就直接把前五名列出來。第七篇一樣要顯示」；（七）的蒙地卡羅
    （_04_analysis/island/island_montecarlo.py）取的是同一份名單。
    """
    cands = [(f"只用<br>{short(m)}", row(df, ALONE, version(m))) for m in MAINS]
    cands += [(f"{short(s)}<br>＋ {short(m)}", row(df, ALONE, version(m, s))) for m in MAINS for s in STOPS]
    cands += [("持有 20 根", row(df, *BASE)), ("出現頂部島型", row(df, "頂部島型", "基準"))]
    top = sorted(cands, key=lambda c: c[1]["獲利因子(PF)"], reverse=True)[:TOP_N]
    b = row(df, *BASE)
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    out += [f"<tr><td>{label}</td>{tds(r, b)}</tr>" for label, r in top]
    out.append("</tbody></table></div>")
    out.append(EXIT_NOTE)
    return "\n".join(out)


def render(df) -> dict:
    out = {"base": base_table(df), "pf": matrix(df, "獲利因子(PF)"), "dpf": matrix(df, "日化PF"),
           "top5": top5_table(df)}
    out.update({m: main_table(df, m) for m in MAINS})
    return out


def article_path() -> str:
    blog = os.environ.get("BLOG_DIR", os.path.join(_root, "..", "blog"))
    return os.path.normpath(os.path.join(blog, "site", "content", "posts", f"{SLUG}.md"))


def fill(df) -> str:
    """把文章裡的 {{T:代號}} 換成表格；剩下沒換到的佔位視為錯誤。"""
    path = article_path()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for key, htm in render(df).items():
        text = text.replace("{{T:" + key + "}}", htm)
    if "{{T:" in text:
        raise ValueError(f"{path} 還有沒替換的佔位")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def verify(df) -> int:
    with open(article_path(), encoding="utf-8") as f:
        text = f.read()
    bad = [k for k, htm in render(df).items() if htm not in text]
    for k in bad:
        print(f"✗ {k} 表格與重算不同")
    return len(bad)


def main() -> int:
    df = stats()
    if "--fill" in sys.argv:
        print(f"→ {fill(df)}")
        return 0
    if "--verify" in sys.argv:
        bad = verify(df)
        print("表格全部一致" if bad == 0 else f"共 {bad} 張不一致")
        return 1 if bad else 0
    for key, htm in render(df).items():
        print(f"=== {key} ===\n{htm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
