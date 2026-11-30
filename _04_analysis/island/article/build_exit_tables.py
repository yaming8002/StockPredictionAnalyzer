# -*- coding: utf-8 -*-
"""
產生〈島型反轉（四）（五）出場的優化（上）（下）〉的表格 HTML（基本版、每條出場規則一張、各篇總表）。

做法（用戶 2026-11-28）：
  「都是可成交，混合就好也就是疊加都可以，40跟著個不要」；
  「20日語10都是屬於相同邏輯的策略，且20日大多優於10日……10 日就不做」；
  「假設有個篩選 回落 20%，在這個章節需要產出三個欄位分別是 1. 回落 20% 2. 20日+ 回落 20% 3. 島型高 + 回落 20%」；
  「看能不能出場也改成2篇」。
  → 每條規則一張表，最多三列：規則單獨當出場（替換）／持有 20 根＋規則／頂部島型＋規則，先觸發者算；只用可成交格。
    #11 站上 MA10 後跌破出 依定義需要持有 N 根、#13 頂部島型 單獨就是基本版 → 這兩條只有持有 20 根那列。
    底色：持有 20 根列跟持有 20 根基本版比、頂部島型列跟頂部島型基本版比；單獨那列不屬於任何基本版，不上色。
    停損＋移動停利的替換組合放不進三列結構，只留在 reference（2026-11-28_island_exit_official.md）。

資料來源＝exit_stats.stats()（island_exit_sweep.py --official 的逐筆交易，exact_stats 精確值、一次 half-up）。
位數與底色規則同 build_entry_tables（共用 fmt／cell_class）。

執行：PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python _04_analysis/island/article/build_exit_tables.py [4|5] [--fill|--verify]
--fill：把文章裡的 {{T:<代號>}} 換成表格；--verify：文章裡每張表必須與重算的 HTML 逐字相同。
"""
import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import pandas as pd  # noqa: E402

from _04_analysis.island.article.build_entry_tables import HEAD, NOTE, cell_class, fmt, half_up, span  # noqa: E402
from _04_analysis.island.article.exit_stats import COLS, NAMES, stats  # noqa: E402

SLUGS = {4: "island-reversal-exit", 5: "island-reversal-exit-2"}
# 兩篇各放哪些規則：（四）停損與跳空類（跟島型本身的價位、缺口有關），（五）移動停利與均線
ARTICLE_RULES = {4: ("lowclose", "islandlow", "gapfill", "time5", "gapdown", "topisland"),
                 5: ("trail5", "trail10", "trail15", "trail20", "atr", "ma10", "ma10switch")}
STOPS = ("lowclose", "islandlow", "gapfill", "time5")
BASES = (("持有 20 根", "持有 20 根"), ("頂部島型", "出現頂部島型"))
ALONE = "附錄：替換"            # exit_stats 的組名：拿掉持有 N 根、只剩這條規則


def row(df, group: str, version: str):
    hit = df[(df["組"] == group) & (df["版本"] == version)]
    if len(hit) != 1:
        raise KeyError(f"找不到 {group}／{version}")
    return hit.iloc[0]


def tds(r, b=None) -> str:
    out = []
    for c in COLS:
        cls = cell_class(c, r[c], b[c]) if b is not None else ""
        out.append(f'<td class="{cls}">{fmt(c, r[c])}</td>' if cls else f"<td>{fmt(c, r[c])}</td>")
    return "".join(out)


def short(rule: str) -> str:
    """「#7 回落 15%」→「回落 15%」（表格首欄不放編號）。"""
    return NAMES[rule][NAMES[rule].index(" ") + 1:]


def has_alone(rule: str) -> bool:
    # ma10switch 需要持有 N 根；topisland 單獨＝頂部島型基本版
    return rule not in ("ma10switch", "topisland")


def groups_of(rule: str) -> tuple:
    """這條規則疊在哪些基本出場上。"""
    return BASES if has_alone(rule) else BASES[:1]


def base_table(df) -> str:
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    for group, name in BASES:
        out.append(f"<tr><td>{name}<br>＋ 成交金額 &gt; 1,000 萬</td>{tds(row(df, group, '基準'))}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def rule_table(df, rule: str) -> str:
    """一條規則一張表：單獨（不上色）／持有 20 根＋（跟持有 20 根比）／頂部島型＋（跟頂部島型比）。"""
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    if has_alone(rule):
        out.append(f"<tr><td>只用<br>{short(rule)}</td>{tds(row(df, ALONE, NAMES[rule]))}</tr>")
    for group, name in groups_of(rule):
        r, b = row(df, group, "＋ " + NAMES[rule]), row(df, group, "基準")
        out.append(f"<tr><td>{name}<br>＋ {short(rule)}</td>{tds(r, b)}</tr>")
    out.append("</tbody></table></div>")
    out.append(NOTE)
    return "\n".join(out)


def summary_table(df, rules) -> str:
    """總表：各規則單獨／疊持有 20 根／疊頂部島型的獲利因子＋頂部島型那組的日化PF＋比基本版高的個數＋生效率（不上色）。"""
    head = ("<thead><tr><th>出場規則</th><th>只用<br>這條</th><th>持有<br>20 根＋</th><th>頂部<br>島型＋</th>"
            "<th>頂部島型＋<br>日化PF</th><th>比基本版高</th><th>生效率%</th></tr></thead>")
    out = ['<div class="table-wrap"><table class="bt-table">', head, "<tbody>"]
    pf = "獲利因子(PF)"
    cells = ["—"] + [fmt(pf, row(df, g, "基準")[pf]) for g, _ in BASES] + \
        [fmt("日化PF", row(df, "頂部島型", "基準")["日化PF"])]
    out.append(f"<tr><td><b>基本版</b></td>{''.join(f'<td>{x}</td>' for x in cells)}<td>—</td><td>—</td></tr>")
    for rule in rules:
        groups = [g for g, _ in groups_of(rule)]
        cells = [fmt(pf, row(df, ALONE, NAMES[rule])[pf]) if has_alone(rule) else "—"]
        ups, effs = 0, []
        for g, _ in BASES:
            if g not in groups:
                cells.append("—")
                continue
            r, b = row(df, g, "＋ " + NAMES[rule]), row(df, g, "基準")
            cells.append(fmt(pf, r[pf]))
            ups += half_up(r[pf], 3) > half_up(b[pf], 3)
            # 頂部島型組的「主出場」同時含頂部島型本身，分不出疊上那條的比例 → 主出場類只用持有 20 根那組
            if rule in STOPS or g != "頂部島型":
                effs.append(r["停損生效%"] if rule in STOPS else r["主出場生效%"])
        top = row(df, "頂部島型", "＋ " + NAMES[rule])["日化PF"] if "頂部島型" in groups else None
        cells.append(fmt("日化PF", top) if top is not None else "—")
        tail = f"<td>{ups}／{len(groups)}</td><td>{span(min(effs), max(effs), 0)}</td>"
        out.append(f"<tr><td>{NAMES[rule]}</td>{''.join(f'<td>{x}</td>' for x in cells)}{tail}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def render(df, art: int) -> dict:
    out = {"base": base_table(df), "summary": summary_table(df, ARTICLE_RULES[art])}
    out.update({r: rule_table(df, r) for r in ARTICLE_RULES[art]})
    return out


def article_path(art: int) -> str:
    blog = os.environ.get("BLOG_DIR", os.path.join(_root, "..", "blog"))
    return os.path.normpath(os.path.join(blog, "site", "content", "posts", f"{SLUGS[art]}.md"))


def fill(df, art: int) -> str:
    """把文章裡的 {{T:代號}} 換成表格；剩下沒換到的佔位視為錯誤。"""
    path = article_path(art)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for key, htm in render(df, art).items():
        text = text.replace("{{T:" + key + "}}", htm)
    if "{{T:" in text:
        raise ValueError(f"{path} 還有沒替換的佔位")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def verify(df, art: int) -> int:
    with open(article_path(art), encoding="utf-8") as f:
        text = f.read()
    bad = [k for k, htm in render(df, art).items() if htm not in text]
    for k in bad:
        print(f"✗ （{art}）{k} 表格與重算不同")
    return len(bad)


def main() -> int:
    which = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [4, 5]
    df = stats()
    if "--fill" in sys.argv:
        for art in which:
            print(f"→ {fill(df, art)}")
        return 0
    if "--verify" in sys.argv:
        bad = sum(verify(df, art) for art in which)
        print("表格全部一致" if bad == 0 else f"共 {bad} 張不一致")
        return 1 if bad else 0
    for art in which:
        for key, htm in render(df, art).items():
            print(f"=== （{art}）{key} ===\n{htm}")
    return 0


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    sys.exit(main())
