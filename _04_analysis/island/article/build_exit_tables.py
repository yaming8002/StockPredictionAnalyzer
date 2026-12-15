# -*- coding: utf-8 -*-
"""
產生〈島型反轉（四）停損出場〉〈島型反轉（五）停利出場〉的表格 HTML（基本版、每條出場規則一張、各篇總表）。

做法（用戶 2026-11-28）：
  「都是可成交，混合就好也就是疊加都可以，40跟著個不要」；
  「20日語10都是屬於相同邏輯的策略，且20日大多優於10日……10 日就不做」；
  「假設有個篩選 回落 20%，在這個章節需要產出三個欄位分別是 1. 回落 20% 2. 20日+ 回落 20% 3. 島型高 + 回落 20%」；
  「看能不能出場也改成2篇」。
  → 每條規則一張表，最多三列：規則單獨當出場（替換）／持有 20 根＋規則／頂部島型＋規則，先觸發者算；只用可成交格。
    #11 站上 MA10 後跌破出 依定義需要持有 N 根、#13 頂部島型 單獨就是基本版 → 這兩條只有持有 20 根那列。
    底色：持有 20 根列跟持有 20 根基本版比、頂部島型列跟頂部島型基本版比；單獨那列不屬於任何基本版，不上色。
    停損＋移動停利的替換組合放不進三列結構，另成〈島型反轉（六）〉（build_exit_combo_tables.py）。
  2026-12-06 依主軸重分（用戶：「停損相關的 > 要確認是否有降低虧損；停利相關的 > 要確認是否有提升獲利」）：
    （四）只收停損 #1～#4，且不放「只用這條」列——只用停損時賺錢的部位沒有出場、只賣得掉虧損的部位，
    期末未平倉 9%～71%，回答不了「虧損有沒有變小」（數字留在 reference，正文一句交代）；
    （五）收移動停利、均線，加上向下跳空、頂部島型（轉弱訊號出場，用戶同意歸停利）。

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

from _04_analysis.island.article.build_entry_tables import HEAD, NOTE, PAINT, fmt, half_up, nd_of, span  # noqa: E402
from _04_analysis.island.article.exit_stats import COLS, NAMES, stats  # noqa: E402

# 2026-12-08 用戶：停損篇看的就是虧損有沒有變小，虧損平均%要上底色（「方案2」「就從這份文件開始」）。
# 從（四）起出場篇六欄上色，虧損平均%變淺（數值較大、較接近 0）＝粉紅；（一）～（三）已上線不追溯。
EXIT_PAINT = PAINT + ("虧損平均%",)
EXIT_NOTE = NOTE.replace("勝率%、獲利平均%、中位數%、期望值、獲利因子 五欄",
                         "勝率%、獲利平均%、虧損平均%、中位數%、期望值、獲利因子 六欄")


def cell_class(col: str, v, b) -> str:
    """跟比較對象比：數值較大＝up（虧損平均%是負數，較大＝虧得較少）。"""
    if col not in EXIT_PAINT:
        return ""
    a, bb = half_up(v, nd_of(col)), half_up(b, nd_of(col))
    return "up" if a > bb else ("down" if a < bb else "")

SLUGS = {4: "island-reversal-exit", 5: "island-reversal-exit-2"}
# 兩篇各放哪些規則：（四）停損，（五）停利（移動停利、均線、轉弱訊號）
ARTICLE_RULES = {4: ("lowclose", "islandlow", "gapfill", "time5"),
                 5: ("trail5", "trail10", "trail15", "trail20", "atr", "ma10", "gapdown")}
# 2026-12-08 用戶「有沒有多於無效的測試」→（五）拿掉三處（逐筆比對：同檔同買同賣日的交易佔比）：
#   #13 頂部島型疊在持有 20 根上：基本版就是頂部島型，用戶「這個完全與 出現頂部島型 有像似的概念沒有意義」；
#   #11 站上 MA10 後跌破出：生效率 99%，跟持有 20 根＋跌破 MA10 有 82% 交易完全相同，且頂部島型沒有時間上限可改；
#   頂部島型＋#12 向下跳空：跟只用向下跳空 100% 相同（頂部島型的第二個缺口本身就是向下跳空）→ 見 groups_of。
# 回測仍照跑（island_exit_sweep.py 不動），數字留在 reference。
SAME_AS_ALONE_ON_TOP = ("gapdown",)   # 疊在頂部島型上＝只用這條，不另列
# 不放「只用這條」列的篇（停損單獨當出場只賣得掉虧損的部位，見上方說明）
NO_ALONE_ARTICLES = (4,)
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


def show_alone(rule: str, art: int) -> bool:
    """這篇的表要不要放「只用這條」列。"""
    return has_alone(rule) and art not in NO_ALONE_ARTICLES


def groups_of(rule: str) -> tuple:
    """這條規則疊在哪些基本出場上。"""
    return BASES if has_alone(rule) and rule not in SAME_AS_ALONE_ON_TOP else BASES[:1]


def base_table(df) -> str:
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    for group, name in BASES:
        out.append(f"<tr><td>{name}<br>＋ 成交金額 &gt; 1,000 萬</td>{tds(row(df, group, '基準'))}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def rule_table(df, rule: str, art: int) -> str:
    """一條規則一張表：單獨（不上色）／持有 20 根＋（跟持有 20 根比）／頂部島型＋（跟頂部島型比）。"""
    out = ['<div class="table-wrap"><table class="bt-table">', HEAD, "<tbody>"]
    if show_alone(rule, art):
        out.append(f"<tr><td>只用<br>{short(rule)}</td>{tds(row(df, ALONE, NAMES[rule]))}</tr>")
    for group, name in groups_of(rule):
        r, b = row(df, group, "＋ " + NAMES[rule]), row(df, group, "基準")
        out.append(f"<tr><td>{name}<br>＋ {short(rule)}</td>{tds(r, b)}</tr>")
    out.append("</tbody></table></div>")
    out.append(EXIT_NOTE)
    return "\n".join(out)


def summary_table(df, rules, art: int) -> str:
    """總表：各規則單獨／疊持有 20 根／疊頂部島型的獲利因子＋頂部島型那組的日化PF＋比基本版高的個數＋生效率（不上色）。
    不放「只用這條」列的篇（NO_ALONE_ARTICLES），總表也不放那一欄。"""
    alone = art not in NO_ALONE_ARTICLES
    head = ("<thead><tr><th>出場規則</th>" + ("<th>只用<br>這條</th>" if alone else "")
            + "<th>持有<br>20 根＋</th><th>頂部<br>島型＋</th>"
            "<th>頂部島型＋<br>日化PF</th><th>比基本版高</th><th>生效率%</th></tr></thead>")
    out = ['<div class="table-wrap"><table class="bt-table">', head, "<tbody>"]
    pf = "獲利因子(PF)"
    cells = (["—"] if alone else []) + [fmt(pf,row(df, g, "基準")[pf]) for g, _ in BASES] + \
        [fmt("日化PF", row(df, "頂部島型", "基準")["日化PF"])]
    out.append(f"<tr><td><b>基本版</b></td>{''.join(f'<td>{x}</td>' for x in cells)}<td>—</td><td>—</td></tr>")
    for rule in rules:
        groups = [g for g, _ in groups_of(rule)]
        cells = ([fmt(pf, row(df, ALONE, NAMES[rule])[pf]) if has_alone(rule) else "—"] if alone else [])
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
    out = {"base": base_table(df), "summary": summary_table(df, ARTICLE_RULES[art], art)}
    out.update({r: rule_table(df, r, art) for r in ARTICLE_RULES[art]})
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
