"""
vbt 策略套件 common — 各策略共用的低階工具
================================================

只放「與引擎無關」的純函式與跨策略共用常數：台股費率 / tick 進位、精確費用重建、
欄位驗證、summary 組裝，以及標準回測區間、資料品質排除集（GLITCH）等全策略共用口徑。
策略基底（single）以「呼叫這些函式」共用，不靠類別繼承。
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

# 台股費率
COMMISSION = 0.001425      # 手續費率
DUES = 0.003               # 證交稅（賣方）
MIN_COMMISSION = 20.0      # 單筆最低手續費

# 統一小寫欄位（與資料層約定一致）
OHLCV = ("open", "high", "low", "close", "volume")

# 標準回測區間：後續測試一律以此為主；策略檔可用 --start/--end 覆蓋。
# 起點 2002 而非資料起點（2000-10）或 2001：指標本身需要暖身期才算得準（MA200 就要 200 根、
# MACD 12/26/9 也要數十根），起點壓在資料開頭會拿半成品的指標值產生訊號。掐掉 2000 殘月與 2001
# 這段暖身期，等指標穩定後再開始計算交易；尾端同理掐掉 2026 未滿年。
# 全策略共用單一定義，勿在各策略檔另立第二份。
DEFAULT_START = "2002-01-01"
DEFAULT_END = "2025-12-31"

# ── 回測母體（2026-12-04 起所有回測的唯一定義，母體 2,143 檔）──────────────────
# 用戶 2026-12-04：「只要是回測都是 2,143」。OPS 不套用（新上市股樣本不夠回測，但交易上照常追蹤）。
# 2026-11-23 股價依證交所／櫃買中心官方資料修過後，排除集只剩下面三類（原本住在 island_strategy/data_anomaly.py，
# 島型系列先用；12-04 擴大成全回測共用，搬到這裡，data_anomaly 改成引用這裡）。
# 官方修復後 2002–2025 剩不到 250 列（只限修過的股票；2024–2025 新上市股列數少但資料正常，照常納入）。
# SPA 是公開 repo 不讀 lab 檔，清單照抄 lab backtest_untestable.csv「資料不足」，lab 改了要同步。
DATA_INSUFFICIENT = frozenset({
    "1780.TWO", "2809.TW", "2938.TWO", "3135.TW", "3158.TWO", "3485.TWO", "4166.TWO", "4804.TWO",
    "5481.TWO", "6028.TWO", "6423.TWO", "6474.TWO", "6498.TWO", "6597.TWO", "6620.TWO", "8291.TWO",
})
# 修完仍有單日價格翻倍、未經查證（用戶 2026-11-23：「3666 和 6283 不納入算是異常資訊」）
DATA_ERROR = {
    "3666.TWO": "2022-05-05 單日 +100%，不在官方修復清單",
    "6283.TW": "2016-10-21 單日 +102%，修復後仍在，未查證",
}
# 槓桿／反向 ETF：為了讓 OPS 抓得到才放進股價資料夾，不屬於回測母體（與資料品質無關，所以分開列）
LEVERAGED_ETF = frozenset({"00631L.TW", "00632R.TW"})
# 2026-12-04 定案母體（2,143）之後才進資料夾的檔：2026-12-09 每日更新新增 9 檔（多為 2025 下半年後上市）。
# 用戶 2026-12-12 定案：「回測的股票票數量是2143 。不再變動。OPS才允許多更多的即時股票」
# → 之後 OPS 每日更新再新增的上市股，一律加進這份清單（universe_exclude() 發現母體超過 UNIVERSE_SIZE 會直接報錯提醒）。
ADDED_AFTER_FREEZE = frozenset({
    "4585.TW", "6944.TW", "6962.TW", "7717.TWO", "7744.TWO", "7749.TW", "7777.TWO", "7780.TW", "7810.TWO",
})
UNIVERSE_SIZE = 2143      # 固定母體檔數（2026-12-04 定案，不再變動）

# 舊口徑（2026-12-04 前）：價格 glitch 壞資料股 5 檔，母體 2,156。已上線 MA／KD／MACD／雙底系列用這份，
# 不追溯；那些系列的對帳／出表腳本要重現舊數字時顯式傳 exclude=GLITCH。新回測一律用 universe_exclude()。
# 併入 LEVERAGED_ETF：這兩檔 12-04 才進資料夾，舊系列跑的時候不存在，不併的話舊口徑會變成 2,158 檔、對不回舊數字。
GLITCH = {"3591.TW", "8039.TW", "8027.TWO", "6283.TW", "3666.TWO"} | LEVERAGED_ETF

# 共用讀檔 exclude 參數的預設值：代表「用 universe_exclude()」。不用 None，因為 None 一直是「不排除」。
UNIVERSE = object()


def universe_exclude(folder: str = None) -> frozenset:
    """
    回測母體要排除的股票：DATA_INSUFFICIENT ∪ DATA_ERROR ∪ LEVERAGED_ETF ∪ ADDED_AFTER_FREEZE 裡、資料夾中確實存在的檔。
    只看檔名，不讀檔內容（排除與否不取決於資料本身），所以不需要快取。

    排除後若剩下的檔數「超過」UNIVERSE_SIZE，代表資料夾又多了新上市股、還沒加進 ADDED_AFTER_FREEZE，
    直接報錯——母體固定 2,143，不能讓它悄悄變大。只擋「超過」：冒煙測試用的小資料夾檔數本來就少，不能擋。
    """
    import glob
    folder = folder or DATA_DIR
    present = {os.path.splitext(os.path.basename(p))[0]
               for p in glob.glob(os.path.join(folder, "*.parquet"))}
    excluded = frozenset(
        (DATA_INSUFFICIENT | frozenset(DATA_ERROR) | LEVERAGED_ETF | ADDED_AFTER_FREEZE) & present)
    remaining = len(present) - len(excluded)
    if remaining > UNIVERSE_SIZE:
        raise RuntimeError(
            f"回測母體算出 {remaining} 檔，超過固定的 {UNIVERSE_SIZE} 檔（資料夾 {folder}）。"
            "資料夾多了新上市股：請把新增的代號加進 common.ADDED_AFTER_FREEZE。")
    return excluded


def resolve_exclude(exclude, folder: str = None) -> set:
    """把 exclude 參數轉成集合：UNIVERSE → universe_exclude(folder)；None／空 → 不排除；其他照用。"""
    if exclude is UNIVERSE:
        return set(universe_exclude(folder))
    return set(exclude or ())

# ── 路徑：單一定義，各 driver 一律 import 這裡，不要再寫死本機絕對路徑 ──────────
# 這是公開 repo，別人 clone 下來要能跑。三個位置都可用環境變數覆寫，沒設就用 repo 內預設：
#   STOCK_DATA_DIR  股價 parquet 全史所在目錄（預設 <repo>/stock_data）
#   CHART_OUT_DIR   產圖腳本的輸出目錄（預設 <repo>/result/charts；result/ 不進版控）
#   BLOG_DIR        文章對照／驗證腳本要讀的 blog 專案根目錄（沒有預設，見 require_blog_dir）
#   DIVIDEND_FILE   含息計算用的配息表（預設 <repo>/dividends/dividend_actions.parquet，見 require_dividend_file）
# 作者本機把前兩個指到 repo 外的共用位置，行為與寫死時相同。
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.environ.get("STOCK_DATA_DIR") or os.path.join(_REPO, "stock_data")
CHART_DIR = os.environ.get("CHART_OUT_DIR") or os.path.join(_REPO, "result", "charts")
DIVIDEND_FILE = (os.environ.get("DIVIDEND_FILE")
                 or os.path.join(_REPO, "dividends", "dividend_actions.parquet"))


def iter_market(folder: str = None, columns=None, start=None, end=None,
                limit: int = None, exclude=UNIVERSE, min_rows: int = 1):
    """
    逐檔產出 (stock_id, df)，預設排除 universe_exclude()（回測母體 2,143 檔；2026-12-04 前預設是 GLITCH）。KD／MACD／MA 共用的全市場讀檔。

    單股走 `batch.run_folder` 已經有共用讀檔；多股這邊原本是各 driver
    各寫一份，排除與否、讀不了的檔要不要記錄都不一致，所以收成這一份。
    要邊讀邊加工（例：算完指標才留下）用這支，記憶體只壓一檔原始資料；
    要整包 dict 用 `load_market`。

    columns：只讀這些欄（檔案裡沒有的略過）；None＝整檔。欄位清單走 parquet 的
      metadata，**不要為了看欄位先整檔讀一次**——2,258 次多餘的整檔讀取會把 pyarrow
      的記憶體池撐到 20 GB 以上（macd 多股 driver 實測），子進程還沒開跑就用光 commit 額度。
    start／end：有給才裁切（含兩端）；不給就回傳全史，讓指標暖身吃得到 2002 以前的資料。
    limit：產出成功的檔數上限（冒煙測試用）。
    min_rows：裁切後少於這個筆數的檔不收（例：算報酬至少要 2 根）。
    讀不了的檔不中斷整批，但會印出清單，不靜默跳過。
    資料夾裡一個 parquet 都沒有就直接報錯——沒設 STOCK_DATA_DIR 時預設目錄是空的，
    不擋的話下游會拿 0 檔「正常」跑完。
    """
    import glob
    import pyarrow.parquet as pq

    folder = folder or DATA_DIR
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"找不到資料夾: {folder}")
    paths = sorted(glob.glob(os.path.join(folder, "*.parquet")))
    if not paths:
        raise FileNotFoundError(
            f"資料夾裡沒有任何 parquet：{folder}\n"
            "請設環境變數 STOCK_DATA_DIR 指向股價 parquet 全史所在目錄。")
    exclude = resolve_exclude(exclude, folder)
    failed = []
    n_yield = 0
    for path in paths:
        sid = os.path.splitext(os.path.basename(path))[0]
        if sid in exclude:
            continue
        try:
            use = None
            if columns is not None:
                names = pq.ParquetFile(path).schema_arrow.names
                use = [c for c in columns if c in names]
            df = pd.read_parquet(path, columns=use).sort_index()
        except Exception as exc:  # 單檔壞掉不拖垮整批，但要留下紀錄
            failed.append((sid, str(exc)))
            continue
        if start is not None or end is not None:
            df = df.loc[start:end]
        if len(df) < min_rows:
            continue
        yield sid, df
        n_yield += 1
        if limit and n_yield >= limit:
            break
    if failed:
        print(f"⚠ iter_market：{len(failed)} 檔讀取失敗已略過：{failed[:10]}"
              f"{' …' if len(failed) > 10 else ''}", flush=True)


def load_market(folder: str = None, columns=None, start=None, end=None,
                limit: int = None, exclude=UNIVERSE, min_rows: int = 1) -> dict:
    """多股用：讀整個資料夾的 parquet 成 {stock_id: df}。參數與行為同 `iter_market`。"""
    return dict(iter_market(folder, columns=columns, start=start, end=end,
                            limit=limit, exclude=exclude, min_rows=min_rows))


def result_dir(strategy_pkg: str, task: str) -> str:
    """
    分析層 driver 的輸出目錄：`_02_strategy/<strategy_pkg>/result/<task>/`（不進版控）。

    輸出刻意落在策略自己的 result/ 底下，與單股優化流程的 result/<策略>/opt{N} 同一棵樹，
    而不是 driver 所在的 _04_analysis；各 driver 原本各自手拼這條路徑，收成這一支。
    只回傳路徑、不建立目錄（寫檔前由呼叫端 makedirs）。
    """
    return os.path.join(_REPO, "_02_strategy", strategy_pkg, "result", task)


def require_dividend_file() -> str:
    """
    含息計算用：回傳配息表路徑。股利資料不在這個公開 repo，預設位置通常不存在，
    找不到就講清楚要設哪個環境變數，而不是丟一個看不出原因的 FileNotFound。
    """
    if not os.path.isfile(DIVIDEND_FILE):
        raise SystemExit(
            f"找不到配息表：{DIVIDEND_FILE}\n"
            "請設環境變數 DIVIDEND_FILE 指向 dividend_actions.parquet。")
    return DIVIDEND_FILE


def chinese_font():
    """
    畫圖用的中文字型（matplotlib FontProperties）。

    原本 12 支畫圖腳本寫死 C:/Windows/Fonts/msjh.ttc，非 Windows 一跑就壞；
    改成依序找 微軟正黑體 → Noto CJK 系列，都找不到才退回預設字型並印警告（中文會變方塊）。
    """
    from matplotlib import font_manager

    candidates = [
        "C:/Windows/Fonts/msjh.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return font_manager.FontProperties(fname=path)
    for name in ("Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "PingFang TC"):
        try:
            found = font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        return font_manager.FontProperties(fname=found)
    print("⚠ chinese_font：找不到中文字型，圖上的中文會顯示成方塊；"
          "請安裝 Noto Sans CJK 或微軟正黑體。", flush=True)
    return font_manager.FontProperties()


def require_blog_dir() -> str:
    """
    文章對照／驗證類腳本用：要讀已發佈文章與其數據表，但**文章內容不在這個公開 repo**，
    只有「產生那些數字的程式」在。所以不給預設值，沒設就講清楚原因而不是丟 FileNotFound。
    """
    d = os.environ.get("BLOG_DIR")
    if not d:
        raise SystemExit(
            "這支腳本要對照已發佈的文章，請先設環境變數 BLOG_DIR 指向 blog 專案根目錄：\n"
            "    set BLOG_DIR=D:/path/to/blog               （Windows）\n"
            "    export BLOG_DIR=/path/to/blog                （bash）\n"
            "文章內容不在這個公開 repo 裡，這裡只有產生那些數字的回測與驗證程式。")
    return d


def tw_tick_arr(prices) -> np.ndarray:
    """
    台股升降單位「無條件進位」（向量化）。買賣價一律過此函式。
    NaN 會原樣保留（np.ceil(nan)=nan）。
    """
    p = np.asarray(prices, dtype=np.float64)
    tick = np.select(
        [p < 10, p < 50, p < 100, p < 500, p < 1000],
        [0.01, 0.05, 0.1, 0.5, 1.0],
        default=5.0,
    )
    # 先把 p/tick 四捨五入到 9 位小數再進位：vbt 回傳的成交均價帶浮點誤差
    # （例：開盤 982 會回 982.0000000000001），直接 ceil 會多進一檔；
    # 同理也讓「對已進位的價再進位一次」保持不變（冪等）。
    return np.round(np.ceil(np.round(p / tick, 9)) * tick, 2)


def reconstruct_fees(buy_price, sell_price, qty):
    """
    精確台股費用重建（vbt 純 ratio 表達不了 min 20 + 賣方證交稅，故出 trades 後校正）。
    回傳 (buy_fee, sell_fee)，皆 np.ceil 無條件進位。
    """
    buy_price = np.asarray(buy_price, dtype=np.float64)
    sell_price = np.asarray(sell_price, dtype=np.float64)
    qty = np.asarray(qty, dtype=np.float64)

    buy_amt = buy_price * qty
    sell_amt = sell_price * qty
    buy_fee = np.ceil(np.maximum(buy_amt * COMMISSION, MIN_COMMISSION))
    sell_fee = np.ceil(np.maximum(sell_amt * COMMISSION, MIN_COMMISSION) + sell_amt * DUES)
    return buy_fee, sell_fee


def net_pnl(buy_price, sell_price, qty):
    """每筆已扣台股費用的淨損益。"""
    buy_fee, sell_fee = reconstruct_fees(buy_price, sell_price, qty)
    bp = np.asarray(buy_price, dtype=np.float64)
    sp = np.asarray(sell_price, dtype=np.float64)
    q = np.asarray(qty, dtype=np.float64)
    return (sp - bp) * q - buy_fee - sell_fee


def ensure_columns(df: pd.DataFrame, required=OHLCV) -> None:
    """檢查必要欄位齊全；缺欄直接報錯（不靜默吞）。"""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"資料缺少必要欄位: {missing}（現有: {list(df.columns)}）")


def trim_outliers(series: pd.Series):
    """
    MAD 去極值（k=3）：以中位數 ± 3×MAD 為界，回傳 (filtered, lower, upper)。
    對齊 lab strategy_runner 的 trim_outliers（auto 模式，不做 win/lose 夾擠）。
    """
    if len(series) == 0:
        return series, None, None
    median = series.median()
    mad = (series - median).abs().median()
    lower = median - 3 * mad
    upper = median + 3 * mad
    filtered = series[(series >= lower) & (series <= upper)]
    return filtered, lower, upper


def confidence_interval(series: pd.Series):
    """95% t 分布信賴區間（對齊 lab strategy_runner）。樣本 < 2 回 (nan, nan)。"""
    if len(series) < 2:
        return (np.nan, np.nan)
    mean = np.mean(series)
    std_err = stats.sem(series)
    ci = stats.t.interval(0.95, len(series) - 1, loc=mean, scale=std_err)
    return (round(float(ci[0]), 2), round(float(ci[1]), 2))


def _trim_block(win_df: pd.DataFrame, lose_df: pd.DataFrame, win_rate: float) -> dict:
    """
    去極值（MAD）後的指標。「去極值」定義：在獲利、虧損子集各自移除
    『淨損益落在 中位數 ± 3×MAD 外』的交易，再對存活交易計各項平均
    （金額 / 報酬率 / 持有天數 / EV 同屬一個族群，敘事一致）。
    """
    def keep(sub: pd.DataFrame):
        """回傳 (存活交易 df, 下界, 上界)；空集合回 (sub, None, None)。"""
        if sub.empty:
            return sub, None, None
        _, low, high = trim_outliers(sub["profit"])
        kept = sub[(sub["profit"] >= low) & (sub["profit"] <= high)]
        return kept, low, high

    win_keep, win_low, win_high = keep(win_df)
    lose_keep, lose_low, lose_high = keep(lose_df)
    kept_all = pd.concat([win_keep, lose_keep])

    avg_win_trim = float(win_keep["profit"].mean()) if not win_keep.empty else 0.0
    avg_lose_trim = float(lose_keep["profit"].mean()) if not lose_keep.empty else 0.0
    avg_win_rate_trim = float(win_keep["profit_rate"].mean()) if not win_keep.empty else 0.0
    avg_lose_rate_trim = float(lose_keep["profit_rate"].mean()) if not lose_keep.empty else 0.0
    avg_hold_trim = float(kept_all["hold_days"].mean()) if not kept_all.empty else 0.0
    expect_trim = win_rate * avg_win_trim + (1 - win_rate) * avg_lose_trim

    # Trim PF（去極值後獲利因子）：與 EV(Trim) 同一套 MAD 去極值集合上，存活獲利總額 / 存活虧損總額。
    # 量化「PF 有多少來自肥尾」——raw PF 高但 Trim PF 接近 1，代表 edge 大半靠少數極端大贏單。
    sum_win_trim = float(win_keep["profit"].sum()) if not win_keep.empty else 0.0
    sum_lose_trim = abs(float(lose_keep["profit"].sum())) if not lose_keep.empty else 0.0
    pf_trim = round(sum_win_trim / sum_lose_trim, 4) if sum_lose_trim > 0 else float("inf")

    return {
        "IQR獲利下限": round(win_low, 2) if win_low is not None else np.nan,
        "IQR獲利上限": round(win_high, 2) if win_high is not None else np.nan,
        "IQR虧損下限": round(lose_low, 2) if lose_low is not None else np.nan,
        "IQR虧損上限": round(lose_high, 2) if lose_high is not None else np.nan,
        "排除極值後平均獲利金額": round(avg_win_trim, 2),
        "排除極值後平均虧損金額": round(avg_lose_trim, 2),
        "排除極值後平均獲利報酬率(%)": round(avg_win_rate_trim, 2),
        "排除極值後平均虧損報酬率(%)": round(avg_lose_rate_trim, 2),
        "排除極值後平均持有天數": round(avg_hold_trim, 2),
        "排除極值後期望報酬值(EV,Trim)": round(expect_trim, 2),
        "排除極值後獲利因子(PF,Trim)": pf_trim,
    }


def _empty_summary() -> dict:
    """無交易時的零值 summary（欄位與正常情況一致，供下游對齊）。"""
    keys = ["交易次數", "勝率(%)", "平均獲利金額", "平均虧損金額",
            "平均獲利報酬率(%)", "平均虧損報酬率(%)", "中位數報酬率(%)",
            "最大獲利", "最大虧損",
            "最大獲利報酬率(%)", "最大虧損報酬率(%)", "平均持有天數",
            "期望報酬值(EV)", "獲利因子(PF)", "總獲利", "日化PF", "日均獲利(元)", "IQR獲利下限", "IQR獲利上限",
            "IQR虧損下限", "IQR虧損上限", "排除極值後平均獲利金額",
            "排除極值後平均虧損金額", "排除極值後平均獲利報酬率(%)",
            "排除極值後平均虧損報酬率(%)", "排除極值後平均持有天數",
            "排除極值後期望報酬值(EV,Trim)", "排除極值後獲利因子(PF,Trim)",
            "獲利信賴區間下限(95%)", "獲利信賴區間上限(95%)",
            "虧損信賴區間下限(95%)", "虧損信賴區間上限(95%)"]
    summary = {k: 0.0 for k in keys}
    summary["交易次數"] = 0
    return summary


def time_cost_metrics(trades: pd.DataFrame) -> tuple:
    """
    含持有時間的兩個指標（島型反轉系列起加入通用回測表）：
      日化PF      ＝ 每筆「淨損益 ÷ 持有天數」後，獲利筆加總 ÷ 虧損筆加總的絕對值
      日均獲利(元)＝ 總淨損益 ÷ 持有天數加總
    持有天數用日曆天（hold_days＝賣出日 − 買進日），和「平均持有天」同一個天數：
    讀者拿期望值 ÷ 平均持有天就能驗算日均獲利；資金在週末、連假一樣被占用，
    日曆天才是實際的時間成本。單股、多股、MC 的交易紀錄都有買賣日期，不必另記 K 棒數。
    （2026-11-25 用戶裁定由 K 棒改日曆天。）
    trades 須已排除淨損益 0 元、含 profit 與 hold_days 欄。
    """
    if trades.empty:
        return float("nan"), float("nan")
    daily_pf, profit_per_day = time_cost_exact(trades["profit"], trades["hold_days"])
    daily_pf = round(daily_pf, 4) if daily_pf != float("inf") else daily_pf
    return daily_pf, round(profit_per_day, 2)


def time_cost_exact(pnl: pd.Series, hold_days: pd.Series) -> tuple:
    """time_cost_metrics 的未四捨五入版（文章出表要從精確值一次進位，見 fast_multi.exact_stats）。

    pnl：每筆淨損益（已排除 0 元）；hold_days：每筆持有日曆天。回傳 (日化PF, 日均獲利(元))。
    """
    days = pd.to_numeric(hold_days, errors="coerce")
    if days.isna().any() or (days <= 0).any():
        raise ValueError("hold_days 有缺值或 ≤ 0，買賣日期須相隔至少 1 天")
    pnl = pnl.astype(float)
    per_day = pnl / days
    win_sum = float(per_day[per_day > 0].sum())
    lose_sum = abs(float(per_day[per_day < 0].sum()))
    daily_pf = win_sum / lose_sum if lose_sum > 0 else float("inf")
    return daily_pf, float(pnl.sum()) / float(days.sum())


def summarize_trades(records: pd.DataFrame) -> dict:
    """
    從 trades 表組完整 summary（指標對齊 lab strategy_runner）。
    金額類用淨損益 real_pnl（已扣台股費稅）；報酬率類用買賣價 gross %。
    排除淨損益=0 的交易（與 lab 一致）。
    """
    if len(records) == 0:
        return _empty_summary()

    df = records.copy()
    df["profit"] = pd.to_numeric(df["real_pnl"], errors="coerce").fillna(0.0)
    df = df[df["profit"] != 0]
    n = len(df)
    if n == 0:
        return _empty_summary()

    # 報酬率：買賣價毛報酬（不含費用，對齊 lab）；持有天數：賣出 − 買入
    df["profit_rate"] = (df["sell_price"] - df["buy_price"]) / df["buy_price"] * 100
    df["hold_days"] = (pd.to_datetime(df["sell_date"]) - pd.to_datetime(df["buy_date"])).dt.days

    win_df = df[df["profit"] > 0]
    lose_df = df[df["profit"] < 0]
    win_rate = len(win_df) / n
    avg_win = float(win_df["profit"].mean()) if not win_df.empty else 0.0
    avg_lose = float(lose_df["profit"].mean()) if not lose_df.empty else 0.0
    avg_win_rate = float(win_df["profit_rate"].mean()) if not win_df.empty else 0.0
    avg_lose_rate = float(lose_df["profit_rate"].mean()) if not lose_df.empty else 0.0
    expect_value = win_rate * avg_win + (1 - win_rate) * avg_lose

    # 獲利因子（PF）= 獲利總額 / 虧損總額（>1 才賺）。先前未輸出、靠下游手算，現一併納入。
    total_win = float(win_df["profit"].sum()) if not win_df.empty else 0.0
    total_lose = abs(float(lose_df["profit"].sum())) if not lose_df.empty else 0.0
    profit_factor = round(total_win / total_lose, 4) if total_lose > 0 else float("inf")

    daily_pf, profit_per_day = time_cost_metrics(df)

    # 去極值（MAD）後各項指標 + 95% 信賴區間
    trim = _trim_block(win_df, lose_df, win_rate)
    win_ci = confidence_interval(win_df["profit"]) if not win_df.empty else (np.nan, np.nan)
    lose_ci = confidence_interval(lose_df["profit"]) if not lose_df.empty else (np.nan, np.nan)

    base = {
        "交易次數": n,
        "勝率(%)": round(win_rate * 100, 2),
        "平均獲利金額": round(avg_win, 2),
        "平均虧損金額": round(avg_lose, 2),
        "平均獲利報酬率(%)": round(avg_win_rate, 2),
        "平均虧損報酬率(%)": round(avg_lose_rate, 2),
        # 中位數報酬率：所有交易毛報酬率的中位數（典型的一筆長怎樣）。平均被少數右尾大單抬高，
        # 中位數才看得出「一半以上的交易其實在小賠」——量化獲利對肥尾的依賴。
        "中位數報酬率(%)": round(float(df["profit_rate"].median()), 2),
        "最大獲利": round(float(df["profit"].max()), 2),
        "最大虧損": round(float(df["profit"].min()), 2),
        "最大獲利報酬率(%)": round(float(df["profit_rate"].max()), 2),
        "最大虧損報酬率(%)": round(float(df["profit_rate"].min()), 2),
        "平均持有天數": round(float(df["hold_days"].mean()), 2),
        "期望報酬值(EV)": round(expect_value, 2),
        "獲利因子(PF)": profit_factor,
        "總獲利": round(float(df["profit"].sum()), 2),
        "日化PF": daily_pf,
        "日均獲利(元)": profit_per_day,
    }
    ci = {
        "獲利信賴區間下限(95%)": win_ci[0],
        "獲利信賴區間上限(95%)": win_ci[1],
        "虧損信賴區間下限(95%)": lose_ci[0],
        "虧損信賴區間上限(95%)": lose_ci[1],
    }
    return {**base, **trim, **ci}


# ── 回測結果主表「規格列」helper（對齊 memory backtest-result-table-spec）─────────────
# 規格＝單一主表固定 12 欄：策略鍵（標籤，由呼叫端傳）＋下列 11 個指標欄（順序固定）。
# 日化PF／日均獲利(元) 從島型反轉系列起加入，持有天數用日曆天（見 time_cost_metrics）。
# 所有 driver 一律用 spec_row 出列，杜絕「手挑欄位」造成漏欄（driver 曾因手打 row 漏掉持有天/獲利均/虧損均）。
# 欄名與文章規格（blog content_checks.STANDARD_TAIL_COLS）一致（2026-11-26 由「期望值/筆」「獲利因子」改名）。
SPEC_COLUMNS = ("交易次數", "勝率%", "平均持有天", "獲利平均%", "虧損平均%",
                "中位數%", "期望值", "日均獲利(元)", "獲利因子(PF)", "日化PF", "總獲利(萬)")

# 2026-11-26 前產出的結果 CSV 用舊欄名；這些檔不回頭改，讀入時由 read_result_csv 換成新名。
# 「_精確」後綴（fast_multi.exact_stats 的未四捨五入欄）一併對應。
LEGACY_SPEC_NAMES = {"期望值/筆": "期望值", "獲利因子": "獲利因子(PF)"}


def canon_spec_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把舊規格欄名（含 _精確 後綴）換成新名；新舊同時存在代表檔案口徑混雜，直接 raise。"""
    rename = {}
    for old, new in LEGACY_SPEC_NAMES.items():
        for suffix in ("", "_精確"):
            if old + suffix in df.columns:
                if new + suffix in df.columns:
                    raise ValueError(f"結果檔同時有舊欄「{old + suffix}」與新欄「{new + suffix}」")
                rename[old + suffix] = new + suffix
    return df.rename(columns=rename) if rename else df


def read_result_csv(path, **kwargs) -> pd.DataFrame:
    """pd.read_csv ＋ canon_spec_columns：舊結果 CSV 不改檔也能用新欄名讀。"""
    return canon_spec_columns(pd.read_csv(path, **kwargs))

# 規格欄名 → summarize_trades 回傳的 summary key（"總獲利(萬)" 為特例：總獲利 ÷ 10000）
_SPEC_MAP = {
    "交易次數": "交易次數",
    "勝率%": "勝率(%)",
    "平均持有天": "平均持有天數",
    "獲利平均%": "平均獲利報酬率(%)",
    "虧損平均%": "平均虧損報酬率(%)",
    "中位數%": "中位數報酬率(%)",
    "期望值": "期望報酬值(EV)",
    "獲利因子(PF)": "獲利因子(PF)",
    "日化PF": "日化PF",
    "日均獲利(元)": "日均獲利(元)",
}


def spec_row(summary: dict, **labels) -> dict:
    """把 summarize_trades 的 summary 轉成「規格固定 11 指標欄」的有序 row（標籤欄在前）。

    labels：策略鍵與任意額外標籤欄（如 進場/投法/份數/擋單），依傳入順序置於指標欄之前。
    缺任何必要 summary key → 直接 raise（源頭杜絕漏欄；別再手打 row）。
    """
    row = dict(labels)                       # 標籤欄在前（dict 保序）
    for col in SPEC_COLUMNS:
        if col == "總獲利(萬)":
            if "總獲利" not in summary:
                raise KeyError("summary 缺『總獲利』，無法出規格列")
            row[col] = round(summary["總獲利"] / 10000, 1)
            continue
        src = _SPEC_MAP[col]
        if src not in summary:
            raise KeyError(f"summary 缺『{src}』（對應規格欄『{col}』），無法出規格列")
        row[col] = summary[src]
    return row


def assert_spec_columns(rows) -> None:
    """出表前檢查：每列都含規格 11 欄，缺就 raise。rows 可為 list[dict] 或 DataFrame。"""
    if hasattr(rows, "columns"):             # DataFrame
        cols = set(rows.columns)
    elif rows:
        cols = set(rows[0])
    else:
        cols = set()
    missing = [c for c in SPEC_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"結果表缺規格欄：{missing}（規格 11 欄＝{list(SPEC_COLUMNS)}）")
