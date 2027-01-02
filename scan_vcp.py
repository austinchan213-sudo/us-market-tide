import json
import os
import time
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf
import pandas as pd

# 終極後備名單（只有當全市場接口同時異常時先會用到）
BACKUP_UNIVERSE = [
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "TSM",
    "MU", "MRVL", "ARM", "KLAC", "LRCX", "AMAT", "ANET", "VRT", "VST", "CEG",
    "GEV", "ETN", "PLTR", "CRWD", "PANW", "FTNT", "ZS", "NET", "DDOG", "NOW",
    "CRM", "ORCL", "APP", "NFLX", "SPOT", "SHOP", "MELI", "UBER", "DASH", "AXON",
    "COIN", "HOOD", "SOFI", "JPM", "GS", "MS", "V", "MA", "LLY", "ISRG",
    "UNH", "NVO", "COST", "WMT", "HD", "CAT", "GE", "RKLB", "OKLO", "ALAB"
]

# 第一層全美股篩選門檻
MIN_MARKET_CAP = 1_000_000_000   # 最低市值：10 億美元
MIN_AVG_VOL    = 500_000         # 最低 30 日均量：50 萬股
MIN_PRICE      = 5.0             # 最低股價：$5
CANDIDATE_CAP  = 200             # 送入精準打分嘅候選股上限

# AI 模型順序：主模型塞車（503/429）會自動重試並切換備用模型
AI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash"
]

SECTOR_ZH = {
    "Technology": "科技股",
    "Healthcare": "醫療股",
    "Financial Services": "金融股",
    "Consumer Cyclical": "非必需消費",
    "Consumer Defensive": "必需消費",
    "Industrials": "工業股",
    "Energy": "能源股",
    "Utilities": "公用電力",
    "Communication Services": "通訊媒體",
    "Basic Materials": "原材料",
    "Real Estate": "房地產"
}


def fetch_candidates_tradingview():
    """第一層主源：1 秒掃晒全美股 5,000+ 隻，抽出多頭排列＋波幅最窄嘅頭 200 隻"""
    url = "https://scanner.tradingview.com/america/scan"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Content-Type": "application/json"
    }
    payload = {
        "filter": [
            {"left": "type", "operation": "equal", "right": "stock"},
            {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]},
            {"left": "market_cap_basic", "operation": "greater", "right": MIN_MARKET_CAP},
            {"left": "average_volume_30d_calc", "operation": "greater", "right": MIN_AVG_VOL},
            {"left": "close", "operation": "greater", "right": MIN_PRICE},
            {"left": "close", "operation": "greater", "right": "SMA50"},
            {"left": "SMA50", "operation": "greater", "right": "SMA200"},
            {"left": "Perf.3M", "operation": "greater", "right": 0}
        ],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}},
        "columns": ["name", "close", "Volatility.W"],
        "sort": {"sortBy": "Volatility.W", "sortOrder": "asc"},
        "range": [0, CANDIDATE_CAP]
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=15)
    resp.raise_for_status()
    js = resp.json()
    total_matched = js.get("totalCount", 0)

    tickers = []
    for row in js.get("data", []):
        raw_sym = row.get("d", [None])[0]
        if not raw_sym or "/" in raw_sym:
            continue
        sym = str(raw_sym).strip().replace(".", "-")
        if sym not in tickers:
            tickers.append(sym)

    print(f"[Stage 1 - TradingView] 全美股符合多頭門檻共 {total_matched} 隻，抽取頭 {len(tickers)} 隻")
    return tickers


def fetch_candidates_yahoo():
    """第一層備源：使用 yfinance 內置全美股 Screener"""
    q = yf.EquityQuery("and", [
        yf.EquityQuery("eq", ["region", "us"]),
        yf.EquityQuery("gte", ["intradaymarketcap", MIN_MARKET_CAP]),
        yf.EquityQuery("gte", ["avgdailyvol3m", MIN_AVG_VOL]),
        yf.EquityQuery("gte", ["intradayprice", MIN_PRICE])
    ])
    resp = yf.screen(q, size=CANDIDATE_CAP, sortField="intradaymarketcap", sortAsc=False)
    quotes = resp.get("quotes", []) if isinstance(resp, dict) else []
    tickers = []
    for item in quotes:
        sym = item.get("symbol")
        if sym and "/" not in sym and "^" not in sym:
            tickers.append(sym)
    print(f"[Stage 1 - Yahoo Screener] 抽出 {len(tickers)} 隻候選股")
    return tickers


def get_market_candidates():
    try:
        syms = fetch_candidates_tradingview()
        if len(syms) >= 20:
            return syms
    except Exception as e:
        print(f"[Stage 1 - TradingView] 失敗，轉用備源: {e}")

    try:
        syms = fetch_candidates_yahoo()
        if len(syms) >= 20:
            return syms
    except Exception as e:
        print(f"[Stage 1 - Yahoo Screener] 失敗，轉用內置名單: {e}")

    return list(BACKUP_UNIVERSE)


def calc_atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def score_stock(df, spy_ret20, spy_ret60):
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 225:
        return None

    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    if price < MIN_PRICE:
        return None

    avg_dollar_vol = float((close * vol).iloc[-20:].mean())
    if avg_dollar_vol < 30_000_000:
        return None

    atr5 = calc_atr(high, low, close, 5)
    atr14 = calc_atr(high, low, close, 14)
    atr20 = calc_atr(high, low, close, 20)
    atr14_val = float(atr14.iloc[-1])
    atr_pct = (atr14_val / price) * 100.0
    if atr_pct < 1.2:
        return None

    # 1. 趨勢結構（25 分）
    sma50 = close.rolling(50).mean()
    sma150 = close.rolling(150).mean()
    sma200 = close.rolling(200).mean()

    s50 = float(sma50.iloc[-1])
    s150 = float(sma150.iloc[-1])
    s200 = float(sma200.iloc[-1])
    s200_prev20 = float(sma200.iloc[-21])

    high_52d = float(high.iloc[-52:].max())
    high_252d = float(high.iloc[-252:].max()) if len(high) >= 252 else float(high.max())
    dist_52d_pct = (price / high_52d - 1.0) * 100.0
    dist_252d_pct = (price / high_252d - 1.0) * 100.0

    score = 0
    tags = []

    if price > s50:
        score += 8
    if s50 > s150 > s200:
        score += 8
    elif s50 > s200:
        score += 4
    if s200 > s200_prev20:
        score += 4
    if dist_252d_pct >= -15.0:
        score += 5

    # 2. 波幅壓縮（30 分）
    atr5_val = float(atr5.iloc[-1])
    atr20_val = float(atr20.iloc[-1])
    atr_ratio = atr5_val / atr20_val if atr20_val > 0 else 1.0

    if atr_ratio < 0.70:
        score += 12
    elif atr_ratio < 0.82:
        score += 6

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    bb_up = bb_mid + 2.0 * bb_std
    bb_dn = bb_mid - 2.0 * bb_std

    kc_mid = close.ewm(span=20, adjust=False).mean()
    kc_up = kc_mid + 1.5 * atr20
    kc_dn = kc_mid - 1.5 * atr20

    sqz_series = (bb_up < kc_up) & (bb_dn > kc_dn)
    sqz_days = 0
    for val in reversed(sqz_series.values):
        if bool(val):
            sqz_days += 1
        else:
            break

    if sqz_days >= 1:
        score += 10
        tags.append(f"SQZ{sqz_days}d")

    bar_range = high - low
    low6 = bar_range.shift(1).rolling(6).min()
    is_nr7 = bool(((bar_range < low6) & (bar_range > 0)).iloc[-3:].any())
    is_ib = bool(((high <= high.shift(1)) & (low >= low.shift(1))).iloc[-3:].any())

    if is_nr7 and is_ib:
        score += 8
        tags.append("NR7★")
    elif is_nr7:
        score += 6
        tags.append("NR7")
    elif is_ib:
        score += 4
        tags.append("IB")

    # 3. 成交量枯竭 VDU（25 分）
    vol5 = float(vol.iloc[-5:].mean())
    vol50 = float(vol.iloc[-50:].mean())
    vol_ratio = vol5 / vol50 if vol50 > 0 else 1.0
    has_dry_bar = bool((vol.iloc[-3:] < vol50 * 0.55).any()) if vol50 > 0 else False

    if vol_ratio < 0.75:
        score += 15
        tags.append("VDU")
    elif vol_ratio < 0.88:
        score += 8

    if has_dry_bar:
        score += 10
        if "VDU" not in tags:
            tags.append("極縮量")

    # 4. 相對強弱 RS 與突破位置（20 分）
    ret20 = float((close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0)
    ret60 = float((close.iloc[-1] / close.iloc[-61] - 1.0) * 100.0)
    rs20 = ret20 - spy_ret20
    rs60 = ret60 - spy_ret60

    if rs20 > 0 and rs60 > 0:
        score += 12
    elif rs20 > 0 or rs60 > 0:
        score += 6

    pivot_high = float(high.iloc[-15:].max())
    dist_pivot_pct = (price / pivot_high - 1.0) * 100.0
    if dist_52d_pct >= -6.0 or dist_pivot_pct >= -3.5:
        score += 8
    elif dist_52d_pct >= -12.0:
        score += 4

    return {
        "symbol": "",
        "price": round(price, 2),
        "pivot": round(pivot_high, 2),
        "score": int(min(100, score)),
        "atr_pct": round(atr_pct, 1),
        "atr_ratio": round(atr_ratio, 2),
        "vol_ratio": round(vol_ratio, 2),
        "sqz_days": int(sqz_days),
        "rs_20d": round(rs20, 1),
        "dist_high_pct": round(dist_52d_pct, 1),
        "tags": tags[:3]
    }


def enrich_top_picks_with_ai(top_picks):
    """只為最終 Top 6 補抓公司行業背景，並由 Gemini（連自動重試及備用模型）寫出單行香港廣東話點評"""
    if not top_picks:
        return top_picks

    prompt_items = []
    for p in top_picks:
        sym = p["symbol"]
        name, sector, industry = sym, "", ""
        try:
            info = yf.Ticker(sym).info or {}
            name = info.get("shortName") or sym
            sector = info.get("sector") or ""
            industry = info.get("industry") or ""
        except Exception as e:
            print(f"[Info] Skip metadata for {sym}: {e}")

        # 後備短評（只喺所有模型重試皆失敗時先會顯示）
        sec_zh = SECTOR_ZH.get(sector, "強勢美股")
        if p["sqz_days"] >= 1:
            fb_reason = f"連擠壓{p['sqz_days']}日量縮，留意破${p['pivot']}"
        elif p["vol_ratio"] < 0.75:
            fb_reason = f"縮量{p['vol_ratio']}x整固，貼近破位"
        else:
            fb_reason = f"波幅收窄，跑贏大市{p['rs_20d']:+.1f}%"
        p["ai_note"] = f"{sec_zh}｜{fb_reason}"

        prompt_items.append({
            "symbol": sym,
            "name": name,
            "sector": sector,
            "industry": industry,
            "score": p["score"],
            "atr_ratio": p["atr_ratio"],
            "vol_ratio": p["vol_ratio"],
            "sqz_days": p["sqz_days"],
            "rs_20d": p["rs_20d"],
            "dist_high_pct": p["dist_high_pct"],
            "tags": p["tags"]
        })

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("WARN: GEMINI_API_KEY is empty in scan_vcp.py, using fallback notes.")
        return top_picks

    prompt = f"""
    你係專業美股交易員。以下係今日經全美股 VCP 波幅收窄模型篩出嘅 Top {len(prompt_items)} 股票資料（包含公司名、行業及技術壓縮指標）：
    {json.dumps(prompt_items, ensure_ascii=False)}

    請為每隻股票寫一句極簡短嘅香港廣東話點評，方便放喺 iPhone 小工具單行顯示：
    1. 格式必須係「所屬核心題材｜值得留意原因」（用全形豎線「｜」分隔）。
    2. 每句總長度嚴格控制喺 14 至 20 個字內（千祈唔好超字、唔好加句號、唔好重複股價同代號）。
    3. 範例：「AI散熱基建｜連擠壓5日縮量貼頂」、「網安龍頭｜極縮量橫行跑贏大盤」、「核能電力｜波幅壓縮貼近突破位」。

    必須輸出純 JSON Object，Key 係股票代號，Value 係點評字串，例如：
    {{"NVDA": "AI晶片龍頭｜極縮量蓄力貼近前高"}}
    """

    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3}
    }

    for model in AI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(1, 3):
            try:
                resp = requests.post(url, json=body, timeout=25)
                print(f"[VCP AI] {model} (try {attempt}) HTTP {resp.status_code}")
                if resp.status_code == 200:
                    raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                    parsed = json.loads(raw_text)

                    note_map = {}
                    if isinstance(parsed, dict):
                        note_map = {str(k).upper(): str(v).strip() for k, v in parsed.items() if v}
                    elif isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and item.get("symbol"):
                                val = item.get("ai_note") or item.get("note") or item.get("text")
                                if val:
                                    note_map[str(item["symbol"]).upper()] = str(val).strip()

                    matched = 0
                    for p in top_picks:
                        sym_key = p["symbol"].upper()
                        if sym_key in note_map and note_map[sym_key]:
                            p["ai_note"] = note_map[sym_key]
                            matched += 1

                    if matched > 0:
                        print(f"SUCCESS: Generated AI notes for {matched}/{len(top_picks)} VCP stocks via {model}")
                        return top_picks
                elif resp.status_code in (429, 500, 502, 503, 504):
                    print(f"[VCP AI] {model} 暫時塞車 ({resp.status_code})，等待重試...")
                    time.sleep(4 * attempt)
                else:
                    print(f"[VCP AI] {model} Error: {resp.text[:200]}")
                    break
            except Exception as e:
                print(f"[VCP AI] {model} Exception: {e}")
                time.sleep(3)

    print("WARN: All AI models busy/failed, keeping fallback notes.")
    return top_picks


def main():
    # 1. 先抓基準 SPY
    spy_df = yf.download("SPY", period="15mo", auto_adjust=True, progress=False, threads=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_df = spy_df.dropna(subset=["Close"])
    spy_close = spy_df["Close"]
    spy_ret20 = float((spy_close.iloc[-1] / spy_close.iloc[-21] - 1.0) * 100.0)
    spy_ret60 = float((spy_close.iloc[-1] / spy_close.iloc[-61] - 1.0) * 100.0)
    last_date = str(spy_df.index[-1].date())

    # 2. 第一層：全美股自動海選候選池
    candidates = get_market_candidates()

    # 3. 第二層：每批 40 隻安全下載並精準計分
    results = []
    batch_size = 40
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        try:
            data = yf.download(
                batch,
                period="15mo",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=False
            )
            if len(batch) == 1:
                sym = batch[0]
                df_sym = data[sym] if isinstance(data.columns, pd.MultiIndex) else data
                res = score_stock(df_sym, spy_ret20, spy_ret60)
                if res:
                    res["symbol"] = sym
                    results.append(res)
            else:
                avail = set(data.columns.get_level_values(0))
                for sym in batch:
                    if sym not in avail:
                        continue
                    try:
                        res = score_stock(data[sym], spy_ret20, spy_ret60)
                        if res:
                            res["symbol"] = sym
                            results.append(res)
                    except Exception:
                        continue
        except Exception as e:
            print(f"Batch {i}-{i + len(batch)} error: {e}")

        if i + batch_size < len(candidates):
            time.sleep(1.5)

    results.sort(key=lambda x: (-x["score"], x["atr_ratio"]))
    top_picks = enrich_top_picks_with_ai(results[:6])

    hkt_now = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%m/%d %H:%M")
    output = {
        "trade_date": last_date,
        "updated_hkt": hkt_now,
        "scanned_count": len(results),
        "top_picks": top_picks
    }

    os.makedirs("data", exist_ok=True)
    with open("data/vcp_radar.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Successfully updated data/vcp_radar.json (Full-US funnel -> {len(results)} scored)")


if __name__ == "__main__":
    main()
