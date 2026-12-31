import json
import os
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf
import pandas as pd

# 1. 設定追蹤嘅板塊／主題 ETF
SECTOR_ETFS = {
    "XLK": "科技", "SMH": "半導體", "IGV": "軟件", "XLF": "金融",
    "XLE": "能源", "XLV": "醫療", "XBI": "生技", "XLI": "工業",
    "XLY": "非必需消費", "XLP": "必需消費", "XLC": "通訊",
    "XLU": "公用", "XLB": "原材料", "XLRE": "房地產", "IWM": "小盤股"
}

# 2. 設定異常爆量掃描名單（可隨時加減你平時睇開嘅股）
WATCHLIST = [
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AVGO",
    "AMD", "TSM", "PLTR", "MU", "ARM", "MRVL", "CRWD", "PANW",
    "NFLX", "JPM", "GS", "LLY", "UNH", "XOM", "COIN", "MSTR",
    "APP", "VRT", "VST", "CEG", "ORCL", "CRM"
]

def get_fear_and_greed(vix_val):
    """抓取 CNN Fear & Greed；失敗則用 VIX 做備用估算"""
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"
        }
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            fg = r.json()["fear_and_greed"]
            score = round(fg["score"])
            rating = fg["rating"]
            return score, translate_rating(rating)
    except Exception as e:
        print(f"CNN F&G fallback triggered: {e}")

    # 備用：VIX 12(極度貪婪) ~ 35(極度恐慌) 映射到 0-100
    score = int(max(5, min(95, 100 - (vix_val - 12) * 3.8)))
    label = "極度恐慌" if score < 25 else "恐慌" if score < 45 else "中性" if score < 55 else "貪婪" if score < 75 else "極度貪婪"
    return score, label

def translate_rating(rating):
    mapping = {
        "extreme fear": "極度恐慌",
        "fear": "恐慌",
        "neutral": "中性",
        "greed": "貪婪",
        "extreme greed": "極度貪婪"
    }
    return mapping.get(str(rating).lower(), "中性")

def analyze_ticker(df_t):
    df_t = df_t.dropna(subset=["Close", "Volume"])
    if len(df_t) < 6:
        return None
    close = df_t["Close"]
    vol = df_t["Volume"]

    pct_1d = float((close.iloc[-1] / close.iloc[-2] - 1) * 100)
    pct_5d = float((close.iloc[-1] / close.iloc[-6] - 1) * 100)
    avg_vol_20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.iloc[:-1].mean())
    rvol = float(vol.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0
    dollar_vol_m = float(close.iloc[-1] * vol.iloc[-1] / 1e6)

    # 計算連升/連跌日數
    daily_rets = close.pct_change().dropna()
    streak = 0
    if len(daily_rets) > 0:
        last_sign = 1 if daily_rets.iloc[-1] >= 0 else -1
        for r in reversed(daily_rets.values):
            if (r >= 0 and last_sign == 1) or (r < 0 and last_sign == -1):
                streak += last_sign
            else:
                break

    return {
        "price": round(float(close.iloc[-1]), 2),
        "pct_1d": round(pct_1d, 2),
        "pct_5d": round(pct_5d, 2),
        "rvol": round(rvol, 2),
        "dollar_vol_m": round(dollar_vol_m, 1),
        "flow_score": round(pct_1d * rvol, 2),
        "streak": streak
    }

def generate_ai_summary(payload):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    fallback = [
        {"tag": "資金領漲", "text": f"{payload['top_inflow'][0]['name']}({payload['top_inflow'][0]['symbol']}) 升 {payload['top_inflow'][0]['pct_1d']}%，量比 {payload['top_inflow'][0]['rvol']}x"},
        {"tag": "資金流出", "text": f"{payload['top_outflow'][0]['name']}({payload['top_outflow'][0]['symbol']}) 跌 {abs(payload['top_outflow'][0]['pct_1d'])}%，拖累板塊"},
        {"tag": "異常爆量", "text": f"重點留意 {payload['unusual_buy'][0]['symbol']}({payload['unusual_buy'][0]['rvol']}x 量) 資金異動"}
    ]
    if not api_key:
        print("ERROR: GEMINI_API_KEY is empty! Please check GitHub Secrets.")
        return fallback

    prompt = f"""
    你係專業美股交易員。根據以下今日美股收市數據，用香港廣東話寫出剛好 3 條極簡短嘅盤後重點（每條唔好超過 26 個字，方便放喺手機 Widget）。
    數據：{json.dumps(payload, ensure_ascii=False)}

    必須輸出純 JSON Array 格式，包含 3 個物件，每個物件有 "tag"（剛好4個字，例如：連買連賣、異常爆量、資金轉向、大盤情緒）同 "text"（具體數字＋板塊或個股代號）。
    """

    endpoints = [
        ("AI Studio", f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"),
        ("Express Mode", f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent?key={api_key}")
    ]
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3}
    }

    for mode_name, url in endpoints:
        try:
            resp = requests.post(url, json=body, timeout=20)
            print(f"[{mode_name}] HTTP {resp.status_code}")
            if resp.status_code == 200:
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                parsed = json.loads(raw_text)
                if isinstance(parsed, list) and len(parsed) >= 3:
                    print(f"SUCCESS: AI summary generated via {mode_name}")
                    return parsed[:3]
            else:
                print(f"[{mode_name}] Error: {resp.text[:250]}")
        except Exception as e:
            print(f"[{mode_name}] Exception: {e}")

    return fallback

def main():
    all_tickers = ["SPY", "QQQ", "^VIX"] + list(SECTOR_ETFS.keys()) + WATCHLIST
    data = yf.download(all_tickers, period="2mo", group_by="ticker", auto_adjust=True, progress=False)

    # 大盤指標
    spy = analyze_ticker(data["SPY"])
    qqq = analyze_ticker(data["QQQ"])
    vix_close = round(float(data["^VIX"]["Close"].dropna().iloc[-1]), 2)
    fg_score, fg_label = get_fear_and_greed(vix_close)

    # 板塊統計
    sectors = []
    up_count = 0
    for sym, name in SECTOR_ETFS.items():
        if sym in data.columns.get_level_values(0):
            stats = analyze_ticker(data[sym])
            if stats:
                stats["symbol"] = sym
                stats["name"] = name
                sectors.append(stats)
                if stats["pct_1d"] >= 0:
                    up_count += 1

    sectors_sorted = sorted(sectors, key=lambda x: x["flow_score"], reverse=True)
    top_inflow = sectors_sorted[:3]
    top_outflow = sorted(sectors, key=lambda x: x["flow_score"])[:3]

    # 異常爆量個股
    stocks = []
    for sym in WATCHLIST:
        if sym in data.columns.get_level_values(0):
            stats = analyze_ticker(data[sym])
            if stats:
                stats["symbol"] = sym
                stocks.append(stats)

    unusual_buy = sorted([s for s in stocks if s["pct_1d"] > 0], key=lambda x: x["rvol"], reverse=True)[:3]
    unusual_sell = sorted([s for s in stocks if s["pct_1d"] < 0], key=lambda x: x["rvol"], reverse=True)[:3]

    # 確保就算大單邊市都有 3 隻填位
    if len(unusual_buy) < 3:
        unusual_buy = sorted(stocks, key=lambda x: x["pct_1d"], reverse=True)[:3]
    if len(unusual_sell) < 3:
        unusual_sell = sorted(stocks, key=lambda x: x["pct_1d"])[:3]

    # 取得最後交易日
    last_date = str(data["SPY"].dropna().index[-1].date())
    hkt_now = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%m/%d %H:%M")

    result = {
        "trade_date": last_date,
        "updated_hkt": hkt_now,
        "market": {
            "spy_pct": spy["pct_1d"],
            "qqq_pct": qqq["pct_1d"],
            "vix": vix_close,
            "fg_score": fg_score,
            "fg_label": fg_label,
            "sectors_up": up_count,
            "sectors_total": len(sectors)
        },
        "top_inflow": top_inflow,
        "top_outflow": top_outflow,
        "unusual_buy": unusual_buy,
        "unusual_sell": unusual_sell
    }

    result["ai_summary"] = generate_ai_summary({
        "market": result["market"],
        "top_inflow": top_inflow,
        "top_outflow": top_outflow,
        "unusual_buy": unusual_buy,
        "unusual_sell": unusual_sell
    })

    os.makedirs("data", exist_ok=True)
    with open("data/us_tide.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Successfully updated data/us_tide.json")

if __name__ == "__main__":
    main()
