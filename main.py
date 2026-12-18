import os
import io
import html
import asyncio
import json
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import ccxt.async_support as ccxt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, KeyboardButton, ReplyKeyboardMarkup

BOT_TOKEN = os.environ["BOT_TOKEN"].strip()
ALLOWED_IDS = {int(x.strip()) for x in os.environ.get("ALLOWED_IDS", "").split(",") if x.strip().isdigit()}
STATE_FILE = "bot_state.json"
LOCAL_TZ = timezone(timedelta(hours=8))
ENTRY_START_HOUR = 8
ENTRY_END_HOUR = 23
SCAN_INTERVAL_SEC = 300
TRACKER_INTERVAL_SEC = 30
MIN_24H_VOLUME_USDT = 4_000_000
MAX_CONCURRENT_REQUESTS = 4
MAX_OPEN_TRADES = 3
MAX_PER_SIDE = 2
SAME_SIDE_COOLDOWN_SEC = 1800

DEFAULT_USER_CFG = {"deposit": 10.00, "start_deposit": 10.0, "margin_pct": 20.0}
user_configs: Dict[str, dict] = {}
stats_data = {"wins": 0, "losses": 0, "total_pnl": 0.0}

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
subscribers = set(ALLOWED_IDS)
sent_signals_cache: Dict[str, float] = {}
last_direction_time: Dict[str, float] = {"LONG": 0.0, "SHORT": 0.0}
active_trades: Dict[str, dict] = {}
awaiting_coin_input = set()


def get_user_cfg(user_id: int) -> dict:
    uid_str = str(user_id)
    if uid_str not in user_configs:
        user_configs[uid_str] = dict(DEFAULT_USER_CFG)
    cfg = user_configs[uid_str]
    if "margin_pct" not in cfg:
        cfg["margin_pct"] = 20.0
    return cfg


def get_primary_cfg() -> dict:
    for uid in sorted(subscribers):
        return get_user_cfg(uid)
    return dict(DEFAULT_USER_CFG)


def is_authorized(user_id: int) -> bool:
    if not ALLOWED_IDS:
        return True
    return user_id in ALLOWED_IDS


def is_entry_window() -> bool:
    now_local = datetime.now(LOCAL_TZ)
    return ENTRY_START_HOUR <= now_local.hour < ENTRY_END_HOUR


def save_state():
    try:
        data = {
            "subscribers": list(subscribers),
            "user_configs": user_configs,
            "stats_data": stats_data,
            "active_trades": active_trades,
            "sent_signals_cache": sent_signals_cache,
            "last_direction_time": last_direction_time,
        }
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error(f"Ошибка сохранения: {e}")


def load_state():
    global subscribers, user_configs, stats_data, active_trades, sent_signals_cache, last_direction_time
    subscribers.update(ALLOWED_IDS)
    if not os.path.exists(STATE_FILE):
        for uid in subscribers:
            get_user_cfg(uid)
        save_state()
        return
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        subscribers.update(data.get("subscribers", []))
        subscribers.update(ALLOWED_IDS)
        stats_data.update(data.get("stats_data", {}))
        sent_signals_cache = data.get("sent_signals_cache", {})
        last_direction_time.update(data.get("last_direction_time", {}))
        active_trades = data.get("active_trades", {})
        saved_configs = data.get("user_configs", {})
        if saved_configs:
            user_configs.update(saved_configs)
        for uid in subscribers:
            get_user_cfg(uid)
        save_state()
        logging.info(f"Восстановлено: {len(active_trades)} сделок, профилей: {len(user_configs)}.")
    except Exception as e:
        logging.error(f"Ошибка загрузки: {e}")


def get_main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="🚀 Искать пробой 48ч + BTC"), KeyboardButton(text="🔍 Анализ монеты")],
            [KeyboardButton(text="📈 Активные сделки"), KeyboardButton(text="📊 Статистика сделок")],
            [KeyboardButton(text="⚙️ Мой депозит и маржа")],
        ],
        resize_keyboard=True,
    )


def calc_ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def calc_sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length).mean()


def calc_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    up = high.diff()
    dn = -low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=high.index).ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
    ndi = 100 * pd.Series(ndm, index=high.index).ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def render_trade_chart(df_chart: pd.DataFrame, trade: dict, donch_hi: float, donch_lo: float,
                       adx_val: float, rsi_val: float, vol_ratio: float,
                       closed_status: Optional[str] = None, preview_only: bool = False) -> bytes:
    plot_df = df_chart.iloc[-68:].reset_index(drop=True)
    n_candles = len(plot_df)
    fig = plt.figure(figsize=(12.0, 6.8), dpi=140)
    fig.patch.set_facecolor("#0f131a")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax_vol = fig.add_subplot(gs[1, 0], sharex=ax)

    for a in (ax, ax_vol):
        a.set_facecolor("#131722")
        a.grid(True, color="#232836", linestyle="--", linewidth=0.55, alpha=0.75)
        a.set_axisbelow(True)

    ax.text(0.5, 0.52, f"{trade['symbol']}/USDT · 1H 48H-CHANNEL", transform=ax.transAxes,
            fontsize=22, color="#ffffff", alpha=0.035, ha="center", va="center",
            fontweight="bold", zorder=0)

    vols = plot_df["vol"].astype(float).values if "vol" in plot_df.columns else np.zeros(n_candles)
    for idx, row in plot_df.iterrows():
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        v = float(vols[idx])
        is_up = c >= o
        color = "#00b894" if is_up else "#ff4757"
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.15, zorder=3)
        ax.add_patch(patches.Rectangle((idx - 0.35, min(o, c)), 0.70, max(abs(c - o), (h - l) * 0.015),
                                       facecolor=color, edgecolor=color, zorder=4))
        ax_vol.add_patch(patches.Rectangle((idx - 0.35, 0.0), 0.70, v,
                                           facecolor=color, alpha=0.55, edgecolor="none", zorder=3))

    max_vol = float(np.max(vols)) if len(vols) > 0 and np.max(vols) > 0 else 1.0
    ax_vol.set_ylim(0.0, max_vol * 1.18)
    if len(vols) >= 5:
        avg_vol = float(np.mean(vols[-20:]))
        ax_vol.axhline(avg_vol, color="#94a3b8", linestyle=":", linewidth=0.8, alpha=0.6, zorder=4)

    if "EMA_50" in plot_df.columns:
        ax.plot(plot_df.index, plot_df["EMA_50"], color="#29b6f6", linewidth=2.6, alpha=0.18, zorder=4)
        ax.plot(plot_df.index, plot_df["EMA_50"], color="#38bdf8", linewidth=1.45, alpha=0.95, label="EMA 50", zorder=5)

    sl_draw = float(trade.get("orig_sl") or trade["sl"])
    if preview_only:
        vis_low = min(float(plot_df["low"].min()), donch_lo)
        vis_high = max(float(plot_df["high"].max()), donch_hi)
    else:
        vis_low = min(plot_df["low"].min(), sl_draw, trade["tp1"], trade["tp2"], donch_lo)
        vis_high = max(plot_df["high"].max(), sl_draw, trade["tp1"], trade["tp2"], donch_hi)

    pad = (vis_high - vis_low) * 0.14
    y_min, y_max = vis_low - pad, vis_high + pad
    ax.set_ylim(y_min, y_max)

    if preview_only:
        box_start_x, box_width = float(n_candles), 0.0
        right_edge = n_candles + 2
    elif closed_status and "ts" in plot_df.columns:
        matching = plot_df.index[plot_df["ts"] >= (trade["created_at"] * 1000.0 - 3_600_000)].tolist()
        first_match = next(iter(matching), None)
        box_start_x = float(first_match) if first_match is not None else max(0.0, n_candles - 10.0)
        box_width = max(1.5, (n_candles - 0.5) - box_start_x)
        right_edge = n_candles + 4
    else:
        box_start_x, box_width = n_candles - 1.2, 15.0
        right_edge = n_candles + box_width + 1.5
    ax.set_xlim(-1, right_edge)

    ax.axhline(donch_hi, color="#f59e0b", linestyle="-.", linewidth=1.1, alpha=0.75, zorder=3)
    ax.axhline(donch_lo, color="#3b82f6", linestyle="-.", linewidth=1.1, alpha=0.75, zorder=3)

    if preview_only:
        ax.axhline(trade["entry"], color="#38bdf8", linestyle="--", linewidth=1.35, zorder=6)
        ax.text(0.6, trade["entry"], f" ЦЕНА: {trade['entry']} ", color="#ffffff", fontsize=8.5,
                fontweight="bold", va="bottom",
                bbox=dict(facecolor="#0284c7", edgecolor="none", boxstyle="round,pad=0.25"), zorder=7)
        title_txt = f"BingX Futures · {trade['symbol']}/USDT · КАНАЛ 48Ч (1H) · ADX {adx_val:.1f}"
    else:
        is_long = trade["direction"] == "LONG"
        is_be = abs(float(trade["sl"]) - float(trade["entry"])) < 1e-12
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], trade["tp2"])), box_width,
                                       abs(trade["tp2"] - trade["entry"]),
                                       facecolor="#00b894", alpha=0.16, edgecolor="none", zorder=2))
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], sl_draw)), box_width,
                                       abs(trade["entry"] - sl_draw),
                                       facecolor="#ff4757", alpha=0.20, edgecolor="none", zorder=2))

        marker_y = trade["entry"] - (vis_high - vis_low) * 0.025 if is_long else trade["entry"] + (vis_high - vis_low) * 0.025
        ax.scatter([box_start_x], [marker_y], marker="^" if is_long else "v", s=85,
                   color="#00e676" if is_long else "#ff5252", edgecolors="#ffffff", linewidths=0.8, zorder=8)

        lx = box_start_x + 0.45
        ax.hlines(trade["tp1"], box_start_x, box_start_x + box_width, colors="#69f0ae", linestyle="--", linewidth=1.6, zorder=6)
        ax.hlines(trade["tp2"], box_start_x, box_start_x + box_width, colors="#00e676", linewidth=2.3, zorder=6)
        ax.hlines(sl_draw, box_start_x, box_start_x + box_width, colors="#ff4757", linewidth=2.0, zorder=6)
        ax.hlines(trade["entry"], box_start_x, box_start_x + box_width, colors="#e2e8f0", linestyle="--", linewidth=1.3, zorder=6)

        ax.text(lx, trade["tp1"], f" TP1 (50%+БУ · 1.0R): {trade['tp1']} ", color="#0f172a", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#69f0ae", edgecolor="none", boxstyle="round,pad=0.22"), zorder=9)
        ax.text(lx, trade["tp2"], f" TP2 (50% · 2.0R): {trade['tp2']} ", color="#0f172a", fontsize=8.0, fontweight="bold",
                va="center", bbox=dict(facecolor="#00e676", edgecolor="none", boxstyle="round,pad=0.24"), zorder=9)
        ax.text(lx, sl_draw, f" SL (2.2x ATR): {sl_draw} ", color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#e11d48", edgecolor="none", boxstyle="round,pad=0.22"), zorder=9)
        entry_label = f" ВХОД / БУ: {trade['entry']} " if is_be else f" ВХОД: {trade['entry']} "
        ax.text(lx, trade["entry"], entry_label, color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#334155", edgecolor="#94a3b8", linewidth=0.8, boxstyle="round,pad=0.22"), zorder=10)

        status_tag = f"  ·  {closed_status}" if closed_status else ""
        dir_badge = "LONG ▲" if is_long else "SHORT ▼"
        title_txt = f"BingX Futures  ·  {trade['symbol']}/USDT (1H)  ·  {dir_badge} {trade['leverage']}x  ·  ADX {adx_val:.1f}{status_tag}"

    ax.set_title(title_txt, color="#f1f5f9", fontsize=11.0, fontweight="bold", loc="left", pad=12)

    for a in (ax, ax_vol):
        a.yaxis.tick_right()
        a.tick_params(axis="y", colors="#94a3b8", labelsize=8.2)
        a.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        for spine in ["top", "left", "bottom"]:
            a.spines[spine].set_visible(False)
        a.spines["right"].set_color("#232836")

    ax_vol.tick_params(axis="y", labelright=False)
    ax_vol.set_ylabel("VOL", color="#64748b", fontsize=7.5, fontweight="bold")
    ax_vol.yaxis.set_label_position("right")

    if closed_status:
        footer_text = f"ИТОГ СДЕЛКИ: {closed_status}   |   ADX 1H: {adx_val:.1f}   |   RSI 1H: {rsi_val:.1f}"
    elif preview_only:
        footer_text = f"Обзор 1H Канала 48ч   |   ADX: {adx_val:.1f} (нужно >30)   |   Объем: x{vol_ratio:.1f}"
    else:
        footer_text = f"Сетап: Пробой 48ч канала по тренду BTC + 4H   |   ADX: {adx_val:.1f}   |   Объем: x{vol_ratio:.1f}"

    fig.text(0.5, 0.028, footer_text, ha="center", va="center", color="#e2e8f0", fontsize=8.8, fontweight="bold",
             bbox=dict(facecolor="#1e293b", edgecolor="#334155", linewidth=1.0, boxstyle="round,pad=0.55"))
    plt.subplots_adjust(left=0.025, right=0.89, top=0.92, bottom=0.09)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def calculate_breakout_rm(exchange: ccxt.bingx, pair: str, entry: float, sl: float, deposit: float, margin_pct: float):
    limits = exchange.markets.get(pair, {}).get("limits", {})
    max_lev_exchange = int(limits.get("leverage", {}).get("max") or 50)
    min_amount = float(limits.get("amount", {}).get("min") or 0.0)
    min_cost = float(limits.get("cost", {}).get("min") or 2.0)
    sl_dist_pct = (abs(entry - sl) / entry) * 100.0

    if sl_dist_pct < 1.80:
        return False, f"Слишком узкий стоп ({sl_dist_pct:.2f}% < 1.80%)", 1, 0.0, 0.0, 0.0
    if sl_dist_pct > 7.50:
        return False, f"Слишком широкий стоп ({sl_dist_pct:.2f}% > 7.50%)", 1, 0.0, 0.0, 0.0

    margin_usdt = deposit * (margin_pct / 100.0)
    if margin_usdt < 0.5:
        return False, f"Маржа ({margin_usdt:.2f}$) мала", 1, 0.0, 0.0, 0.0

    safe_lev = max(6, min(int(60.0 / sl_dist_pct), max_lev_exchange, 20))
    pos_usdt = margin_usdt * safe_lev
    risk_usdt = pos_usdt * (sl_dist_pct / 100.0)

    if min_amount > 0 and (pos_usdt / entry) < min_amount:
        return False, "Объем меньше мин. лота биржи", safe_lev, margin_usdt, pos_usdt, risk_usdt
    if pos_usdt < min_cost * 1.1:
        return False, f"Позиция ({pos_usdt:.2f}$) меньше мин. ордера BingX ({min_cost}$)", safe_lev, margin_usdt, pos_usdt, risk_usdt

    return True, "OK", safe_lev, margin_usdt, pos_usdt, risk_usdt


def calc_personal_sizing(t: dict, cfg: dict) -> dict:
    dep = float(cfg["deposit"])
    mpct = float(cfg.get("margin_pct", 20.0))
    base_sl = float(t.get("orig_sl") or t["sl"])
    sl_dist_pct = (abs(t["entry"] - base_sl) / t["entry"]) * 100.0
    margin_usdt = round(dep * (mpct / 100.0), 2)
    lev = int(t["leverage"])
    pos_usdt = round(margin_usdt * lev, 2)
    risk_usdt = round(pos_usdt * (sl_dist_pct / 100.0), 2)
    p1 = risk_usdt * 1.00 * 0.50
    p2 = risk_usdt * 2.00 * 0.50
    blended_profit = round(p1 + p2, 2)
    return {
        "deposit": dep, "margin_pct": mpct, "margin_usdt": margin_usdt,
        "pos_usdt": pos_usdt, "risk_usdt": risk_usdt,
        "p1": round(p1, 2), "p2": round(p2, 2), "blended_profit": blended_profit,
    }


def calc_unrealized_pnl(t: dict, curr_price: float, cfg: dict) -> float:
    s = calc_personal_sizing(t, cfg)
    pos_usdt = s["pos_usdt"]
    entry = float(t["entry"])
    if entry <= 0 or pos_usdt <= 0:
        return 0.0
    if t.get("tp1_hit"):
        active_pos = pos_usdt * 0.50
        realized = s["p1"]
    else:
        active_pos = pos_usdt
        realized = 0.0
    if t["direction"] == "LONG":
        pct_move = (curr_price - entry) / entry
    else:
        pct_move = (entry - curr_price) / entry
    return round(realized + active_pos * pct_move, 2)


def format_signal_message(t: dict, vol_ratio: float, rsi: float, adx: float, cfg: dict) -> str:
    icon = "🟢" if t["direction"] == "LONG" else "🔴"
    sl_pct = abs(t["entry"] - t["sl"]) / t["entry"] * 100
    tp1_pct = abs(t["tp1"] - t["entry"]) / t["entry"] * 100
    tp2_pct = abs(t["tp2"] - t["entry"]) / t["entry"] * 100
    s = calc_personal_sizing(t, cfg)
    return (
        f"{icon} 1H BREAKOUT 48Ч + BTC (ADX {adx:.1f}): {t['direction']} · {t['symbol']}/USDT\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚡ ПЛЕЧО: {t['leverage']}x  |  МАРЖА: {s['margin_usdt']:.2f}$ ({s['margin_pct']:.0f}% депо)\n"
        f"📦 Объём позы: {s['pos_usdt']:.2f}$ | Риск стопа: -{s['risk_usdt']:.2f}$\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 ВХОД: {t['entry']}\n"
        f"🛑 СТОП (2.2x ATR): {t['sl']} (-{sl_pct:.2f}%)\n"
        f"🎯 TP1 (50% + SL в БУ · 1.0R): {t['tp1']} (+{tp1_pct:.2f}% · +{s['p1']:.2f}$)\n"
        f"🎯 TP2 (50% финал · 2.0R): {t['tp2']} (+{tp2_pct:.2f}% · +{s['p2']:.2f}$)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 Суммарный профит TP1 + TP2: +{s['blended_profit']:.2f}$\n"
        f"🧠 {t['setup_type']}\n"
        f"📊 Объём 1H: x{vol_ratio:.1f} · RSI 1H: {rsi:.1f}"
    )


async def get_btc_regime(exchange: ccxt.bingx) -> Tuple[bool, bool]:
    try:
        ohlcv_btc = await exchange.fetch_ohlcv("BTC/USDT:USDT", timeframe="4h", limit=75)
        if len(ohlcv_btc) < 55:
            return False, False
        df_btc = pd.DataFrame(ohlcv_btc, columns=["ts", "open", "high", "low", "close", "vol"])
        e50 = calc_ema(df_btc["close"], 50)
        btc_bull = (float(df_btc["close"].iloc[-2]) > float(e50.iloc[-2])) and (float(e50.iloc[-2]) > float(e50.iloc[-5]))
        btc_bear = (float(df_btc["close"].iloc[-2]) < float(e50.iloc[-2])) and (float(e50.iloc[-2]) < float(e50.iloc[-5]))
        return btc_bull, btc_bear
    except Exception as e:
        logging.error(f"Ошибка проверки тренда BTC: {e}")
        return False, False


async def analyze_pair(exchange: ccxt.bingx, pair: str, semaphore: asyncio.Semaphore,
                       btc_bull: bool, btc_bear: bool, manual_check: bool = False):
    async with semaphore:
        symbol = pair.split("/")[0]
        try:
            ohlcv_4h = await exchange.fetch_ohlcv(pair, timeframe="4h", limit=75)
            if len(ohlcv_4h) < 55:
                return None, f"❌ Недостаточно 4H свечей для {symbol}.", None

            df_4h = pd.DataFrame(ohlcv_4h, columns=["ts", "open", "high", "low", "close", "vol"])
            e50_4h = calc_ema(df_4h["close"], 50)
            bull_4h = (float(df_4h["close"].iloc[-2]) > float(e50_4h.iloc[-2])) and (float(e50_4h.iloc[-2]) > float(e50_4h.iloc[-5]))
            bear_4h = (float(df_4h["close"].iloc[-2]) < float(e50_4h.iloc[-2])) and (float(e50_4h.iloc[-2]) < float(e50_4h.iloc[-5]))

            ohlcv_1h = await exchange.fetch_ohlcv(pair, timeframe="1h", limit=95)
            if len(ohlcv_1h) < 60:
                return None, f"❌ Недостаточно 1H свечей для {symbol}.", None

            df_1h = pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "vol"])
            df_1h["EMA_50"] = calc_ema(df_1h["close"], 50)
            df_1h["RSI"] = calc_rsi(df_1h["close"], 14)
            df_1h["ATR"] = calc_atr(df_1h["high"], df_1h["low"], df_1h["close"], 14)
            df_1h["ADX"] = calc_adx(df_1h["high"], df_1h["low"], df_1h["close"], 14)
            df_1h["VOL_SMA"] = calc_sma(df_1h["vol"], 20)

            curr = df_1h.iloc[-2]
            donch_hi = float(df_1h["high"].iloc[-50:-2].max())
            donch_lo = float(df_1h["low"].iloc[-50:-2].min())
            price = float(df_1h.iloc[-1]["close"])
            vol_ratio = float(curr["vol"] / curr["VOL_SMA"]) if curr["VOL_SMA"] > 0 else 1.0
            rsi_val = float(curr["RSI"])
            atr_val = float(curr["ATR"])
            adx_val = float(curr["ADX"])
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))

            c_close = float(curr["close"])
            vol_ok = 1.20 <= vol_ratio <= 5.0
            adx_ok = adx_val >= 30.0

            is_long_break = btc_bull and bull_4h and adx_ok and (c_close > donch_hi) and (price >= donch_hi) and vol_ok and (rsi_val <= 72.0)
            is_short_break = btc_bear and bear_4h and adx_ok and (c_close < donch_lo) and (price <= donch_lo) and vol_ok and (rsi_val >= 28.0)

            if not (is_long_break or is_short_break) and not manual_check:
                return None, "", None

            direction = "LONG" if is_long_break else ("SHORT" if is_short_break else None)
            reject_reason = ""
            sl = tp1 = tp2 = 0.0
            setup_text = ""

            if direction == "LONG":
                sl = price - 2.2 * atr_val
                risk_dist = price - sl
                tp1 = price + risk_dist * 1.00
                tp2 = price + risk_dist * 2.00
                setup_text = f"Пробой 48ч максимума ({p_fmt(donch_hi)}) при бычьем BTC + 4H и ADX {adx_val:.1f}."
            elif direction == "SHORT":
                sl = price + 2.2 * atr_val
                risk_dist = sl - price
                tp1 = price - risk_dist * 1.00
                tp2 = price - risk_dist * 2.00
                setup_text = f"Пробой 48ч минимума ({p_fmt(donch_lo)}) при медвежьем BTC + 4H и ADX {adx_val:.1f}."

            if direction:
                ref_cfg = get_primary_cfg()
                ok, rm_msg, lev, margin, pos_usdt, risk_usdt = calculate_breakout_rm(
                    exchange, pair, price, sl, ref_cfg["deposit"], ref_cfg.get("margin_pct", 20.0)
                )
                if ok:
                    trade = {
                        "id": f"{symbol}{direction}_{int(time.time())}",
                        "symbol": symbol,
                        "direction": direction,
                        "entry": p_fmt(price),
                        "sl": p_fmt(sl),
                        "orig_sl": p_fmt(sl),
                        "tp1": p_fmt(tp1),
                        "tp2": p_fmt(tp2),
                        "tp1_hit": False,
                        "tp1_time": 0.0,
                        "realized_r": 0.0,
                        "setup_type": setup_text,
                        "leverage": lev,
                        "margin_usdt": round(margin, 2),
                        "pos_size_usdt": round(pos_usdt, 2),
                        "risk_usdt": round(risk_usdt, 2),
                        "vol_ratio": round(vol_ratio, 2),
                        "rsi_val": round(rsi_val, 1),
                        "adx_val": round(adx_val, 1),
                        "donch_hi": p_fmt(donch_hi),
                        "donch_lo": p_fmt(donch_lo),
                        "created_at": time.time(),
                    }
                    chart_bytes = await asyncio.to_thread(
                        render_trade_chart, df_1h, trade, p_fmt(donch_hi), p_fmt(donch_lo), adx_val, rsi_val, vol_ratio, None, False
                    )
                    if manual_check:
                        sig_msg = format_signal_message(trade, vol_ratio, rsi_val, adx_val, ref_cfg)
                        return trade, sig_msg, chart_bytes
                    return trade, "", chart_bytes
                else:
                    reject_reason = f"не проходит по РМ ({rm_msg})"

            if manual_check:
                tickers = await exchange.fetch_tickers([pair])
                chg_24h = float(tickers.get(pair, {}).get("percentage") or 0.0)
                chg_sign = "+" if chg_24h >= 0 else ""
                btc_str = "Бычий 🟢 (разрешены LONG)" if btc_bull else ("Медвежий 🔴 (разрешены SHORT)" if btc_bear else "Флэт ⚪ (рынок на паузе)")
                t4_str = "Восходящий 🟢" if bull_4h else ("Нисходящий 🔴" if bear_4h else "Флэт ⚪")
                safe_reason = html.escape(reject_reason) if reject_reason else ""
                why_no = (
                    f"Причина пропуска: {safe_reason}."
                    if safe_reason
                    else f"Сейчас нет пробоя 48ч канала по тренду BTC при ADX >= 30 (текущий ADX: {adx_val:.1f})."
                )
                preview_trade = {
                    "symbol": symbol, "direction": "LONG" if bull_4h else "SHORT",
                    "entry": p_fmt(price), "sl": p_fmt(price), "orig_sl": p_fmt(price),
                    "tp1": p_fmt(price), "tp2": p_fmt(price), "leverage": 12, "created_at": time.time(),
                }
                preview_chart = await asyncio.to_thread(
                    render_trade_chart, df_1h, preview_trade, p_fmt(donch_hi), p_fmt(donch_lo), adx_val, rsi_val, vol_ratio, None, True
                )
                report = (
                    f"🔎 КАРТА КАНАЛА 48Ч (1H + BTC): {symbol}/USDT (24ч: {chg_sign}{chg_24h:.2f}%)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Поводырь BTC (4H): {btc_str}\n"
                    f"• Монета: {p_fmt(price)} | Тренд 4H: {t4_str}\n"
                    f"• Верхняя граница 48ч: {p_fmt(donch_hi)} | Нижняя: {p_fmt(donch_lo)}\n"
                    f"• Сила тренда ADX (1H): {adx_val:.1f} · Объём: x{vol_ratio:.2f} · RSI: {rsi_val:.1f}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"({why_no})"
                )
                return None, report, preview_chart

            return None, "", None
        except Exception as e:
            err_safe = html.escape(str(e))
            return (None, f"⚠️ Ошибка анализа {symbol}: {err_safe}", None) if manual_check else (None, "", None)


async def send_signal_with_chart(chat_id: int, text: str, chart_bytes: Optional[bytes], symbol: str, suffix: str = "setup"):
    if chart_bytes:
        photo_file = BufferedInputFile(chart_bytes, filename=f"{symbol}{suffix}.png")
        if len(text) <= 980:
            try:
                await bot.send_photo(chat_id=chat_id, photo=photo_file, caption=text, parse_mode="HTML")
                return
            except Exception as e:
                logging.warning(f"Фоллбэк отправки фото {symbol}: {e}")
        await bot.send_photo(chat_id=chat_id, photo=BufferedInputFile(chart_bytes, filename=f"{symbol}{suffix}.png"), caption=f"📊 {symbol}/USDT", parse_mode="HTML")
        await bot.send_message(chat_id=chat_id, text=text, parse_mode="HTML")
    else:
        await bot.send_message(chat_id=chat_id, text=text, parse_mode="HTML")


async def get_all_liquid_futures(exchange: ccxt.bingx) -> List[str]:
    await exchange.load_markets()
    tickers = await exchange.fetch_tickers()
    valid_pairs = []
    for pair, market in exchange.markets.items():
        base = market.get("base", "")
        if (market.get("swap") and market.get("active") and market.get("quote") == "USDT"
                and pair.endswith(":USDT") and len(base) <= 9 and "2USD" not in base):
            t_info = tickers.get(pair, {})
            quote_vol = float(t_info.get("quoteVolume") or 0.0)
            chg_24h = abs(float(t_info.get("percentage") or 0.0))
            if quote_vol >= MIN_24H_VOLUME_USDT:
                score = chg_24h * np.log1p(quote_vol / 1_000_000.0)
                valid_pairs.append((pair, score))
    valid_pairs.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in valid_pairs[:100]]


async def scan_entire_market(chat_id: Optional[int] = None):
    if not is_entry_window():
        if chat_id:
            now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
            await bot.send_message(chat_id, f"🌙 Сейчас {now_str} (Иркутск). Поиск входов открыт с 08:00 до 23:00.", parse_mode="HTML")
        return
    if len(active_trades) >= MAX_OPEN_TRADES:
        if chat_id:
            await bot.send_message(chat_id, f"🛡 Открыт максимум сделок ({len(active_trades)}/{MAX_OPEN_TRADES}). См. «📈 Активные сделки».", parse_mode="HTML")
        return

    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    found_new_signals, skipped_existing = 0, 0
    try:
        pairs = await get_all_liquid_futures(exchange)
        btc_bull, btc_bear = await get_btc_regime(exchange)
        if not (btc_bull or btc_bear):
            if chat_id:
                await bot.send_message(chat_id, "⚪ Поводырь BTC сейчас во флэте на 4H — новые пробои на паузе для защиты депозита.", parse_mode="HTML")
            return

        logging.info(f"Сканирование {len(pairs)} пар BingX (BTC_BULL={btc_bull}, BTC_BEAR={btc_bear})...")
        results = await asyncio.gather(*[analyze_pair(exchange, pair, semaphore, btc_bull, btc_bear, manual_check=False) for pair in pairs])

        valid_candidates = [r for r in results if r and r[0] is not None]
        valid_candidates.sort(key=lambda r: r[0].get("adx_val", 30.0) * min(r[0].get("vol_ratio", 1.0), 3.5), reverse=True)

        now = time.time()
        state_changed = False

        for trade, msg, chart_bytes in valid_candidates:
            if len(active_trades) >= MAX_OPEN_TRADES:
                break
            direction = trade["direction"]
            same_side_open = sum(1 for t in active_trades.values() if t["direction"] == direction)
            if same_side_open >= MAX_PER_SIDE:
                continue
            cache_key = f"{trade['symbol']}_{direction}"
            if cache_key in active_trades:
                skipped_existing += 1
                continue
            if (now - sent_signals_cache.get(cache_key, 0) < 10800 or
                    now - last_direction_time.get(direction, 0.0) < SAME_SIDE_COOLDOWN_SEC):
                continue

            found_new_signals += 1
            sent_signals_cache[cache_key] = now
            last_direction_time[direction] = now
            active_trades[cache_key] = trade
            state_changed = True

            targets = [chat_id] if chat_id else list(subscribers)
            for sub_id in targets:
                try:
                    personal_text = format_signal_message(
                        trade, trade.get("vol_ratio", 1.0), trade.get("rsi_val", 50.0), trade.get("adx_val", 30.0), get_user_cfg(sub_id)
                    )
                    await send_signal_with_chart(sub_id, personal_text, chart_bytes, trade["symbol"], "setup")
                except Exception as e:
                    logging.error(f"Ошибка отправки {sub_id}: {e}")

        if state_changed:
            save_state()

        if chat_id and found_new_signals == 0:
            btc_mode = "БЫЧИЙ (ищем LONG)" if btc_bull else "МЕДВЕЖИЙ (ищем SHORT)"
            if skipped_existing:
                summary = f"🏁 BTC: {btc_mode}. Проверено {len(pairs)} пар — новых пробоев 48ч канала нет ({skipped_existing} уже в работе)."
            else:
                summary = f"🏁 BTC: {btc_mode}. Проверено {len(pairs)} пар — чистого пробоя 48ч канала при ADX >= 30 сейчас нет."
            await bot.send_message(chat_id, summary, parse_mode="HTML")

    except Exception as e:
        logging.error(f"Ошибка сканирования: {e}")
        if chat_id:
            await bot.send_message(chat_id, f"⚠️ Ошибка сканирования: {html.escape(str(e))}", parse_mode="HTML")
    finally:
        await exchange.close()


async def build_closed_chart_bytes(exchange: ccxt.bingx, pair: str, trade: dict, status_label: str) -> Optional[bytes]:
    for attempt in range(3):
        try:
            ohlcv = await exchange.fetch_ohlcv(pair, timeframe="1h", limit=75)
            if len(ohlcv) < 40:
                return None
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "vol"])
            df["EMA_50"] = calc_ema(df["close"], 50)
            df["RSI"] = calc_rsi(df["close"], 14)
            rsi_now = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 50.0
            d_hi = float(trade.get("donch_hi") or df["high"].max())
            d_lo = float(trade.get("donch_lo") or df["low"].min())
            adx_v = float(trade.get("adx_val") or 30.0)
            return await asyncio.to_thread(
                render_trade_chart, df, trade, d_hi, d_lo, adx_v, rsi_now, 1.0, status_label, False
            )
        except Exception as e:
            logging.warning(f"Попытка {attempt + 1}/3 графика {trade['symbol']}: {e}")
            if attempt < 2:
                await asyncio.sleep(1.5)
    return None


async def check_and_process_trades(lookback_candles: int = 5):
    if not active_trades:
        return
    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        await exchange.load_markets()
        tickers = await exchange.fetch_tickers()
        closed_keys = []
        state_changed = False

        for key, t in list(active_trades.items()):
            pair = f"{t['symbol']}/USDT:USDT"
            ticker = tickers.get(pair)
            if not ticker or not ticker.get("last"):
                continue

            curr_price = float(ticker["last"])
            high_check = low_check = curr_price
            since_ts = float(t.get("tp1_time") or t["created_at"])

            try:
                candles = await exchange.fetch_ohlcv(pair, timeframe="1m", limit=lookback_candles * 3)
                for candle in candles:
                    if (candle[0] / 1000.0) >= since_ts:
                        high_check = max(high_check, float(candle[2]))
                        low_check = min(low_check, float(candle[3]))
            except Exception:
                pass

            is_long = t["direction"] == "LONG"
            just_hit_tp1 = False

            if not t.get("tp1_hit"):
                hit_tp1 = (high_check >= t["tp1"]) if is_long else (low_check <= t["tp1"])
                if hit_tp1:
                    t["tp1_hit"] = True
                    t["tp1_time"] = time.time()
                    t["sl"] = t["entry"]
                    t["realized_r"] = 0.50
                    state_changed = True
                    just_hit_tp1 = True

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(cfg["deposit"] + s["p1"], 2)
                        msg_tp1 = (
                            f"✅ ВЗЯТ TP1 (1.0R) · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Зафиксировано 50% позы: +{s['p1']:.2f}$\n"
                            f"• Стоп переведён в БЕЗУБЫТОК ({t['entry']}) — остаток 50% без риска!\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await bot.send_message(sub_id, msg_tp1, parse_mode="HTML")
                        except Exception:
                            pass

            if just_hit_tp1:
                continue

            hit_tp2 = (high_check >= t["tp2"]) if is_long else (low_check <= t["tp2"])
            hit_sl = (low_check <= t["sl"]) if is_long else (high_check >= t["sl"])

            if hit_tp2 or hit_sl:
                closed_keys.append(key)
                state_changed = True

                if hit_tp2:
                    final_r = 1.50
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * final_r, 2)
                    closed_label = "TP1 + TP2 ВЗЯТЫ (+1.5R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(cfg["deposit"] + s["p2"], 2)
                        msg = (
                            f"🏆 ОБА ТЕЙКА ВЗЯТЫ (TP2 · 2.0R)! · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Финал 50%: +{s['p2']:.2f}$ | Суммарно: +{s['blended_profit']:.2f}$\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, msg, closed_chart, t["symbol"], "result")
                        except Exception:
                            pass

                elif t.get("tp1_hit"):
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * 0.50, 2)
                    closed_label = "TP1 + ОСТАТОК В БУ (+0.5R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        msg = (
                            f"🛡 ОСТАТОК ЗАКРЫТ ПО БЕЗУБЫТКУ ({t['entry']}) · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Прибыль от TP1 сохранена (+0.5R)!\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, msg, closed_chart, t["symbol"], "result")
                        except Exception:
                            pass

                else:
                    stats_data["losses"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] - t["risk_usdt"], 2)
                    closed_label = "STOP-LOSS (-1R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(max(1.0, cfg["deposit"] - s["risk_usdt"]), 2)
                        msg = (
                            f"🛑 СРАБОТАЛ STOP-LOSS · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Вход: {t['entry']} → Стоп: {t['sl']}\n"
                            f"• Убыток: -{s['risk_usdt']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, msg, closed_chart, t["symbol"], "result")
                        except Exception:
                            pass

        for k in closed_keys:
            active_trades.pop(k, None)
        if state_changed:
            save_state()

    except Exception as e:
        logging.error(f"Ошибка трекера: {e}")
    finally:
        await exchange.close()


async def track_active_trades():
    while True:
        await asyncio.sleep(TRACKER_INTERVAL_SEC)
        await check_and_process_trades(lookback_candles=5)


async def background_scanner():
    while True:
        if subscribers and is_entry_window():
            await scan_entire_market(chat_id=None)
        await asyncio.sleep(SCAN_INTERVAL_SEC)


@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    subscribers.add(message.from_user.id)
    cfg = get_user_cfg(message.from_user.id)
    awaiting_coin_input.discard(message.from_user.id)
    save_state()

    mode_now = "🟢 Активен (окно входов 08:00–23:00)" if is_entry_window() else "🌙 Ночной режим (пауза новых входов до 08:00)"
    await message.answer(
        f"🎯 Снайпер 1H Пробоя 48ч + Фильтр BTC + ADX > 30 (Маржа 20%) запущен!\n\n"
        f"• Статус сейчас: {mode_now}\n"
        f"• Выход: 50% на TP1 (1.0R + перевод SL в БУ) · 50% на TP2 (2.0R)\n"
        f"• Твой депозит: {cfg['deposit']:.2f}$ · Маржа на вход: {cfg.get('margin_pct', 20.0):.0f}%\n"
        f"• Безопасная остановка сервера: /stop",
        reply_markup=get_main_keyboard(),
        parse_mode="HTML"
    )


@dp.message(Command("stop"))
async def cmd_stop(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    save_state()
    await message.answer("🛑 Состояние и балансы сохранены! Останавливаю бот для записи кэша в GitHub Actions...", parse_mode="HTML")
    await asyncio.sleep(1.0)
    os._exit(0)


@dp.message(Command("reset_all"))
async def cmd_reset_all(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    for uid in subscribers:
        get_user_cfg(uid)
    for uid_str, cfg in user_configs.items():
        cfg["start_deposit"] = 10.0
        cfg["deposit"] = 10.0
        cfg["margin_pct"] = 20.0
    stats_data.update({"wins": 0, "losses": 0, "total_pnl": 0.0})
    active_trades.clear()
    sent_signals_cache.clear()
    last_direction_time.update({"LONG": 0.0, "SHORT": 0.0})
    save_state()
    await message.answer("✅ Полный сброс выполнен: всем установлено 10.00$ (маржа 20%), сделки и статистика обнулены.", parse_mode="HTML")


@dp.message(F.text.in_({"🚀 Искать пробой 48ч + BTC", "🚀 Искать пробой 24ч (1H)", "🚀 Искать тренд-откат"}))
async def btn_scan_all(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    subscribers.add(message.from_user.id)
    get_user_cfg(message.from_user.id)
    save_state()

    if is_entry_window():
        await message.answer("⏳ Проверяю поводыря BTC (4H) и сканирую 100 пар BingX на пробой 48ч канала при ADX >= 30...")
        await scan_entire_market(chat_id=message.chat.id)
    else:
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
        await message.answer(
            f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов на паузе с 23:00 до 08:00.\n"
            f"Открытые сделки продолжают вестись до TP1/TP2 или SL.",
            parse_mode="HTML"
        )


@dp.message(F.text == "🔍 Анализ монеты")
async def btn_ask_coin(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.add(message.from_user.id)
    await message.answer("✍️ Введите тикер монеты (например: SOL, SUI, ONDO, NEAR) — покажу канал 48ч, BTC и ADX:", parse_mode="HTML")


@dp.message(F.text == "📈 Активные сделки")
async def btn_active_trades(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    if not active_trades:
        await message.answer("📭 Сейчас нет активных сделок на отслеживании.")
        return

    cfg = get_user_cfg(message.from_user.id)
    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        tickers = await exchange.fetch_tickers()
        lines = [f"📊 Активные сделки ({len(active_trades)}/{MAX_OPEN_TRADES}):\n"]
        total_unrealized = 0.0
        for t in active_trades.values():
            curr = float(tickers.get(f"{t['symbol']}/USDT:USDT", {}).get("last") or t["entry"])
            pnl = calc_unrealized_pnl(t, curr, cfg)
            total_unrealized = round(total_unrealized + pnl, 2)
            pnl_sign = "+" if pnl >= 0 else ""
            pnl_icon = "🟢" if pnl >= 0 else "🔴"
            s = calc_personal_sizing(t, cfg)
            stage = " · [TP1 взят, SL в БУ]" if t.get("tp1_hit") else ""
            lines.append(
                f"• {t['symbol']} (1H · {t['direction']} {t['leverage']}x · маржа {s['margin_usdt']:.2f}${stage})\n"
                f"  Вход: {t['entry']} → Сейчас: {curr}\n"
                f"  Плавающий PnL: {pnl_icon} {pnl_sign}{pnl:.2f}$ | TP1: {t['tp1']} / TP2: {t['tp2']}"
            )
        tot_sign = "+" if total_unrealized >= 0 else ""
        tot_icon = "🟢" if total_unrealized >= 0 else "🔴"
        lines.append(f"\n💰 Суммарный плавающий PnL: {tot_icon} {tot_sign}{total_unrealized:.2f}$")
        await message.answer("\n".join(lines), parse_mode="HTML")
    finally:
        await exchange.close()


@dp.message(F.text.in_({"📊 Статистика сделок", "📊 Статистика (15 сделок)"}))
async def btn_stats(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    cfg = get_user_cfg(message.from_user.id)
    total_closed = stats_data["wins"] + stats_data["losses"]
    winrate = (stats_data["wins"] / total_closed * 100) if total_closed > 0 else 0.0
    personal_pnl = round(cfg["deposit"] - cfg["start_deposit"], 2)
    sign = "+" if personal_pnl >= 0 else ""

    await message.answer(
        f"📊 Статистика 1H Breakout 48ч + BTC (закрыто: {total_closed}):\n\n"
        f"• Прибыльных сделок (TP / БУ+): {stats_data['wins']}\n"
        f"• Стоп-лоссов: {stats_data['losses']}\n"
        f"• Винрейт: {winrate:.1f}%\n"
        f"• Твой стартовый депозит: {cfg['start_deposit']:.2f}$\n"
        f"• Твой текущий депозит: {cfg['deposit']:.2f}$ ({sign}{personal_pnl:.2f}$)\n\n"
        f"Сбросить твой счет: /reset_stats",
        parse_mode="HTML"
    )


@dp.message(Command("reset_stats"))
async def cmd_reset_stats(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    cfg = get_user_cfg(message.from_user.id)
    cfg["deposit"] = cfg["start_deposit"]
    save_state()
    await message.answer(f"🔄 Твой личный депозит возвращен к {cfg['deposit']:.2f}$.", parse_mode="HTML")


@dp.message(F.text.in_({"⚙️ Мой депозит и маржа", "⚙️ Мой депозит и РМ"}))
async def btn_rm_settings(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    cfg = get_user_cfg(message.from_user.id)
    mpct = cfg.get("margin_pct", 20.0)
    margin_usd = cfg["deposit"] * (mpct / 100.0)

    await message.answer(
        f"💼 Твои личные настройки захода:\n"
        f"• Депозит: {cfg['deposit']:.2f} USDT | Маржа на вход: {mpct:.0f}% ({margin_usd:.2f} USDT)\n"
        f"• Фиксация: 50% на TP1 (1.0R + перевод SL в БУ) · 50% на TP2 (2.0R)\n"
        f"• Фильтр рынка: только по тренду BTC (4H) + пробой 48ч канала + ADX >= 30\n\n"
        f"Изменить: /set ДЕПОЗИТ МАРЖА_% (пример: /set 10 20)",
        parse_mode="HTML"
    )


@dp.message(Command("set"))
async def cmd_set(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    parts = message.text.split()
    if len(parts) != 3:
        await message.answer("Формат: /set ДЕПОЗИТ МАРЖА_% (пример: /set 10 20)", parse_mode="HTML")
        return
    try:
        dep, mpct = float(parts[1]), float(parts[2])
        if dep < 1 or not (2.0 <= mpct <= 50.0):
            raise ValueError
        cfg = get_user_cfg(message.from_user.id)
        cfg.update({"start_deposit": dep, "deposit": dep, "margin_pct": mpct})
        save_state()
        await message.answer(
            f"✅ Профиль обновлён! Депозит: {dep:.2f}$, маржа на заход: {mpct:.0f}% ({dep * mpct / 100:.2f}$).",
            parse_mode="HTML"
        )
    except ValueError:
        await message.answer("⚠️ Введите корректные числа (депозит от 1$, маржа от 2% до 50%).")


@dp.message()
async def handle_coin_query(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    if not message.text:
        return
    text_upper = message.text.strip().upper()

    if len(text_upper) > 4 and text_upper.endswith("USDT"):
        symbol = text_upper.replace("/USDT", "").replace("USDT", "")
    else:
        symbol = text_upper

    if not symbol.isalnum() or len(symbol) > 12:
        if message.from_user.id in awaiting_coin_input:
            await message.answer("⚠️ Введите тикер монеты латиницей, например: SOL или ONDO.", parse_mode="HTML")
        return

    awaiting_coin_input.discard(message.from_user.id)
    wait_msg = await message.answer(f"⏳ Проверяю поводыря BTC и 48ч канал (1H + 4H) для {symbol}/USDT...", parse_mode="HTML")
    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        await exchange.load_markets()
        pair = f"{symbol}/USDT:USDT"
        if pair not in exchange.markets:
            await wait_msg.edit_text(f"❌ Пара {symbol}/USDT не найдена на BingX.", parse_mode="HTML")
            return

        btc_bull, btc_bear = await get_btc_regime(exchange)
        trade, report, chart_bytes = await analyze_pair(exchange, pair, asyncio.Semaphore(1), btc_bull, btc_bear, manual_check=True)
        try:
            await wait_msg.delete()
        except Exception:
            pass

        if report and chart_bytes:
            await send_signal_with_chart(message.chat.id, report, chart_bytes, symbol, "analysis")
        elif report:
            await message.answer(report, parse_mode="HTML")
    except Exception as e:
        await message.answer(f"⚠️ Ошибка: {html.escape(str(e))}", parse_mode="HTML")
    finally:
        await exchange.close()


async def main():
    load_state()
    await check_and_process_trades(lookback_candles=180)
    asyncio.create_task(background_scanner())
    asyncio.create_task(track_active_trades())
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
