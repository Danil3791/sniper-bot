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
ENTRY_END_HOUR = 21
TF_EXEC = "15m"
TF_HTF = "1h"
SCAN_INTERVAL_SEC = 180
TRACKER_INTERVAL_SEC = 25
MIN_24H_VOLUME_USDT = 3_500_000
MAX_CONCURRENT_REQUESTS = 4
MAX_OPEN_TRADES = 3
SAME_SIDE_COOLDOWN_SEC = 900

DEFAULT_USER_CFG = {"deposit": 10.00, "start_deposit": 10.0, "risk_pct": 4.0}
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
    return user_configs[uid_str]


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
            [KeyboardButton(text="🚀 Искать свип по тренду"), KeyboardButton(text="🔍 Анализ монеты")],
            [KeyboardButton(text="📈 Активные сделки"), KeyboardButton(text="📊 Статистика сделок")],
            [KeyboardButton(text="⚙️ Мой депозит и РМ")],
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


def find_liquidity_zones(df_1h: pd.DataFrame) -> Tuple[List[float], List[float], List[dict], List[dict]]:
    n = len(df_1h)
    hist = df_1h.iloc[:-2]
    highs, lows = hist["high"].values, hist["low"].values
    resistances, supports = [], []
    
    for window in (4, 7):
        for i in range(window, len(highs) - window):
            if highs[i] == max(highs[i - window : i + window + 1]):
                resistances.append(float(highs[i]))
            if lows[i] == min(lows[i - window : i + window + 1]):
                supports.append(float(lows[i]))
                
    atr_1h = calc_atr(df_1h["high"], df_1h["low"], df_1h["close"], 14)
    demand_zones, supply_zones = [], []
    
    for i in range(10, n - 4):
        c_open = float(df_1h["open"].iloc[i])
        c_high = float(df_1h["high"].iloc[i])
        c_low = float(df_1h["low"].iloc[i])
        c_close = float(df_1h["close"].iloc[i])
        cur_atr = float(atr_1h.iloc[i]) if not np.isnan(atr_1h.iloc[i]) else (c_high - c_low)
        if cur_atr <= 0:
            continue
            
        n1_close = float(df_1h["close"].iloc[i + 1])
        n2_close = float(df_1h["close"].iloc[i + 2])
        n2_low = float(df_1h["low"].iloc[i + 2])
        n2_high = float(df_1h["high"].iloc[i + 2])
        
        impulse_up = max(n1_close, n2_close) - c_high
        has_bull_fvg = n2_low > c_high
        if c_close <= c_open and (impulse_up >= 1.15 * cur_atr or (has_bull_fvg and impulse_up >= 0.8 * cur_atr)):
            zone_low, zone_high = c_low, max(c_open, c_close)
            subsequent_closes = df_1h["close"].iloc[i + 2 : n - 2]
            if len(subsequent_closes) == 0 or float(subsequent_closes.min()) >= zone_low * 0.992:
                if not any(abs(z["low"] - zone_low) < 0.35 * cur_atr for z in demand_zones):
                    demand_zones.append({"low": zone_low, "high": zone_high, "idx": i})
                    
        impulse_dn = c_low - min(n1_close, n2_close)
        has_bear_fvg = n2_high < c_low
        if c_close >= c_open and (impulse_dn >= 1.15 * cur_atr or (has_bear_fvg and impulse_dn >= 0.8 * cur_atr)):
            zone_high, zone_low = c_high, min(c_open, c_close)
            subsequent_closes = df_1h["close"].iloc[i + 2 : n - 2]
            if len(subsequent_closes) == 0 or float(subsequent_closes.max()) <= zone_high * 1.008:
                if not any(abs(z["high"] - zone_high) < 0.35 * cur_atr for z in supply_zones):
                    supply_zones.append({"low": zone_low, "high": zone_high, "idx": i})
                    
    demand_zones.sort(key=lambda z: z["idx"], reverse=True)
    supply_zones.sort(key=lambda z: z["idx"], reverse=True)
    return sorted(list(set(resistances))), sorted(list(set(supports)), reverse=True), demand_zones, supply_zones


def render_trade_chart(df_chart: pd.DataFrame, trade: dict, resistances_1h: List[float], supports_1h: List[float],
                       demand_zones: List[dict], supply_zones: List[dict], rsi_val: float, vol_ratio: float,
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

    ax.text(0.5, 0.52, f"{trade['symbol']}/USDT · 15m", transform=ax.transAxes,
            fontsize=28, color="#ffffff", alpha=0.035, ha="center", va="center",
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
        ax.plot(plot_df.index, plot_df["EMA_50"], color="#38bdf8", linewidth=1.35, alpha=0.95, label="EMA 50", zorder=5)

    sl_draw = float(trade.get("orig_sl") or trade["sl"])

    if preview_only:
        vis_low = float(plot_df["low"].min())
        vis_high = float(plot_df["high"].max())
    else:
        vis_low = min(plot_df["low"].min(), sl_draw, trade["tp1"], trade["tp2"])
        vis_high = max(plot_df["high"].max(), sl_draw, trade["tp1"], trade["tp2"])

    pad = (vis_high - vis_low) * 0.14
    y_min, y_max = vis_low - pad, vis_high + pad
    ax.set_ylim(y_min, y_max)

    if preview_only:
        box_start_x, box_width = float(n_candles), 0.0
        right_edge = n_candles + 2
    elif closed_status and "ts" in plot_df.columns:
        matching = plot_df.index[plot_df["ts"] >= (trade["created_at"] * 1000.0 - 900_000)].tolist()
        first_match = next(iter(matching), None)
        box_start_x = float(first_match) if first_match is not None else max(0.0, n_candles - 12.0)
        box_width = max(1.5, (n_candles - 0.5) - box_start_x)
        right_edge = n_candles + 4
    else:
        box_start_x, box_width = n_candles - 1.2, 16.0
        right_edge = n_candles + box_width + 1.5
    ax.set_xlim(-1, right_edge)

    for dz in demand_zones:
        if dz["high"] >= y_min and dz["low"] <= y_max:
            z_lo, z_hi = max(dz["low"], y_min), min(dz["high"], y_max)
            ax.add_patch(patches.Rectangle((-1, z_lo), right_edge + 1, z_hi - z_lo,
                                           facecolor="#06b6d4", alpha=0.15, edgecolor="#06b6d4", linewidth=0.85, zorder=1))
            ax.text(0.4, (z_lo + z_hi) / 2.0, " DEMAND (1H) ", color="#22d3ee", fontsize=7.5, fontweight="bold",
                    va="center", bbox=dict(facecolor="#0f172a", edgecolor="#06b6d4", alpha=0.75, pad=1.2), zorder=2)

    for sz in supply_zones:
        if sz["high"] >= y_min and sz["low"] <= y_max:
            z_lo, z_hi = max(sz["low"], y_min), min(sz["high"], y_max)
            ax.add_patch(patches.Rectangle((-1, z_lo), right_edge + 1, z_hi - z_lo,
                                           facecolor="#f59e0b", alpha=0.15, edgecolor="#f59e0b", linewidth=0.85, zorder=1))
            ax.text(0.4, (z_lo + z_hi) / 2.0, " SUPPLY (1H) ", color="#fbbf24", fontsize=7.5, fontweight="bold",
                    va="center", bbox=dict(facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.75, pad=1.2), zorder=2)

    for res in resistances_1h:
        if y_min <= res <= y_max:
            ax.axhline(res, color="#f59e0b", linestyle=":", linewidth=0.85, alpha=0.45, zorder=2)
    for sup in supports_1h:
        if y_min <= sup <= y_max:
            ax.axhline(sup, color="#3b82f6", linestyle=":", linewidth=0.85, alpha=0.45, zorder=2)

    if preview_only:
        ax.axhline(trade["entry"], color="#38bdf8", linestyle="--", linewidth=1.35, zorder=6)
        ax.text(0.6, trade["entry"], f" ТЕКУЩАЯ ЦЕНА: {trade['entry']} ", color="#ffffff", fontsize=8.5,
                fontweight="bold", va="bottom",
                bbox=dict(facecolor="#0284c7", edgecolor="none", boxstyle="round,pad=0.25"), zorder=7)
        title_txt = f"BingX Futures · {trade['symbol']}/USDT · КАРТА ЛИКВИДНОСТИ И ТРЕНДА (1H + 15m)"
    else:
        is_long = trade["direction"] == "LONG"
        is_be = abs(float(trade["sl"]) - float(trade["entry"])) < 1e-12
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], trade["tp2"])), box_width,
                                       abs(trade["tp2"] - trade["entry"]),
                                       facecolor="#00b894", alpha=0.16, edgecolor="none", zorder=2))
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], sl_draw)), box_width,
                                       abs(trade["entry"] - sl_draw),
                                       facecolor="#ff4757", alpha=0.18, edgecolor="none", zorder=2))

        marker_y = trade["entry"] - (vis_high - vis_low) * 0.025 if is_long else trade["entry"] + (vis_high - vis_low) * 0.025
        ax.scatter([box_start_x], [marker_y], marker="^" if is_long else "v", s=85,
                   color="#00e676" if is_long else "#ff5252", edgecolors="#ffffff", linewidths=0.8, zorder=8)

        ax.hlines(trade["tp1"], box_start_x, box_start_x + box_width, colors="#69f0ae", linestyle="--", linewidth=1.6, zorder=6)
        ax.hlines(trade["tp2"], box_start_x, box_start_x + box_width, colors="#00e676", linewidth=2.3, zorder=6)
        ax.hlines(sl_draw, box_start_x, box_start_x + box_width, colors="#ff4757", linewidth=2.0, zorder=6)
        ax.hlines(trade["entry"], box_start_x, box_start_x + box_width, colors="#e2e8f0", linestyle="--", linewidth=1.3, zorder=6)

        lx = box_start_x + 0.45
        ax.text(lx, trade["tp1"], f" TP1 (50%+БУ): {trade['tp1']} ", color="#0f172a", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#69f0ae", edgecolor="none", boxstyle="round,pad=0.22"), zorder=9)
        ax.text(lx, trade["tp2"], f" TP2 (50%): {trade['tp2']} ", color="#0f172a", fontsize=8.0, fontweight="bold",
                va="center", bbox=dict(facecolor="#00e676", edgecolor="none", boxstyle="round,pad=0.24"), zorder=9)
        ax.text(lx, sl_draw, f" SL (за sweep): {sl_draw} ", color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#e11d48", edgecolor="none", boxstyle="round,pad=0.22"), zorder=9)
        entry_label = f" ВХОД / БУ: {trade['entry']} " if is_be else f" ВХОД: {trade['entry']} "
        ax.text(lx, trade["entry"], entry_label, color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#334155", edgecolor="#94a3b8", linewidth=0.8, boxstyle="round,pad=0.22"), zorder=10)

        status_tag = f"  ·  {closed_status}" if closed_status else ""
        dir_badge = "LONG ▲" if is_long else "SHORT ▼"
        title_txt = f"BingX Futures  ·  {trade['symbol']}/USDT  ·  {dir_badge} {trade['leverage']}x  ·  RR 1:{trade['rr2']}{status_tag}"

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
        footer_text = f"ИТОГ СДЕЛКИ: {closed_status}   |   Макс. RR 1:{trade['rr2']}   |   RSI 15m: {rsi_val:.1f}"
    elif preview_only:
        footer_text = f"Режим обзора (Тренд 1H+15m)   |   Объем 15m: x{vol_ratio:.1f}   |   RSI 15m: {rsi_val:.1f}"
    else:
        footer_text = f"Сетап: {trade.get('setup_type', 'Trend Sweep')}   |   RR: 1:{trade['rr1']} / 1:{trade['rr2']}   |   Объем: x{vol_ratio:.1f}"

    fig.text(0.5, 0.028, footer_text, ha="center", va="center", color="#e2e8f0", fontsize=8.8, fontweight="bold",
             bbox=dict(facecolor="#1e293b", edgecolor="#334155", linewidth=1.0, boxstyle="round,pad=0.55"))
    plt.subplots_adjust(left=0.025, right=0.89, top=0.92, bottom=0.09)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def calculate_smart_rm(exchange: ccxt.bingx, pair: str, entry: float, sl: float, deposit: float, risk_pct: float):
    limits = exchange.markets.get(pair, {}).get("limits", {})
    max_lev_exchange = int(limits.get("leverage", {}).get("max") or 50)
    min_amount = float(limits.get("amount", {}).get("min") or 0.0)
    min_cost = float(limits.get("cost", {}).get("min") or 2.0)
    sl_dist_pct = (abs(entry - sl) / entry) * 100.0

    if sl_dist_pct < 0.70:
        return False, f"Слишком узкий стоп ({sl_dist_pct:.2f}% < 0.70%)", 1, 0.0, 0.0, 0.0
    if sl_dist_pct > 2.80:
        return False, f"Слишком широкий стоп ({sl_dist_pct:.2f}% > 2.80%)", 1, 0.0, 0.0, 0.0

    risk_usdt = deposit * (risk_pct / 100.0)
    required_pos_usdt = risk_usdt / (sl_dist_pct / 100.0)
    safe_max_leverage = max(1, int(75.0 / sl_dist_pct))
    recommended_leverage = min(safe_max_leverage, max_lev_exchange, 40)
    required_margin = required_pos_usdt / recommended_leverage

    if required_margin > deposit * 0.9:
        needed_lev = int(np.ceil(required_pos_usdt / (deposit * 0.85)))
        if needed_lev <= min(safe_max_leverage, max_lev_exchange):
            recommended_leverage = needed_lev
            required_margin = required_pos_usdt / recommended_leverage
        else:
            return False, f"Стоп ({sl_dist_pct:.2f}%) великоват для депозита {deposit:.2f}$", recommended_leverage, 0.0, 0.0, risk_usdt

    if min_amount > 0 and (required_pos_usdt / entry) < min_amount:
        return False, "Объем меньше мин. лота биржи", recommended_leverage, required_margin, required_pos_usdt, risk_usdt
    if required_pos_usdt < min_cost * 1.1:
        return False, f"Позиция ({required_pos_usdt:.2f}$) меньше мин. ордера BingX ({min_cost}$)", recommended_leverage, required_margin, required_pos_usdt, risk_usdt

    return True, "OK", recommended_leverage, required_margin, required_pos_usdt, risk_usdt


def calc_personal_sizing(t: dict, cfg: dict) -> dict:
    dep = float(cfg["deposit"])
    rpct = float(cfg["risk_pct"])
    base_sl = float(t.get("orig_sl") or t["sl"])
    sl_dist_pct = (abs(t["entry"] - base_sl) / t["entry"]) * 100.0
    risk_usdt = round(dep * (rpct / 100.0), 2)
    pos_usdt = round(risk_usdt / (sl_dist_pct / 100.0), 2) if sl_dist_pct > 0 else 0.0
    lev = int(t["leverage"])
    margin_usdt = round(pos_usdt / lev, 2) if lev > 0 else 0.0
    p1 = risk_usdt * float(t["rr1"]) * 0.50
    p2 = risk_usdt * float(t["rr2"]) * 0.50
    blended_profit = round(p1 + p2, 2)
    margin_pct = (margin_usdt / dep * 100.0) if dep > 0 else 0.0
    return {
        "deposit": dep, "risk_pct": rpct, "risk_usdt": risk_usdt, "pos_usdt": pos_usdt,
        "margin_usdt": margin_usdt, "p1": round(p1, 2), "p2": round(p2, 2),
        "blended_profit": blended_profit, "margin_pct": margin_pct,
    }


def format_signal_message(t: dict, vol_ratio: float, rsi: float, cfg: dict) -> str:
    icon = "🟢" if t["direction"] == "LONG" else "🔴"
    sl_pct = abs(t["entry"] - t["sl"]) / t["entry"] * 100
    tp1_pct = abs(t["tp1"] - t["entry"]) / t["entry"] * 100
    tp2_pct = abs(t["tp2"] - t["entry"]) / t["entry"] * 100
    s = calc_personal_sizing(t, cfg)

    return (
        f"{icon} TREND SWEEP (ОТБОЙ ПО ТРЕНДУ 1H+15m): {t['direction']} · {t['symbol']}/USDT\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧩 Сетап: {t['setup_type']}\n"
        f"📍 ТВХ: {t['entry']}\n"
        f"🛑 Stop-Loss (за хвост sweep): {t['sl']} (-{sl_pct:.2f}%)\n"
        f"🎯 TP1 (50% + SL в БУ · 1:{t['rr1']}): {t['tp1']} (+{tp1_pct:.2f}%)\n"
        f"🎯 TP2 (50% финал · 1:{t['rr2']}): {t['tp2']} (+{tp2_pct:.2f}%)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🛡 РМ (Твой депозит {s['deposit']:.2f}$ · Риск {s['risk_pct']}%):\n"
        f"• Плечо: {t['leverage']}x · Маржа: {s['margin_usdt']:.2f}$ ({s['margin_pct']:.1f}%)\n"
        f"• Объем позы: {s['pos_usdt']:.2f}$ · Стоп: -{s['risk_usdt']:.2f}$\n"
        f"• Суммарный профит TP1 + TP2: +{s['blended_profit']:.2f}$\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 Объем выкупа (15m): x{vol_ratio:.1f} · RSI (15m): {rsi:.1f}"
    )


async def analyze_pair(exchange: ccxt.bingx, pair: str, semaphore: asyncio.Semaphore, manual_check: bool = False):
    async with semaphore:
        symbol = pair.split("/")[0]
        try:
            ohlcv_1h = await exchange.fetch_ohlcv(pair, timeframe=TF_HTF, limit=140)
            if len(ohlcv_1h) < 55:
                return None, f"❌ Недостаточно 1H свечей для {symbol}.", None

            df_1h = pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "vol"])
            df_1h["EMA_50_1H"] = calc_ema(df_1h["close"], 50)
            df_1h["RSI_1H"] = calc_rsi(df_1h["close"], 14)

            ema50_1h = float(df_1h["EMA_50_1H"].iloc[-2])
            ema50_1h_prev = float(df_1h["EMA_50_1H"].iloc[-5])
            close_1h = float(df_1h["close"].iloc[-2])
            rsi_1h_val = float(df_1h["RSI_1H"].iloc[-2])

            htf_bull = (close_1h > ema50_1h) and (ema50_1h >= ema50_1h_prev)
            htf_bear = (close_1h < ema50_1h) and (ema50_1h <= ema50_1h_prev)

            resistances_1h, supports_1h, demand_zones, supply_zones = find_liquidity_zones(df_1h)

            ohlcv_15m = await exchange.fetch_ohlcv(pair, timeframe=TF_EXEC, limit=75)
            if len(ohlcv_15m) < 55:
                return None, f"❌ Недостаточно 15m свечей для {symbol}.", None

            df_15m = pd.DataFrame(ohlcv_15m, columns=["ts", "open", "high", "low", "close", "vol"])
            df_15m["EMA_50"] = calc_ema(df_15m["close"], 50)
            df_15m["RSI"] = calc_rsi(df_15m["close"], 14)
            df_15m["ATR"] = calc_atr(df_15m["high"], df_15m["low"], df_15m["close"], 14)
            df_15m["VOL_SMA"] = calc_sma(df_15m["vol"], 20)

            curr = df_15m.iloc[-2]
            sweep_win = df_15m.iloc[-5:-1]
            price = float(df_15m.iloc[-1]["close"])
            vol_ratio = float(curr["vol"] / curr["VOL_SMA"]) if curr["VOL_SMA"] > 0 else 1.0
            rsi_val = float(curr["RSI"])
            atr_15m = float(curr["ATR"])
            ema50_15m = float(curr["EMA_50"])
            ema50_15m_prev = float(df_15m["EMA_50"].iloc[-5])
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))

            ltf_bull = (float(curr["close"]) > ema50_15m) and (ema50_15m >= ema50_15m_prev)
            ltf_bear = (float(curr["close"]) < ema50_15m) and (ema50_15m <= ema50_15m_prev)

            c_open, c_close = float(curr["open"]), float(curr["close"])
            c_low, c_high = float(curr["low"]), float(curr["high"])
            c_body = abs(c_close - c_open)
            c_range = max(c_high - c_low, 1e-12)
            healthy_vol = 1.15 <= vol_ratio <= 4.0
            strong_candle = (c_body / c_range) >= 0.40

            sweep_low = float(sweep_win["low"].min())
            matched_demand = next((z for z in demand_zones if sweep_low < z["low"] and c_close > z["high"] and (z["low"] - sweep_low) <= 1.8 * atr_15m), None)
            matched_sup = next((s for s in supports_1h if sweep_low < s and c_close > s and (s - sweep_low) <= 1.8 * atr_15m), None)
            has_long_sweep = (matched_demand is not None) or (matched_sup is not None)

            is_sweep_long = (htf_bull and ltf_bull and has_long_sweep and
                             (c_close > c_open) and strong_candle and healthy_vol and
                             (35 <= rsi_val <= 65) and (rsi_1h_val <= 68))

            sweep_high = float(sweep_win["high"].max())
            matched_supply = next((z for z in supply_zones if sweep_high > z["high"] and c_close < z["low"] and (sweep_high - z["high"]) <= 1.8 * atr_15m), None)
            matched_res = next((r for r in resistances_1h if sweep_high > r and c_close < r and (sweep_high - r) <= 1.8 * atr_15m), None)
            has_short_sweep = (matched_supply is not None) or (matched_res is not None)

            is_sweep_short = (htf_bear and ltf_bear and has_short_sweep and
                              (c_close < c_open) and strong_candle and healthy_vol and
                              (35 <= rsi_val <= 65) and (rsi_1h_val >= 32))

            if not (is_sweep_long or is_sweep_short) and not manual_check:
                return None, "", None

            direction, setup_type, reject_reason = None, "", ""
            sl = tp1 = tp2 = rr1 = rr2 = 0.0

            if is_sweep_long:
                sl = sweep_low - (0.22 * atr_15m)
                risk_dist = price - sl
                if risk_dist <= 0:
                    reject_reason = "некорректный стоп за хвостом sweep"
                else:
                    cand_tp1 = price + risk_dist * 1.05
                    blocked_by_supply = any(
                        (s["low"] * 0.998) <= cand_tp1 and (s["high"] * 1.002) >= price
                        for s in supply_zones
                    )
                    if blocked_by_supply:
                        reject_reason = "на пути до TP1 стоит встречная зона SUPPLY (1H)"
                    else:
                        overhead = sorted([r for r in resistances_1h if r >= price + risk_dist * 1.8] + [s["low"] for s in supply_zones if s["low"] >= price + risk_dist * 1.8])
                        target_wall = next(iter(overhead), None)
                        tp1 = cand_tp1
                        if target_wall is not None:
                            raw_tp2 = target_wall - (0.15 * atr_15m)
                            tp2 = min(max(raw_tp2, price + risk_dist * 2.0), price + risk_dist * 3.0)
                        else:
                            tp2 = price + risk_dist * 2.4
                        rr1 = round((tp1 - price) / risk_dist, 2)
                        rr2 = round((tp2 - price) / risk_dist, 2)
                        zone_label = f"зоны DEMAND ({p_fmt(matched_demand['low'])})" if matched_demand else f"поддержки 1H ({p_fmt(matched_sup)})"
                        direction = "LONG"
                        setup_type = f"Тренд-Sweep ниже {zone_label} + выкуп"

            elif is_sweep_short:
                sl = sweep_high + (0.22 * atr_15m)
                risk_dist = sl - price
                if risk_dist <= 0:
                    reject_reason = "некорректный стоп за хвостом sweep"
                else:
                    cand_tp1 = price - risk_dist * 1.05
                    blocked_by_demand = any(
                        (d["high"] * 1.002) >= cand_tp1 and (d["low"] * 0.998) <= price
                        for d in demand_zones
                    )
                    if blocked_by_demand:
                        reject_reason = "на пути до TP1 стоит встречная зона DEMAND (1H)"
                    else:
                        underfoot = sorted([s for s in supports_1h if s <= price - risk_dist * 1.8] + [d["high"] for d in demand_zones if d["high"] <= price - risk_dist * 1.8], reverse=True)
                        target_wall = next(iter(underfoot), None)
                        tp1 = cand_tp1
                        if target_wall is not None:
                            raw_tp2 = target_wall + (0.15 * atr_15m)
                            tp2 = max(min(raw_tp2, price - risk_dist * 2.0), price - risk_dist * 3.0)
                        else:
                            tp2 = price - risk_dist * 2.4
                        rr1 = round((price - tp1) / risk_dist, 2)
                        rr2 = round((price - tp2) / risk_dist, 2)
                        zone_label = f"зоны SUPPLY ({p_fmt(matched_supply['high'])})" if matched_supply else f"сопротивления 1H ({p_fmt(matched_res)})"
                        direction = "SHORT"
                        setup_type = f"Тренд-Sweep выше {zone_label} + возврат"

            res_fmt = [p_fmt(r) for r in resistances_1h]
            sup_fmt = [p_fmt(s) for s in supports_1h]

            if direction:
                ref_cfg = get_primary_cfg()
                ok, rm_msg, lev, margin, pos_usdt, risk_usdt = calculate_smart_rm(exchange, pair, price, sl, ref_cfg["deposit"], ref_cfg["risk_pct"])
                if ok:
                    trade = {
                        "id": f"{symbol}{direction}{int(time.time())}", "symbol": symbol, "direction": direction,
                        "entry": p_fmt(price), "sl": p_fmt(sl), "orig_sl": p_fmt(sl),
                        "tp1": p_fmt(tp1), "tp2": p_fmt(tp2), "rr1": rr1, "rr2": rr2,
                        "tp1_hit": False, "tp1_time": 0.0, "realized_r": 0.0, "setup_type": setup_type, "leverage": lev,
                        "margin_usdt": round(margin, 2), "pos_size_usdt": round(pos_usdt, 2),
                        "risk_usdt": round(risk_usdt, 2), "vol_ratio": round(vol_ratio, 2),
                        "rsi_val": round(rsi_val, 1), "created_at": time.time(),
                    }
                    chart_bytes = await asyncio.to_thread(render_trade_chart, df_15m, trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_val, vol_ratio, None, False)
                    return trade, "", chart_bytes
                else:
                    reject_reason = f"не проходит по РМ ({rm_msg})"

            if manual_check:
                tickers = await exchange.fetch_tickers([pair])
                chg_24h = float(tickers.get(pair, {}).get("percentage") or 0.0)
                chg_sign = "+" if chg_24h >= 0 else ""
                below_walls = sorted([s for s in supports_1h if s < price] + [d["high"] for d in demand_zones if d["high"] < price], reverse=True)
                above_walls = sorted([r for r in resistances_1h if r > price] + [s["low"] for s in supply_zones if s["low"] > price])
                near_sup = next(iter(below_walls), price * 0.98)
                near_res = next(iter(above_walls), price * 1.02)
                dist_sup_pct = (price - near_sup) / price * 100.0
                dist_res_pct = (near_res - price) / price * 100.0

                if htf_bull and ltf_bull:
                    trend_str = "Бычий 🟢 (ищем ТОЛЬКО LONG)"
                    plan_text = f"Тренд вверх: ждём снятие нижней ликвидности под поддержку {p_fmt(near_sup)} и бычий выкуп."
                elif htf_bear and ltf_bear:
                    trend_str = "Медвежий 🔴 (ищем ТОЛЬКО SHORT)"
                    plan_text = f"Тренд вниз: ждём вынос вверх за сопротивление {p_fmt(near_res)} и медвежий возврат."
                else:
                    trend_str = "Смешанный / Флэт ⚪ (входы на паузе)"
                    plan_text = "Старший 1H и младший 15m не синхронизированы по наклону EMA 50 — ждём чёткое направление."

                safe_reason = html.escape(reject_reason) if reject_reason else ""
                why_no_entry = f"Причина пропуска авто-входа: {safe_reason}." if safe_reason else "Авто-вход сейчас не активен (ждём Sweep по направлению тренда 1H+15m с объёмом >= x1.15)."

                preview_trade = {
                    "symbol": symbol, "direction": "LONG" if htf_bull else "SHORT",
                    "entry": p_fmt(price), "sl": p_fmt(price), "orig_sl": p_fmt(price),
                    "tp1": p_fmt(price), "tp2": p_fmt(price),
                    "leverage": 15, "rr2": 2.4, "created_at": time.time(),
                }
                preview_chart = await asyncio.to_thread(render_trade_chart, df_15m, preview_trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_val, vol_ratio, None, True)
                report = (
                    f"🔎 КАРТА ЛИКВИДНОСТИ ПО ТРЕНДУ (1H + 15m): {symbol}/USDT (24ч: {chg_sign}{chg_24h:.2f}%)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Цена: {p_fmt(price)} | Тренд 1H+15m: {trend_str}\n"
                    f"• Верхняя зона / потолок 1H: {p_fmt(near_res)} (+{dist_res_pct:.2f}%)\n"
                    f"• Нижняя зона / дно 1H: {p_fmt(near_sup)} (-{dist_sup_pct:.2f}%)\n"
                    f"• Объём 15m: x{vol_ratio:.2f} · RSI 15m: {rsi_val:.1f}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🧭 Ориентир:\n{plan_text}\n"
                    f"({why_no_entry})"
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
            quote_vol = float(tickers.get(pair, {}).get("quoteVolume") or 0.0)
            if quote_vol >= MIN_24H_VOLUME_USDT:
                valid_pairs.append((pair, quote_vol))
    valid_pairs.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in valid_pairs]


async def scan_entire_market(chat_id: Optional[int] = None):
    if not is_entry_window():
        if chat_id:
            now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
            await bot.send_message(chat_id, f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов открыт с 08:00 до 21:00.", parse_mode="HTML")
        return
    if len(active_trades) >= MAX_OPEN_TRADES:
        if chat_id:
            await bot.send_message(chat_id, f"🛡 Достигнут лимит сделок ({len(active_trades)}/{MAX_OPEN_TRADES}). См. «📈 Активные сделки».", parse_mode="HTML")
        return

    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    found_new_signals, skipped_existing = 0, 0
    try:
        pairs = await get_all_liquid_futures(exchange)
        logging.info(f"Сканирование {len(pairs)} топ-пар BingX на Trend Sweep 1H+15m...")
        results = await asyncio.gather(*[analyze_pair(exchange, pair, semaphore, manual_check=False) for pair in pairs])

        valid_candidates = [r for r in results if r and r[0] is not None]
        valid_candidates.sort(key=lambda r: r[0].get("rr2", 2.0) * min(r[0].get("vol_ratio", 1.0), 3.5), reverse=True)

        now = time.time()
        state_changed = False

        for trade, msg, chart_bytes in valid_candidates:
            if len(active_trades) >= MAX_OPEN_TRADES:
                break
            direction = trade["direction"]
            cache_key = f"{trade['symbol']}_{direction}"

            if cache_key in active_trades:
                skipped_existing += 1
                continue
            if (now - sent_signals_cache.get(cache_key, 0) < 7200 or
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
                    personal_text = format_signal_message(trade, trade.get("vol_ratio", 1.0), trade.get("rsi_val", 50.0), get_user_cfg(sub_id))
                    await send_signal_with_chart(sub_id, personal_text, chart_bytes, trade["symbol"], "setup")
                except Exception as e:
                    logging.error(f"Ошибка отправки {sub_id}: {e}")

        if state_changed:
            save_state()

        if chat_id and found_new_signals == 0:
            if skipped_existing:
                summary = f"🏁 Проверено {len(pairs)} топ-пар BingX. Новых сетапов нет ({skipped_existing} уже в работе)."
            else:
                summary = f"🏁 Проверено {len(pairs)} топ-пар BingX. Чистого Trend Sweep по тренду 1H+15m сейчас нет."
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
            ohlcv_15m = await exchange.fetch_ohlcv(pair, timeframe=TF_EXEC, limit=50)
            ohlcv_1h = await exchange.fetch_ohlcv(pair, timeframe=TF_HTF, limit=120)
            if len(ohlcv_15m) < 30:
                return None
            df = pd.DataFrame(ohlcv_15m, columns=["ts", "open", "high", "low", "close", "vol"])
            df["EMA_50"] = calc_ema(df["close"], 50)
            df["RSI"] = calc_rsi(df["close"], 14)
            rsi_now = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 50.0
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))
            res_fmt, sup_fmt, demand_zones, supply_zones = [], [], [], []
            if len(ohlcv_1h) >= 50:
                r_1h, s_1h, demand_zones, supply_zones = find_liquidity_zones(pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "vol"]))
                res_fmt, sup_fmt = [p_fmt(r) for r in r_1h], [p_fmt(s) for s in s_1h]

            return await asyncio.to_thread(render_trade_chart, df, trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_now, 1.0, status_label, False)
        except Exception as e:
            logging.warning(f"Попытка {attempt + 1}/3 графика {trade['symbol']}: {e}")
            if attempt < 2:
                await asyncio.sleep(1.5)
    return None


async def check_and_process_trades(lookback_candles: int = 4):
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
                candles = await exchange.fetch_ohlcv(pair, timeframe="5m", limit=lookback_candles)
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
                    t["realized_r"] = round(float(t["rr1"]) * 0.50, 3)
                    state_changed = True
                    just_hit_tp1 = True

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(cfg["deposit"] + s["p1"], 2)
                        msg_tp1 = (
                            f"✅ ВЗЯТ TP1 (1:{t['rr1']}) · {t['symbol']}/USDT ({t['direction']})\n"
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
                    final_r = round(t.get("realized_r", 0.0) + float(t["rr2"]) * 0.50, 2)
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * final_r, 2)
                    closed_label = f"TP1 + TP2 ВЗЯТЫ (+{final_r}R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(cfg["deposit"] + s["p2"], 2)
                        notify_text = (
                            f"🏆 ОБА ТЕЙКА ВЗЯТЫ (TP2 · 1:{t['rr2']})! · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Финал 50%: +{s['p2']:.2f}$ | Суммарно: +{s['blended_profit']:.2f}$\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, notify_text, closed_chart, t["symbol"], "result")
                        except Exception:
                            pass

                elif t.get("tp1_hit"):
                    final_r = round(t.get("realized_r", 0.0), 2)
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * final_r, 2)
                    closed_label = f"TP1 + ОСТАТОК В БУ (+{final_r}R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        notify_text = (
                            f"🛡 ОСТАТОК ЗАКРЫТ ПО БЕЗУБЫТКУ ({t['entry']}) · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Прибыль от TP1 сохранена (+{final_r}R)!\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, notify_text, closed_chart, t["symbol"], "result")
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
                        notify_text = (
                            f"🛑 СРАБОТАЛ STOP-LOSS · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• ТВХ: {t['entry']} → SL: {t['sl']}\n"
                            f"• Убыток: -{s['risk_usdt']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, notify_text, closed_chart, t["symbol"], "result")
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
        await check_and_process_trades(lookback_candles=4)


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
    mode_now = "🟢 Активен (окно новых входов 08:00–21:00)" if is_entry_window() else "🌙 Ночной режим (пауза новых входов до 08:00)"
    await message.answer(
        f"🎯 Снайпер Trend Sweep 1H+15m (Строго по тренду + БУ) запущен!\n\n"
        f"• Статус сейчас: {mode_now}\n"
        f"• Защита от контртренда: LONG только выше EMA 50, SHORT только ниже EMA 50\n"
        f"• Твой депозит: {cfg['deposit']:.2f}$ · Риск: {cfg['risk_pct']}%\n"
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
    stats_data.update({"wins": 0, "losses": 0, "total_pnl": 0.0})
    active_trades.clear()
    sent_signals_cache.clear()
    last_direction_time.update({"LONG": 0.0, "SHORT": 0.0})
    save_state()
    await message.answer("✅ Полный сброс выполнен: всем установлено 10.00$, активные сделки и статистика обнулены.", parse_mode="HTML")


@dp.message(F.text.in_({"🚀 Искать свип по тренду", "🚀 Искать свип-сетап", "🚀 Искать быстрый сетап"}))
async def btn_scan_all(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    subscribers.add(message.from_user.id)
    get_user_cfg(message.from_user.id)
    save_state()

    if is_entry_window():
        await message.answer("⏳ Ищу снятие ликвидности строго по тренду (1H + 15m выше/ниже EMA 50)...")
        await scan_entire_market(chat_id=message.chat.id)
    else:
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
        await message.answer(
            f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов на паузе с 21:00 до 08:00.\n"
            f"Уже открытые сделки продолжают вестись до TP1/TP2 или SL.",
            parse_mode="HTML"
        )


@dp.message(F.text == "🔍 Анализ монеты")
async def btn_ask_coin(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.add(message.from_user.id)
    await message.answer("✍️ Введите тикер монеты (например: SOL, SUI, NEAR) — покажу тренд 1H+15m и зоны ликвидности:", parse_mode="HTML")


@dp.message(F.text == "📈 Активные сделки")
async def btn_active_trades(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    if not active_trades:
        await message.answer("📭 Сейчас нет активных сделок на отслеживании.")
        return

    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        tickers = await exchange.fetch_tickers()
        lines = [f"📊 Сделки по тренду на отслеживании ({len(active_trades)}/{MAX_OPEN_TRADES}):\n"]
        for t in active_trades.values():
            curr = float(tickers.get(f"{t['symbol']}/USDT:USDT", {}).get("last") or t["entry"])
            stage = "TP1 взят (SL в БУ)" if t.get("tp1_hit") else "Ждём TP1"
            lines.append(
                f"• {t['symbol']} ({t['direction']} {t['leverage']}x · [{stage}]) · "
                f"Вход: {t['entry']} → Сейчас: {curr} · TP1: {t['tp1']} / TP2: {t['tp2']}"
            )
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
        f"📊 Статистика Trend Sweep 1H+15m (закрыто: {total_closed}):\n\n"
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


@dp.message(F.text == "⚙️ Мой депозит и РМ")
async def btn_rm_settings(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    cfg = get_user_cfg(message.from_user.id)
    risk_usd = cfg["deposit"] * (cfg["risk_pct"] / 100)

    await message.answer(
        f"💼 Твои личные настройки риск-менеджмента:\n"
        f"• Депозит: {cfg['deposit']:.2f} USDT | Риск: {cfg['risk_pct']}% ({risk_usd:.2f} USDT)\n"
        f"• Фиксация: 50% на TP1 (RR ~1:1.05 + перевод SL в БУ) · 50% на TP2\n"
        f"• Окно новых входов: 08:00–21:00\n\n"
        f"Изменить: /set ДЕПОЗИТ РИСК_% (пример: /set 10 4)",
        parse_mode="HTML"
    )


@dp.message(Command("set"))
async def cmd_set(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    parts = message.text.split()
    if len(parts) != 3:
        await message.answer("Формат: /set ДЕПОЗИТ РИСК_% (пример: /set 10 4)", parse_mode="HTML")
        return
    try:
        dep, risk = float(parts[1]), float(parts[2])
        if dep < 1 or not (0.5 <= risk <= 25.0):
            raise ValueError
        cfg = get_user_cfg(message.from_user.id)
        cfg.update({"start_deposit": dep, "deposit": dep, "risk_pct": risk})
        save_state()
        await message.answer(f"✅ Твой личный профиль обновлён! Депозит: {dep:.2f}$, риск: {risk}% ({dep * risk / 100:.2f}$).", parse_mode="HTML")
    except ValueError:
        await message.answer("⚠️ Введите корректные числа (депозит от 1$, риск от 0.5% до 25%).")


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
            await message.answer("⚠️ Введите тикер монеты латиницей, например: SOL или SUI.", parse_mode="HTML")
        return

    awaiting_coin_input.discard(message.from_user.id)
    wait_msg = await message.answer(f"⏳ Строю карту тренда и ликвидности для {symbol}/USDT...", parse_mode="HTML")
    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        await exchange.load_markets()
        pair = f"{symbol}/USDT:USDT"
        if pair not in exchange.markets:
            await wait_msg.edit_text(f"❌ Пара {symbol}/USDT не найдена на BingX.", parse_mode="HTML")
            return

        trade, report, chart_bytes = await analyze_pair(exchange, pair, asyncio.Semaphore(1), manual_check=True)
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
    await check_and_process_trades(lookback_candles=240)
    asyncio.create_task(background_scanner())
    asyncio.create_task(track_active_trades())
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
