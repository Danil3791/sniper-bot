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
ENTRY_END_HOUR = 22
SCAN_INTERVAL_SEC = 180
TRACKER_INTERVAL_SEC = 25
MIN_24H_VOLUME_USDT = 1_500_000
MAX_CONCURRENT_REQUESTS = 4
MAX_OPEN_TRADES = 2
MAX_PER_SIDE = 1
SAME_SIDE_COOLDOWN_SEC = 1200

DEFAULT_USER_CFG = {"deposit": 10.00, "start_deposit": 10.0, "margin_pct": 10.0}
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
        cfg["margin_pct"] = 10.0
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
            [KeyboardButton(text="🚀 Искать ложный пробой"), KeyboardButton(text="🔍 Анализ монеты")],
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


def find_key_levels(df: pd.DataFrame) -> Tuple[List[float], List[float]]:
    hist = df.iloc[:-3]
    highs = hist["high"].values
    lows = hist["low"].values
    atr_s = calc_atr(df["high"], df["low"], df["close"], 14)
    cur_atr = float(atr_s.iloc[-2]) if not np.isnan(atr_s.iloc[-2]) else 0.0
    tol = max(cur_atr * 0.35, float(df["close"].iloc[-1]) * 0.0025)

    raw_res, raw_sup = [], []
    for window in (5, 9):
        for i in range(window, len(highs) - window):
            if highs[i] == max(highs[i - window : i + window + 1]):
                raw_res.append(float(highs[i]))
            if lows[i] == min(lows[i - window : i + window + 1]):
                raw_sup.append(float(lows[i]))

    def cluster_levels(levels: List[float], desc: bool) -> List[float]:
        if not levels:
            return []
        levels_sorted = sorted(levels, reverse=desc)
        clustered = [levels_sorted[0]]
        for lvl in levels_sorted[1:]:
            if abs(lvl - clustered[-1]) > tol:
                clustered.append(lvl)
        return clustered

    return cluster_levels(raw_res, desc=False), cluster_levels(raw_sup, desc=True)


def render_trade_chart(df_chart: pd.DataFrame, trade: dict, resistances: List[float], supports: List[float],
                       rsi_val: float, vol_ratio: float, closed_status: Optional[str] = None,
                       preview_only: bool = False) -> bytes:
    plot_df = df_chart.iloc[-72:].reset_index(drop=True)
    n_candles = len(plot_df)
    tf_label = trade.get("tf", "15m").upper()
    fig = plt.figure(figsize=(12.0, 6.8), dpi=140)
    fig.patch.set_facecolor("#0f131a")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax_vol = fig.add_subplot(gs[1, 0], sharex=ax)

    for a in (ax, ax_vol):
        a.set_facecolor("#131722")
        a.grid(True, color="#232836", linestyle="--", linewidth=0.55, alpha=0.75)
        a.set_axisbelow(True)

    ax.text(0.5, 0.52, f"{trade['symbol']}/USDT · {tf_label}", transform=ax.transAxes,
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
    tps = trade.get("tps", [trade.get("tp1", trade["entry"])])
    top_tp = max(tps)
    bot_tp = min(tps)

    if preview_only:
        vis_low = float(plot_df["low"].min())
        vis_high = float(plot_df["high"].max())
    else:
        vis_low = min(plot_df["low"].min(), sl_draw, bot_tp)
        vis_high = max(plot_df["high"].max(), sl_draw, top_tp)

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
        box_start_x, box_width = n_candles - 1.2, 17.0
        right_edge = n_candles + box_width + 1.5
    ax.set_xlim(-1, right_edge)

    for res in resistances:
        if y_min <= res <= y_max:
            ax.axhline(res, color="#f59e0b", linestyle=":", linewidth=0.9, alpha=0.5, zorder=2)
    for sup in supports:
        if y_min <= sup <= y_max:
            ax.axhline(sup, color="#3b82f6", linestyle=":", linewidth=0.9, alpha=0.5, zorder=2)

    if trade.get("swept_level") and y_min <= trade["swept_level"] <= y_max:
        ax.axhline(trade["swept_level"], color="#a855f7", linestyle="-.", linewidth=1.25, alpha=0.85, zorder=5)

    if preview_only:
        ax.axhline(trade["entry"], color="#38bdf8", linestyle="--", linewidth=1.35, zorder=6)
        ax.text(0.6, trade["entry"], f" ТЕКУЩАЯ ЦЕНА: {trade['entry']} ", color="#ffffff", fontsize=8.5,
                fontweight="bold", va="bottom",
                bbox=dict(facecolor="#0284c7", edgecolor="none", boxstyle="round,pad=0.25"), zorder=7)
        title_txt = f"BingX Futures · {trade['symbol']}/USDT · КАРТА УРОВНЕЙ ({tf_label})"
    else:
        is_long = trade["direction"] == "LONG"
        is_be = abs(float(trade["sl"]) - float(trade["entry"])) < 1e-12
        far_tp = max(tps) if is_long else min(tps)
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], far_tp)), box_width,
                                       abs(far_tp - trade["entry"]),
                                       facecolor="#00b894", alpha=0.16, edgecolor="none", zorder=2))
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], sl_draw)), box_width,
                                       abs(trade["entry"] - sl_draw),
                                       facecolor="#ff4757", alpha=0.20, edgecolor="none", zorder=2))

        marker_y = trade["entry"] - (vis_high - vis_low) * 0.025 if is_long else trade["entry"] + (vis_high - vis_low) * 0.025
        ax.scatter([box_start_x], [marker_y], marker="^" if is_long else "v", s=85,
                   color="#00e676" if is_long else "#ff5252", edgecolors="#ffffff", linewidths=0.8, zorder=8)

        lx = box_start_x + 0.45
        if len(tps) == 1:
            ax.hlines(tps[0], box_start_x, box_start_x + box_width, colors="#00e676", linewidth=2.3, zorder=6)
            ax.text(lx, tps[0], f" ТЕЙК (100%): {tps[0]} ", color="#0f172a", fontsize=8.0, fontweight="bold",
                    va="center", bbox=dict(facecolor="#00e676", edgecolor="none", boxstyle="round,pad=0.24"), zorder=9)
        else:
            tp_colors = ["#69f0ae", "#00e676", "#00c853"]
            for idx_tp, tp_val in enumerate(tps):
                ax.hlines(tp_val, box_start_x, box_start_x + box_width, colors=tp_colors[idx_tp],
                          linestyle="--" if idx_tp < 2 else "-", linewidth=1.6 if idx_tp < 2 else 2.2, zorder=6)
                ax.text(lx, tp_val, f" TP{idx_tp + 1}: {tp_val} ", color="#0f172a", fontsize=7.6, fontweight="bold",
                        va="center", bbox=dict(facecolor=tp_colors[idx_tp], edgecolor="none", boxstyle="round,pad=0.20"), zorder=9)

        ax.hlines(sl_draw, box_start_x, box_start_x + box_width, colors="#ff4757", linewidth=2.1, zorder=6)
        ax.hlines(trade["entry"], box_start_x, box_start_x + box_width, colors="#e2e8f0", linestyle="--", linewidth=1.3, zorder=6)
        ax.text(lx, sl_draw, f" СТОП: {sl_draw} ", color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#e11d48", edgecolor="none", boxstyle="round,pad=0.22"), zorder=9)
        entry_label = f" ВХОД / БУ: {trade['entry']} " if is_be else f" ВХОД: {trade['entry']} "
        ax.text(lx, trade["entry"], entry_label, color="#ffffff", fontsize=7.8, fontweight="bold",
                va="center", bbox=dict(facecolor="#334155", edgecolor="#94a3b8", linewidth=0.8, boxstyle="round,pad=0.22"), zorder=10)

        status_tag = f"  ·  {closed_status}" if closed_status else ""
        dir_badge = "LONG ▲" if is_long else "SHORT ▼"
        title_txt = f"BingX Futures  ·  {trade['symbol']}/USDT ({tf_label})  ·  {dir_badge} {trade['leverage']}x{status_tag}"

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
        footer_text = f"ИТОГ: {closed_status}   |   Таймфрейм: {tf_label}   |   RSI: {rsi_val:.1f}"
    elif preview_only:
        footer_text = f"Режим обзора ({tf_label})   |   Объем: x{vol_ratio:.1f}   |   RSI: {rsi_val:.1f}"
    else:
        footer_text = f"Сетап: {trade.get('setup_type', 'Ложный пробой')}   |   ТФ: {tf_label}   |   Объем: x{vol_ratio:.1f}"

    fig.text(0.5, 0.028, footer_text, ha="center", va="center", color="#e2e8f0", fontsize=8.8, fontweight="bold",
             bbox=dict(facecolor="#1e293b", edgecolor="#334155", linewidth=1.0, boxstyle="round,pad=0.55"))
    plt.subplots_adjust(left=0.025, right=0.89, top=0.92, bottom=0.09)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def calculate_sweep_rm(exchange: ccxt.bingx, pair: str, entry: float, sl: float, deposit: float, margin_pct: float, tf: str):
    limits = exchange.markets.get(pair, {}).get("limits", {})
    max_lev_exchange = int(limits.get("leverage", {}).get("max") or 50)
    min_amount = float(limits.get("amount", {}).get("min") or 0.0)
    min_cost = float(limits.get("cost", {}).get("min") or 2.0)
    sl_dist_pct = (abs(entry - sl) / entry) * 100.0
    min_sl = 0.90 if tf == "15m" else 1.30
    max_sl = 5.50 if tf == "15m" else 8.00

    if sl_dist_pct < min_sl:
        return False, f"Слишком короткий стоп ({sl_dist_pct:.2f}% < {min_sl}%)", 1, 0.0, 0.0, 0.0
    if sl_dist_pct > max_sl:
        return False, f"Слишком широкий стоп ({sl_dist_pct:.2f}% > {max_sl}%)", 1, 0.0, 0.0, 0.0

    margin_usdt = deposit * (margin_pct / 100.0)
    if margin_usdt < 0.5:
        return False, f"Маржа ({margin_usdt:.2f}$) мала", 1, 0.0, 0.0, 0.0

    safe_lev = max(10, min(int(65.0 / sl_dist_pct), max_lev_exchange, 35))
    pos_usdt = margin_usdt * safe_lev
    risk_usdt = pos_usdt * (sl_dist_pct / 100.0)

    if min_amount > 0 and (pos_usdt / entry) < min_amount:
        return False, "Объем меньше мин. лота биржи", safe_lev, margin_usdt, pos_usdt, risk_usdt
    if pos_usdt < min_cost * 1.1:
        return False, f"Позиция ({pos_usdt:.2f}$) меньше мин. ордера BingX ({min_cost}$)", safe_lev, margin_usdt, pos_usdt, risk_usdt

    return True, "OK", safe_lev, margin_usdt, pos_usdt, risk_usdt


def calc_personal_sizing(t: dict, cfg: dict) -> dict:
    dep = float(cfg["deposit"])
    mpct = float(cfg.get("margin_pct", 10.0))
    base_sl = float(t.get("orig_sl") or t["sl"])
    sl_dist_pct = (abs(t["entry"] - base_sl) / t["entry"]) * 100.0
    margin_usdt = round(dep * (mpct / 100.0), 2)
    lev = int(t["leverage"])
    pos_usdt = round(margin_usdt * lev, 2)
    risk_usdt = round(pos_usdt * (sl_dist_pct / 100.0), 2)
    rrs = t.get("rrs", [1.2])
    weights = [1.0] if len(rrs) == 1 else [0.40, 0.35, 0.25]
    tp_profits = [round(risk_usdt * float(r) * w, 2) for r, w in zip(rrs, weights)]
    total_profit = round(sum(tp_profits), 2)
    return {
        "deposit": dep, "margin_pct": mpct, "margin_usdt": margin_usdt,
        "pos_usdt": pos_usdt, "risk_usdt": risk_usdt,
        "tp_profits": tp_profits, "total_profit": total_profit,
    }


def calc_unrealized_pnl(t: dict, curr_price: float, cfg: dict) -> float:
    s = calc_personal_sizing(t, cfg)
    pos_usdt = s["pos_usdt"]
    entry = float(t["entry"])
    if entry <= 0 or pos_usdt <= 0:
        return 0.0
    tps = t.get("tps", [])
    hits = int(t.get("tp_hits", 0))
    if len(tps) == 1:
        rem_weight = 1.0
        realized = 0.0
    else:
        weights = [0.40, 0.35, 0.25]
        realized = sum(s["tp_profits"][:hits])
        rem_weight = sum(weights[hits:])
    active_pos = pos_usdt * rem_weight
    if t["direction"] == "LONG":
        pct_move = (curr_price - entry) / entry
    else:
        pct_move = (entry - curr_price) / entry
    return round(realized + active_pos * pct_move, 2)


def format_signal_message(t: dict, vol_ratio: float, rsi: float, cfg: dict) -> str:
    icon = "🟢" if t["direction"] == "LONG" else "🔴"
    tf_label = t.get("tf", "15m").upper()
    sl_pct = abs(t["entry"] - t["sl"]) / t["entry"] * 100
    s = calc_personal_sizing(t, cfg)
    tps = t.get("tps", [])
    rrs = t.get("rrs", [])
    if len(tps) == 1:
        tp_pct = abs(tps[0] - t["entry"]) / t["entry"] * 100
        tp_block = f"🎯 ТЕЙК (100% · 1:{rrs[0]}): {tps[0]} (+{tp_pct:.2f}% · +{s['total_profit']:.2f}$)\n"
        mode_tag = f"Быстрый скальп ({tf_label})"
    else:
        lines_tp = []
        labels = ["TP1 (40% + SL в БУ)", "TP2 (35%)", "TP3 (25% финал)"]
        for i, (tp_v, rr_v, prof_v) in enumerate(zip(tps, rrs, s["tp_profits"])):
            p_pct = abs(tp_v - t["entry"]) / t["entry"] * 100
            lines_tp.append(f"🎯 {labels[i]} · 1:{rr_v}: {tp_v} (+{p_pct:.2f}% · +{prof_v:.2f}$)")
        tp_block = "\n".join(lines_tp) + f"\n💰 Суммарный профит TP1–TP3: +{s['total_profit']:.2f}$\n"
        mode_tag = f"Позиционный сетап ({tf_label})"
    return (
        f"{icon} ЛОЖНЫЙ ПРОБОЙ (SWEEP): {t['direction']} · {t['symbol']}/USDT ({tf_label})\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚡ ПЛЕЧО: {t['leverage']}x  |  МАРЖА: {s['margin_usdt']:.2f}$ ({s['margin_pct']:.0f}% депо)\n"
        f"📦 Объём позы: {s['pos_usdt']:.2f}$ | Риск стопа: -{s['risk_usdt']:.2f}$\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧩 Режим: {mode_tag}\n"
        f"📍 ВХОД: {t['entry']}\n"
        f"🛑 СТОП (за ложный пробой): {t['sl']} (-{sl_pct:.2f}%)\n"
        f"{tp_block}"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧠 {t['setup_type']}\n"
        f"📊 Объём возврата ({tf_label}): x{vol_ratio:.1f} · RSI: {rsi:.1f}"
    )


async def evaluate_tf_sweep(exchange: ccxt.bingx, pair: str, symbol: str, tf: str, manual_check: bool = False):
    ohlcv = await exchange.fetch_ohlcv(pair, timeframe=tf, limit=110)
    if len(ohlcv) < 55:
        return None, None, None
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "vol"])
    df["EMA_50"] = calc_ema(df["close"], 50)
    df["RSI"] = calc_rsi(df["close"], 14)
    df["ATR"] = calc_atr(df["high"], df["low"], df["close"], 14)
    df["VOL_SMA"] = calc_sma(df["vol"], 20)
    resistances, supports = find_key_levels(df)

    curr = df.iloc[-2]
    prev = df.iloc[-3]
    price = float(df.iloc[-1]["close"])
    vol_ratio = float(curr["vol"] / curr["VOL_SMA"]) if curr["VOL_SMA"] > 0 else 1.0
    rsi_val = float(curr["RSI"])
    atr_val = float(curr["ATR"])
    p_fmt = lambda v: float(exchange.price_to_precision(pair, v))

    c_open, c_close = float(curr["open"]), float(curr["close"])
    c_low, c_high = float(curr["low"]), float(curr["high"])
    c_body = abs(c_close - c_open)
    c_range = max(c_high - c_low, 1e-12)

    sweep_low = min(c_low, float(prev["low"]))
    sweep_high = max(c_high, float(prev["high"]))
    healthy_vol = 1.15 <= vol_ratio <= 5.0
    strong_return = (c_body / c_range) >= 0.38

    swept_sup = next(
        (s for s in supports if sweep_low < s and c_close > s and price >= s and (s - sweep_low) <= 1.8 * atr_val),
        None
    )
    is_long_sweep = (
        (swept_sup is not None) and (c_close > c_open) and strong_return and healthy_vol and
        (30 <= rsi_val <= 66)
    )

    swept_res = next(
        (r for r in resistances if sweep_high > r and c_close < r and price <= r and (sweep_high - r) <= 1.8 * atr_val),
        None
    )
    is_short_sweep = (
        (swept_res is not None) and (c_close < c_open) and strong_return and healthy_vol and
        (34 <= rsi_val <= 70)
    )

    if not (is_long_sweep or is_short_sweep):
        if manual_check:
            return None, (df, resistances, supports, price, vol_ratio, rsi_val), ""
        return None, None, ""

    direction = "LONG" if is_long_sweep else "SHORT"

    if is_long_sweep:
        sl = sweep_low - (0.20 * atr_val)
        risk_dist = price - sl
        if risk_dist <= 0:
            return None, (df, resistances, supports, price, vol_ratio, rsi_val), "некорректный стоп за хвостом"
        if tf == "15m":
            overhead = sorted([r for r in resistances if r >= price + risk_dist * 1.05])
            wall = next(iter(overhead), None)
            tp_single = min(wall - 0.1 * atr_val, price + risk_dist * 1.45) if wall else (price + risk_dist * 1.20)
            tp_single = max(tp_single, price + risk_dist * 1.05)
            tps = [p_fmt(tp_single)]
            rrs = [round((tps[0] - price) / risk_dist, 2)]
        else:
            tp1 = price + risk_dist * 1.00
            tp2 = price + risk_dist * 1.85
            tp3 = price + risk_dist * 2.70
            tps = [p_fmt(tp1), p_fmt(tp2), p_fmt(tp3)]
            rrs = [round((tp - price) / risk_dist, 2) for tp in tps]
        swept_lvl = p_fmt(swept_sup)
        setup_text = f"Ложный пробой поддержки {swept_lvl} вниз: собрали стопы, покупатель вернул цену выше полки."
    else:
        sl = sweep_high + (0.20 * atr_val)
        risk_dist = sl - price
        if risk_dist <= 0:
            return None, (df, resistances, supports, price, vol_ratio, rsi_val), "некорректный стоп за хвостом"
        if tf == "15m":
            underfoot = sorted([s for s in supports if s <= price - risk_dist * 1.05], reverse=True)
            wall = next(iter(underfoot), None)
            tp_single = max(wall + 0.1 * atr_val, price - risk_dist * 1.45) if wall else (price - risk_dist * 1.20)
            tp_single = min(tp_single, price - risk_dist * 1.05)
            tps = [p_fmt(tp_single)]
            rrs = [round((price - tps[0]) / risk_dist, 2)]
        else:
            tp1 = price - risk_dist * 1.00
            tp2 = price - risk_dist * 1.85
            tp3 = price - risk_dist * 2.70
            tps = [p_fmt(tp1), p_fmt(tp2), p_fmt(tp3)]
            rrs = [round((price - tp) / risk_dist, 2) for tp in tps]
        swept_lvl = p_fmt(swept_res)
        setup_text = f"Ложный пробой сопротивления {swept_lvl} вверх: собрали шортистов, возврат под уровень подтверждён."

    ref_cfg = get_primary_cfg()
    ok, rm_msg, lev, margin, pos_usdt, risk_usdt = calculate_sweep_rm(
        exchange, pair, price, sl, ref_cfg["deposit"], ref_cfg.get("margin_pct", 10.0), tf
    )
    if not ok:
        return None, (df, resistances, supports, price, vol_ratio, rsi_val), f"не проходит по РМ ({rm_msg})"

    trade = {
        "id": f"{symbol}{direction}{tf}_{int(time.time())}",
        "symbol": symbol,
        "direction": direction,
        "tf": tf,
        "entry": p_fmt(price),
        "sl": p_fmt(sl),
        "orig_sl": p_fmt(sl),
        "swept_level": swept_lvl,
        "tps": tps,
        "rrs": rrs,
        "tp_hits": 0,
        "last_tp_time": 0.0,
        "realized_r": 0.0,
        "setup_type": setup_text,
        "leverage": lev,
        "margin_usdt": round(margin, 2),
        "pos_size_usdt": round(pos_usdt, 2),
        "risk_usdt": round(risk_usdt, 2),
        "vol_ratio": round(vol_ratio, 2),
        "rsi_val": round(rsi_val, 1),
        "created_at": time.time(),
    }
    res_fmt = [p_fmt(r) for r in resistances]
    sup_fmt = [p_fmt(s) for s in supports]
    chart_bytes = await asyncio.to_thread(
        render_trade_chart, df, trade, res_fmt, sup_fmt, rsi_val, vol_ratio, None, False
    )
    return trade, chart_bytes, ""


async def analyze_pair(exchange: ccxt.bingx, pair: str, semaphore: asyncio.Semaphore, manual_check: bool = False):
    async with semaphore:
        symbol = pair.split("/")[0]
        try:
            last_preview = None
            last_reject = ""
            for tf in ("1h", "30m", "15m"):
                trade, extra, reject_msg = await evaluate_tf_sweep(exchange, pair, symbol, tf, manual_check=manual_check)
                if trade is not None:
                    return trade, "", extra
                if manual_check and extra is not None and tf == "15m":
                    last_preview = extra
                    last_reject = reject_msg

            if manual_check and last_preview is not None:
                df, resistances, supports, price, vol_ratio, rsi_val = last_preview
                p_fmt = lambda v: float(exchange.price_to_precision(pair, v))
                tickers = await exchange.fetch_tickers([pair])
                chg_24h = float(tickers.get(pair, {}).get("percentage") or 0.0)
                chg_sign = "+" if chg_24h >= 0 else ""
                near_sup = next((s for s in supports if s < price), price * 0.97)
                near_res = next((r for r in resistances if r > price), price * 1.03)
                dist_sup_pct = (price - near_sup) / price * 100.0
                dist_res_pct = (near_res - price) / price * 100.0

                safe_reason = html.escape(last_reject) if last_reject else ""
                why_no = (
                    f"Причина пропуска: {safe_reason}."
                    if safe_reason
                    else "Сейчас нет свежего ложного пробоя уровня на 15m / 30m / 1H (ждём сбор ликвидности и закрытие обратно за уровень)."
                )
                preview_trade = {
                    "symbol": symbol, "direction": "LONG", "tf": "15m",
                    "entry": p_fmt(price), "sl": p_fmt(price), "orig_sl": p_fmt(price),
                    "tps": [p_fmt(price)], "leverage": 20, "created_at": time.time(),
                }
                res_fmt = [p_fmt(r) for r in resistances]
                sup_fmt = [p_fmt(s) for s in supports]
                preview_chart = await asyncio.to_thread(
                    render_trade_chart, df, preview_trade, res_fmt, sup_fmt, rsi_val, vol_ratio, None, True
                )
                report = (
                    f"🔎 КАРТА УРОВНЕЙ (15m / 30m / 1H): {symbol}/USDT (24ч: {chg_sign}{chg_24h:.2f}%)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Текущая цена: {p_fmt(price)}\n"
                    f"• Ближайшее сопротивление: {p_fmt(near_res)} (+{dist_res_pct:.2f}%)\n"
                    f"• Ближайшая поддержка: {p_fmt(near_sup)} (-{dist_sup_pct:.2f}%)\n"
                    f"• Объём 15m: x{vol_ratio:.2f} · RSI 15m: {rsi_val:.1f}\n"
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
    return [p for p, _ in valid_pairs[:130]]


async def scan_entire_market(chat_id: Optional[int] = None):
    if not is_entry_window():
        if chat_id:
            now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
            await bot.send_message(chat_id, f"🌙 Сейчас {now_str} (Иркутск). Поиск входов открыт с 08:00 до 22:00.", parse_mode="HTML")
        return
    if len(active_trades) >= MAX_OPEN_TRADES:
        if chat_id:
            await bot.send_message(chat_id, f"🛡 Открыт максимум сделок ({len(active_trades)}/{MAX_OPEN_TRADES}: макс. 1 LONG и 1 SHORT). См. «📈 Активные сделки».", parse_mode="HTML")
        return

    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    found_new_signals, skipped_existing = 0, 0
    try:
        pairs = await get_all_liquid_futures(exchange)
        logging.info(f"Сканирование {len(pairs)} ликвидных пар BingX на ложный пробой (15m / 30m / 1H)...")
        results = await asyncio.gather(*[analyze_pair(exchange, pair, semaphore, manual_check=False) for pair in pairs])

        valid_candidates = [r for r in results if r and r[0] is not None]
        valid_candidates.sort(key=lambda r: min(r[0].get("vol_ratio", 1.0), 4.0), reverse=True)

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
                summary = f"🏁 Проверено {len(pairs)} пар BingX. Новых ложных пробоев нет ({skipped_existing} уже в работе)."
            else:
                summary = f"🏁 Проверено {len(pairs)} пар BingX. Чистого ложного пробоя на 15m / 30m / 1H сейчас нет."
            await bot.send_message(chat_id, summary, parse_mode="HTML")

    except Exception as e:
        logging.error(f"Ошибка сканирования: {e}")
        if chat_id:
            await bot.send_message(chat_id, f"⚠️ Ошибка сканирования: {html.escape(str(e))}", parse_mode="HTML")
    finally:
        await exchange.close()


async def build_closed_chart_bytes(exchange: ccxt.bingx, pair: str, trade: dict, status_label: str) -> Optional[bytes]:
    tf = trade.get("tf", "15m")
    for attempt in range(3):
        try:
            ohlcv = await exchange.fetch_ohlcv(pair, timeframe=tf, limit=95)
            if len(ohlcv) < 40:
                return None
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "vol"])
            df["EMA_50"] = calc_ema(df["close"], 50)
            df["RSI"] = calc_rsi(df["close"], 14)
            rsi_now = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 50.0
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))
            r_lvl, s_lvl = find_key_levels(df)
            res_fmt, sup_fmt = [p_fmt(r) for r in r_lvl], [p_fmt(s) for s in s_lvl]
            return await asyncio.to_thread(
                render_trade_chart, df, trade, res_fmt, sup_fmt, rsi_now, 1.0, status_label, False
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
            since_ts = float(t.get("last_tp_time") or t["created_at"])

            try:
                candles = await exchange.fetch_ohlcv(pair, timeframe="1m", limit=lookback_candles)
                for candle in candles:
                    if (candle[0] / 1000.0) >= since_ts:
                        high_check = max(high_check, float(candle[2]))
                        low_check = min(low_check, float(candle[3]))
            except Exception:
                pass

            is_long = t["direction"] == "LONG"
            tps = t.get("tps", [])
            rrs = t.get("rrs", [])
            hits = int(t.get("tp_hits", 0))

            if len(tps) == 1:
                hit_tp = (high_check >= tps[0]) if is_long else (low_check <= tps[0])
                hit_sl = (low_check <= t["sl"]) if is_long else (high_check >= t["sl"])
                if hit_tp or hit_sl:
                    closed_keys.append(key)
                    state_changed = True

                    if hit_tp:
                        rr_val = float(rrs[0])
                        stats_data["wins"] += 1
                        stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * rr_val, 2)
                        closed_label = f"ТЕЙК ВЗЯТ (+{rr_val}R)"
                        closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                        for sub_id in list(subscribers):
                            cfg = get_user_cfg(sub_id)
                            s = calc_personal_sizing(t, cfg)
                            cfg["deposit"] = round(cfg["deposit"] + s["total_profit"], 2)
                            msg = (
                                f"🏆 ТЕЙК ВЗЯТ (1:{rr_val})! · {t['symbol']}/USDT ({t['direction']})\n"
                                f"• Вход: {t['entry']} → Тейк: {tps[0]}\n"
                                f"• Профит: +{s['total_profit']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                            )
                            try:
                                await send_signal_with_chart(sub_id, msg, closed_chart, t["symbol"], "result")
                            except Exception:
                                pass
                    else:
                        stats_data["losses"] += 1
                        stats_data["total_pnl"] = round(stats_data["total_pnl"] - t["risk_usdt"], 2)
                        closed_label = "СТОП (-1R)"
                        closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                        for sub_id in list(subscribers):
                            cfg = get_user_cfg(sub_id)
                            s = calc_personal_sizing(t, cfg)
                            cfg["deposit"] = round(max(1.0, cfg["deposit"] - s["risk_usdt"]), 2)
                            msg = (
                                f"🛑 СРАБОТАЛ СТОП · {t['symbol']}/USDT ({t['direction']})\n"
                                f"• Вход: {t['entry']} → Стоп: {t['sl']}\n"
                                f"• Убыток: -{s['risk_usdt']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                            )
                            try:
                                await send_signal_with_chart(sub_id, msg, closed_chart, t["symbol"], "result")
                            except Exception:
                                pass
                continue

            weights = [0.40, 0.35, 0.25]
            just_hit_partial = False
            while hits < len(tps):
                target_tp = tps[hits]
                reached = (high_check >= target_tp) if is_long else (low_check <= target_tp)
                if not reached:
                    break
                part_r = float(rrs[hits]) * weights[hits]
                t["realized_r"] = round(float(t.get("realized_r", 0.0)) + part_r, 3)
                t["last_tp_time"] = time.time()
                if hits == 0:
                    t["sl"] = t["entry"]
                hits += 1
                t["tp_hits"] = hits
                state_changed = True
                just_hit_partial = True

                if hits < len(tps):
                    be_note = "\n• Стоп переведён в БЕЗУБЫТОК (" + str(t["entry"]) + ")!" if hits == 1 else ""
                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        part_usd = s["tp_profits"][hits - 1]
                        cfg["deposit"] = round(cfg["deposit"] + part_usd, 2)
                        msg_p = (
                            f"✅ ВЗЯТ TP{hits} (1:{rrs[hits - 1]}) · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Зафиксировано {int(weights[hits - 1] * 100)}%: +{part_usd:.2f}${be_note}\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await bot.send_message(sub_id, msg_p, parse_mode="HTML")
                        except Exception:
                            pass

            if hits >= len(tps):
                closed_keys.append(key)
                state_changed = True
                final_r = round(float(t.get("realized_r", 0.0)), 2)
                stats_data["wins"] += 1
                stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * final_r, 2)
                closed_label = f"ВСЕ 3 ТЕЙКА ВЗЯТЫ (+{final_r}R)"
                closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                for sub_id in list(subscribers):
                    cfg = get_user_cfg(sub_id)
                    s = calc_personal_sizing(t, cfg)
                    part_usd = s["tp_profits"][-1]
                    cfg["deposit"] = round(cfg["deposit"] + part_usd, 2)
                    msg_all = (
                        f"🏆 ВСЕ 3 ТЕЙКА ЗАКРЫТЫ (TP3)! · {t['symbol']}/USDT ({t['direction']})\n"
                        f"• Суммарный профит: +{s['total_profit']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                    )
                    try:
                        await send_signal_with_chart(sub_id, msg_all, closed_chart, t["symbol"], "result")
                    except Exception:
                        pass
                continue

            if just_hit_partial:
                continue

            hit_sl = (low_check <= t["sl"]) if is_long else (high_check >= t["sl"])
            if hit_sl:
                closed_keys.append(key)
                state_changed = True

                if hits > 0:
                    final_r = round(float(t.get("realized_r", 0.0)), 2)
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["risk_usdt"] * final_r, 2)
                    closed_label = f"TP1..{hits} + ОСТАТОК В БУ (+{final_r}R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        msg_be = (
                            f"🛡 ОСТАТОК ЗАКРЫТ В БЕЗУБЫТОК ({t['entry']}) · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Прибыль от взятых тейков сохранена (+{final_r}R)!\n"
                            f"• Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, msg_be, closed_chart, t["symbol"], "result")
                        except Exception:
                            pass
                else:
                    stats_data["losses"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] - t["risk_usdt"], 2)
                    closed_label = "СТОП (-1R)"
                    closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                    for sub_id in list(subscribers):
                        cfg = get_user_cfg(sub_id)
                        s = calc_personal_sizing(t, cfg)
                        cfg["deposit"] = round(max(1.0, cfg["deposit"] - s["risk_usdt"]), 2)
                        msg_sl = (
                            f"🛑 СРАБОТАЛ СТОП · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• Вход: {t['entry']} → Стоп: {t['sl']}\n"
                            f"• Убыток: -{s['risk_usdt']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                        )
                        try:
                            await send_signal_with_chart(sub_id, msg_sl, closed_chart, t["symbol"], "result")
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

    mode_now = "🟢 Активен (окно входов 08:00–22:00)" if is_entry_window() else "🌙 Ночной режим (пауза новых входов до 08:00)"
    await message.answer(
        f"🎯 Снайпер Ложных Пробоев (15m / 30m / 1H · Маржа 10% депо) запущен!\n\n"
        f"• Статус сейчас: {mode_now}\n"
        f"• Защита портфеля: макс. 1 LONG и 1 SHORT одновременно (никаких перекосов в 1 сторону)\n"
        f"• Твой депозит: {cfg['deposit']:.2f}$ · Маржа на вход: {cfg.get('margin_pct', 10.0):.0f}%\n"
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
        cfg["margin_pct"] = 10.0
    stats_data.update({"wins": 0, "losses": 0, "total_pnl": 0.0})
    active_trades.clear()
    sent_signals_cache.clear()
    last_direction_time.update({"LONG": 0.0, "SHORT": 0.0})
    save_state()
    await message.answer("✅ Полный сброс выполнен: всем установлено 10.00$ (маржа 10%), сделки и статистика обнулены.", parse_mode="HTML")


@dp.message(F.text.in_({"🚀 Искать ложный пробой", "🚀 Искать 5m скальп", "🚀 Искать имбаланс 1H"}))
async def btn_scan_all(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    subscribers.add(message.from_user.id)
    get_user_cfg(message.from_user.id)
    save_state()

    if is_entry_window():
        await message.answer("⏳ Сканирую 130 ликвидных пар BingX на чистый ложный пробой (15m / 30m / 1H)...")
        await scan_entire_market(chat_id=message.chat.id)
    else:
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
        await message.answer(
            f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов на паузе с 22:00 до 08:00.\n"
            f"Открытые сделки продолжают вестись до тейков или стопа.",
            parse_mode="HTML"
        )


@dp.message(F.text == "🔍 Анализ монеты")
async def btn_ask_coin(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.add(message.from_user.id)
    await message.answer("✍️ Введите тикер монеты (например: RIVER, NEAR, ETH, INIT) — покажу карту уровней:", parse_mode="HTML")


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
            hits = int(t.get("tp_hits", 0))
            stage = f" · [TP{hits} взят, SL в БУ]" if hits > 0 else ""
            tf_lbl = t.get("tf", "15m").upper()
            lines.append(
                f"• {t['symbol']} ({tf_lbl} · {t['direction']} {t['leverage']}x · маржа {s['margin_usdt']:.2f}${stage})\n"
                f"  Вход: {t['entry']} → Сейчас: {curr}\n"
                f"  Плавающий PnL: {pnl_icon} {pnl_sign}{pnl:.2f}$ | Потенциал: +{s['total_profit']:.2f}$"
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
        f"📊 Статистика Ложных Пробоев (закрыто: {total_closed}):\n\n"
        f"• Прибыльных сделок: {stats_data['wins']}\n"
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
    mpct = cfg.get("margin_pct", 10.0)
    margin_usd = cfg["deposit"] * (mpct / 100.0)

    await message.answer(
        f"💼 Твои личные настройки захода:\n"
        f"• Депозит: {cfg['deposit']:.2f} USDT | Маржа на вход: {mpct:.0f}% ({margin_usd:.2f} USDT)\n"
        f"• Выход: 15m -> 1 быстрый тейк | 30m/1H -> TP1 (40%+БУ), TP2 (35%), TP3 (25%)\n"
        f"• Окно входов: 08:00–22:00 (макс. 1 LONG и 1 SHORT одновременно)\n\n"
        f"Изменить: /set ДЕПОЗИТ МАРЖА_% (пример: /set 10 10)",
        parse_mode="HTML"
    )


@dp.message(Command("set"))
async def cmd_set(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    parts = message.text.split()
    if len(parts) != 3:
        await message.answer("Формат: /set ДЕПОЗИТ МАРЖА_% (пример: /set 10 10)", parse_mode="HTML")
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
            await message.answer("⚠️ Введите тикер монеты латиницей, например: RIVER или NEAR.", parse_mode="HTML")
        return

    awaiting_coin_input.discard(message.from_user.id)
    wait_msg = await message.answer(f"⏳ Проверяю уровни и ложные пробои (15m / 30m / 1H) для {symbol}/USDT...", parse_mode="HTML")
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
    await check_and_process_trades(lookback_candles=180)
    asyncio.create_task(background_scanner())
    asyncio.create_task(track_active_trades())
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
