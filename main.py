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
ENTRY_END_HOUR = 20
TF_EXEC = "15m"
TF_HTF = "1h"
SCAN_INTERVAL_SEC = 180
TRACKER_INTERVAL_SEC = 25
MIN_24H_VOLUME_USDT = 4_000_000
MAX_CONCURRENT_REQUESTS = 4
MAX_OPEN_TRADES = 3
SAME_SIDE_COOLDOWN_SEC = 900
MIN_RR_RATIO = 1.35
MAX_RR_RATIO = 2.1
MIN_TP_PCT = 1.10
MAX_TP_PCT = 1.65

DEFAULT_USER_CFG = {"deposit": 11.50, "start_deposit": 10.0, "risk_pct": 4.0}
user_configs: Dict[str, dict] = {}
stats_data = {"wins": 5, "losses": 5, "total_pnl": 1.50}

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
        legacy_settings = data.get("user_settings")

        if saved_configs:
            user_configs.update(saved_configs)
        elif legacy_settings:
            base_dep = round(legacy_settings.get("start_deposit", 10.0) + stats_data.get("total_pnl", 1.50), 2)
            base_cfg = {
                "deposit": base_dep,
                "start_deposit": legacy_settings.get("start_deposit", 10.0),
                "risk_pct": legacy_settings.get("risk_pct", 4.0),
            }
            for uid in subscribers:
                user_configs[str(uid)] = dict(base_cfg)

        for uid in subscribers:
            get_user_cfg(uid)
        save_state()
        logging.info(f"Восстановлено: {len(active_trades)} сделок, профилей: {len(user_configs)}.")
    except Exception as e:
        logging.error(f"Ошибка загрузки: {e}")


def get_main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="🚀 Искать быстрый сетап"), KeyboardButton(text="🔍 Анализ монеты")],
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


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = calc_atr(high, low, close, length)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan))
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def find_corridor_zones(df_1h: pd.DataFrame) -> Tuple[List[float], List[float], List[dict], List[dict]]:
    n = len(df_1h)
    hist = df_1h.iloc[:-1]
    highs, lows = hist["high"].values, hist["low"].values
    window = 4
    resistances, supports = [], []
    for i in range(window, len(highs) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            resistances.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            supports.append(float(lows[i]))

    atr_1h = calc_atr(df_1h["high"], df_1h["low"], df_1h["close"], 14)
    demand_zones, supply_zones = [], []
    for i in range(12, n - 3):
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
            subsequent_closes = df_1h["close"].iloc[i + 2 : n - 1]
            if len(subsequent_closes) == 0 or float(subsequent_closes.min()) >= zone_low * 0.996:
                if not any(abs(z["low"] - zone_low) < 0.3 * cur_atr for z in demand_zones):
                    demand_zones.append({"low": zone_low, "high": zone_high, "fvg": has_bull_fvg, "idx": i})

        impulse_dn = c_low - min(n1_close, n2_close)
        has_bear_fvg = n2_high < c_low
        if c_close >= c_open and (impulse_dn >= 1.15 * cur_atr or (has_bear_fvg and impulse_dn >= 0.8 * cur_atr)):
            zone_high, zone_low = c_high, min(c_open, c_close)
            subsequent_closes = df_1h["close"].iloc[i + 2 : n - 1]
            if len(subsequent_closes) == 0 or float(subsequent_closes.max()) <= zone_high * 1.004:
                if not any(abs(z["high"] - zone_high) < 0.3 * cur_atr for z in supply_zones):
                    supply_zones.append({"low": zone_low, "high": zone_high, "fvg": has_bear_fvg, "idx": i})

    demand_zones.sort(key=lambda z: z["idx"], reverse=True)
    supply_zones.sort(key=lambda z: z["idx"], reverse=True)
    return sorted(list(set(resistances))), sorted(list(set(supports)), reverse=True), demand_zones, supply_zones


def render_trade_chart(df_chart: pd.DataFrame, trade: dict, resistances_1h: List[float], supports_1h: List[float],
                       demand_zones: List[dict], supply_zones: List[dict], rsi_val: float, vol_ratio: float,
                       closed_status: Optional[str] = None, preview_only: bool = False) -> bytes:
    plot_df = df_chart.iloc[-65:].reset_index(drop=True)
    n_candles = len(plot_df)
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=130)
    fig.patch.set_facecolor("#131722")
    ax.set_facecolor("#131722")
    ax.grid(True, color="#2a2e39", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    for idx, row in plot_df.iterrows():
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = "#089981" if c >= o else "#f23645"
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.1, zorder=3)
        ax.add_patch(patches.Rectangle((idx - 0.34, min(o, c)), 0.68, max(abs(c - o), (h - l) * 0.015),
                                       facecolor=color, edgecolor=color, zorder=4))

    if "EMA_9" in plot_df.columns:
        ax.plot(plot_df.index, plot_df["EMA_9"], color="#00e676", linewidth=1.2, alpha=0.9, zorder=5)
    if "EMA_21" in plot_df.columns:
        ax.plot(plot_df.index, plot_df["EMA_21"], color="#ffa726", linewidth=1.25, alpha=0.9, zorder=5)
    if "EMA_50" in plot_df.columns:
        ax.plot(plot_df.index, plot_df["EMA_50"], color="#ef5350", linewidth=1.4, alpha=0.9, zorder=5)

    if preview_only:
        vis_low = float(plot_df["low"].min())
        vis_high = float(plot_df["high"].max())
    else:
        vis_low = min(plot_df["low"].min(), trade["sl"], trade["tp"])
        vis_high = max(plot_df["high"].max(), trade["sl"], trade["tp"])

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
        box_width = max(1.0, (n_candles - 0.5) - box_start_x)
        right_edge = n_candles + 2
    else:
        box_start_x, box_width = n_candles - 1.5, 11.5
        right_edge = n_candles + box_width + 1
    ax.set_xlim(-1, right_edge)

    for dz in demand_zones:
        if dz["high"] >= y_min and dz["low"] <= y_max:
            z_lo, z_hi = max(dz["low"], y_min), min(dz["high"], y_max)
            ax.add_patch(patches.Rectangle((-1, z_lo), right_edge + 1, z_hi - z_lo,
                                           facecolor="#00bcd4", alpha=0.16, edgecolor="#00bcd4", linewidth=0.8, zorder=1))
            ax.text(0.5, (z_lo + z_hi) / 2.0, "DEMAND", color="#26c6da", fontsize=7.5, fontweight="bold", va="center", zorder=2)

    for sz in supply_zones:
        if sz["high"] >= y_min and sz["low"] <= y_max:
            z_lo, z_hi = max(sz["low"], y_min), min(sz["high"], y_max)
            ax.add_patch(patches.Rectangle((-1, z_lo), right_edge + 1, z_hi - z_lo,
                                           facecolor="#ff9800", alpha=0.16, edgecolor="#ff9800", linewidth=0.8, zorder=1))
            ax.text(0.5, (z_lo + z_hi) / 2.0, "SUPPLY", color="#ffa726", fontsize=7.5, fontweight="bold", va="center", zorder=2)

    for res in resistances_1h:
        if y_min <= res <= y_max:
            ax.axhline(res, color="#ff9800", linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
    for sup in supports_1h:
        if y_min <= sup <= y_max:
            ax.axhline(sup, color="#2962ff", linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)

    if preview_only:
        ax.axhline(trade["entry"], color="#29b6f6", linestyle="--", linewidth=1.3, zorder=6)
        ax.text(0.5, trade["entry"], f" ТЕКУЩАЯ ЦЕНА: {trade['entry']} ", color="#ffffff", fontsize=8.5,
                fontweight="bold", va="bottom", bbox=dict(facecolor="#1e88e5", edgecolor="none", pad=1.5), zorder=7)
        title_txt = f"BingX Futures · {trade['symbol']}/USDT · ОБЗОР СТРУКТУРЫ (EMA 9/21/50 + ЗОНЫ)"
    else:
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], trade["tp"])), box_width,
                                       abs(trade["tp"] - trade["entry"]), facecolor="#089981", alpha=0.22, edgecolor="none", zorder=2))
        ax.add_patch(patches.Rectangle((box_start_x, min(trade["entry"], trade["sl"])), box_width,
                                       abs(trade["entry"] - trade["sl"]), facecolor="#f23645", alpha=0.22, edgecolor="none", zorder=2))
        ax.hlines(trade["tp"], box_start_x, box_start_x + box_width, colors="#00e676", linewidth=2.4, zorder=6)
        ax.hlines(trade["sl"], box_start_x, box_start_x + box_width, colors="#ff1744", linewidth=2.4, zorder=6)
        ax.hlines(trade["entry"], box_start_x, box_start_x + box_width, colors="#b2b5be", linestyle="--", linewidth=1.3, zorder=6)
        va_tp = "bottom" if trade["direction"] == "LONG" else "top"
        va_sl = "top" if trade["direction"] == "LONG" else "bottom"
        ax.text(box_start_x + 0.3, trade["tp"], f"TP: {trade['tp']}", color="#00e676", fontsize=8.5, fontweight="bold", va=va_tp, zorder=7)
        ax.text(box_start_x + 0.3, trade["sl"], f"SL: {trade['sl']}", color="#ff5252", fontsize=8.5, fontweight="bold", va=va_sl, zorder=7)
        ax.text(box_start_x + 0.3, trade["entry"], f"ENTRY: {trade['entry']}", color="#ffffff", fontsize=8, va="center",
                bbox=dict(facecolor="#2a2e39", edgecolor="none", pad=1.2), zorder=7)
        status_tag = f"  [{closed_status}]" if closed_status else ""
        title_txt = f"BingX Futures · {trade['symbol']}/USDT (3-EMA Fan) · {trade['direction']} {trade['leverage']}x · RR 1:{trade['rr_ratio']}{status_tag}"

    ax.set_title(title_txt, color="#d1d4dc", fontsize=11.0, fontweight="bold", loc="left", pad=12)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors="#787b86", labelsize=8.5)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for spine in ["top", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["right"].set_color("#2a2e39")

    if closed_status:
        footer_text = f"ИТОГ: {closed_status}  ·  RR 1:{trade['rr_ratio']}  ·  RSI: {rsi_val:.1f}"
    elif preview_only:
        footer_text = f"Режим обзора (без входа)  ·  Объем 15m: x{vol_ratio:.1f}  ·  RSI 15m: {rsi_val:.1f}  ·  Окно входов: 08:00–20:00"
    else:
        footer_text = f"Сетап: {trade.get('setup_type', '3-EMA Fan')}  ·  Цель TP: {trade.get('tp_pct', 0):.2f}%  ·  Объем: x{vol_ratio:.1f}  ·  ADX: {trade.get('adx_val', 0):.0f}"

    fig.text(0.5, 0.03, footer_text, ha="center", va="center", color="#d1d4dc", fontsize=9.2, fontweight="bold",
             bbox=dict(facecolor="#1e222d", edgecolor="#2a2e39", boxstyle="round,pad=0.55"))
    plt.subplots_adjust(left=0.03, right=0.90, top=0.91, bottom=0.11)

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

    if sl_dist_pct < 0.65:
        return False, f"Слишком узкий стоп ({sl_dist_pct:.2f}% < 0.65%)", 1, 0.0, 0.0, 0.0
    if sl_dist_pct > 1.45:
        return False, f"Слишком широкий стоп ({sl_dist_pct:.2f}% > 1.45%)", 1, 0.0, 0.0, 0.0

    risk_usdt = deposit * (risk_pct / 100.0)
    required_pos_usdt = risk_usdt / (sl_dist_pct / 100.0)
    safe_max_leverage = max(1, int(75.0 / sl_dist_pct))
    recommended_leverage = min(safe_max_leverage, max_lev_exchange, 50)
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
    if required_pos_usdt < min_cost:
        return False, f"Позиция ({required_pos_usdt:.2f}$) меньше мин. ордера BingX ({min_cost}$)", recommended_leverage, required_margin, required_pos_usdt, risk_usdt

    return True, "OK", recommended_leverage, required_margin, required_pos_usdt, risk_usdt


def calc_personal_sizing(t: dict, cfg: dict) -> dict:
    dep = float(cfg["deposit"])
    rpct = float(cfg["risk_pct"])
    sl_dist_pct = (abs(t["entry"] - t["sl"]) / t["entry"]) * 100.0
    risk_usdt = round(dep * (rpct / 100.0), 2)
    pos_usdt = round(risk_usdt / (sl_dist_pct / 100.0), 2) if sl_dist_pct > 0 else 0.0
    lev = int(t["leverage"])
    margin_usdt = round(pos_usdt / lev, 2) if lev > 0 else 0.0
    profit_usdt = round(risk_usdt * float(t["rr_ratio"]), 2)
    margin_pct = (margin_usdt / dep * 100.0) if dep > 0 else 0.0
    return {"deposit": dep, "risk_pct": rpct, "risk_usdt": risk_usdt, "pos_usdt": pos_usdt,
            "margin_usdt": margin_usdt, "profit_usdt": profit_usdt, "margin_pct": margin_pct}


def format_signal_message(t: dict, vol_ratio: float, rsi: float, cfg: dict) -> str:
    icon = "🟢" if t["direction"] == "LONG" else "🔴"
    sl_pct = abs(t["entry"] - t["sl"]) / t["entry"] * 100
    tp_pct = abs(t["tp"] - t["entry"]) / t["entry"] * 100
    s = calc_personal_sizing(t, cfg)
    target_note = f"(строго перед зоной/уровнем {t['target_zone']})" if t["target_zone"] > 0 else "(быстрый импульс 1.35% по вееру EMA)"
    
    return (
        f"{icon} ВЕЕР 3-EMA + ТРЕНД ADX (БАЛАНС): {t['direction']} · {t['symbol']}/USDT\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧩 Сетап: {t['setup_type']}\n"
        f"📍 ТВХ: {t['entry']}\n"
        f"🛑 Stop-Loss: {t['sl']} (-{sl_pct:.2f}%)\n"
        f"🎯 Take-Profit (1:{t['rr_ratio']}): {t['tp']} (+{tp_pct:.2f}% · +{s['profit_usdt']:.2f}$)\n"
        f"🧭 Цель {target_note}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🛡 РМ (Твой депозит {s['deposit']:.2f}$ · Риск {s['risk_pct']}%):\n"
        f"• Плечо: {t['leverage']}x · Маржа: {s['margin_usdt']:.2f}$ ({s['margin_pct']:.1f}%)\n"
        f"• Объем позы: {s['pos_usdt']:.2f}$ · Стоп: -{s['risk_usdt']:.2f}$\n"
        f"• Режим: строго до TP или SL (без БУ и самозакрытия)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 Объем (15m): x{vol_ratio:.1f} · RSI: {rsi:.1f} · ADX: {t.get('adx_val', 0):.1f}"
    )


async def analyze_pair(exchange: ccxt.bingx, pair: str, semaphore: asyncio.Semaphore, manual_check: bool = False):
    async with semaphore:
        symbol = pair.split("/")[0]
        try:
            ohlcv_1h = await exchange.fetch_ohlcv(pair, timeframe=TF_HTF, limit=120)
            if len(ohlcv_1h) < 50:
                return None, f"❌ Недостаточно 1H свечей для {symbol}.", None
            
            df_1h = pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "vol"])
            df_1h["EMA_50_1H"] = calc_ema(df_1h["close"], 50)
            df_1h["RSI_1H"] = calc_rsi(df_1h["close"], 14)
            
            ema50_1h_curr = float(df_1h["EMA_50_1H"].iloc[-2])
            ema50_1h_prev = float(df_1h["EMA_50_1H"].iloc[-4])
            htf_bull = (float(df_1h["close"].iloc[-2]) > ema50_1h_curr) and (ema50_1h_curr >= ema50_1h_prev)
            htf_bear = (float(df_1h["close"].iloc[-2]) < ema50_1h_curr) and (ema50_1h_curr <= ema50_1h_prev)
            rsi_1h_val = float(df_1h["RSI_1H"].iloc[-2])
            
            resistances_1h, supports_1h, demand_zones, supply_zones = find_corridor_zones(df_1h)
            
            ohlcv_15m = await exchange.fetch_ohlcv(pair, timeframe=TF_EXEC, limit=75)
            if len(ohlcv_15m) < 55:
                return None, f"❌ Недостаточно 15m свечей для {symbol}.", None
                
            df_15m = pd.DataFrame(ohlcv_15m, columns=["ts", "open", "high", "low", "close", "vol"])
            df_15m["EMA_9"] = calc_ema(df_15m["close"], 9)
            df_15m["EMA_21"] = calc_ema(df_15m["close"], 21)
            df_15m["EMA_50"] = calc_ema(df_15m["close"], 50)
            df_15m["RSI"] = calc_rsi(df_15m["close"], 14)
            df_15m["ATR"] = calc_atr(df_15m["high"], df_15m["low"], df_15m["close"], 14)
            df_15m["ADX"] = calc_adx(df_15m["high"], df_15m["low"], df_15m["close"], 14)
            df_15m["VOL_SMA"] = calc_sma(df_15m["vol"], 20)
            
            curr_15m, prev_15m = df_15m.iloc[-2], df_15m.iloc[-3]
            pullback_win = df_15m.iloc[-6:-2]
            recent_win = df_15m.iloc[-12:-1]
            price = float(df_15m.iloc[-1]["close"])
            vol_ratio = float(curr_15m["vol"] / curr_15m["VOL_SMA"]) if curr_15m["VOL_SMA"] > 0 else 1.0
            
            rsi_val, atr_15m = float(curr_15m["RSI"]), float(curr_15m["ATR"])
            adx_15m = float(curr_15m["ADX"]) if not np.isnan(curr_15m["ADX"]) else 0.0
            
            ema9, ema21, ema50 = float(curr_15m["EMA_9"]), float(curr_15m["EMA_21"]), float(curr_15m["EMA_50"])
            prev_ema9, prev_ema21 = float(prev_15m["EMA_9"]), float(prev_15m["EMA_21"])
            ema50_slope_up = ema50 >= float(df_15m["EMA_50"].iloc[-4])
            ema50_slope_dn = ema50 <= float(df_15m["EMA_50"].iloc[-4])
            
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))
            c_open, c_close = float(curr_15m["open"]), float(curr_15m["close"])
            c_low, c_high = float(curr_15m["low"]), float(curr_15m["high"])
            
            healthy_volume = 1.15 <= vol_ratio <= 3.6
            strong_trend = adx_15m >= 19.5
            fan_spread_bull = (ema21 - ema50) >= (0.18 * atr_15m)
            fan_spread_bear = (ema50 - ema21) >= (0.18 * atr_15m)
            
            ema21_crosses = sum(1 for _, r in recent_win.iterrows() if r["low"] <= r["EMA_21"] <= r["high"])
            not_choppy = ema21_crosses <= 4
            
            bull_fan = (c_close > ema9 > ema21) and (c_close > ema50) and (ema9 >= prev_ema9) and (ema21 >= prev_ema21) and ema50_slope_up and fan_spread_bull
            touched_fan_bull = min(c_low, float(prev_15m["low"]), float(pullback_win["low"].min())) <= ema21 + 0.25 * atr_15m
            local_res = float(pullback_win["high"].max())
            
            is_fan_long = (htf_bull and strong_trend and not_choppy and bull_fan and touched_fan_bull and
                           c_close > c_open and c_close >= local_res and healthy_volume and
                           (46 <= rsi_val <= 66) and (40.0 <= rsi_1h_val <= 72.0))
            
            bear_fan = (c_close < ema9 < ema21) and (c_close < ema50) and (ema9 <= prev_ema9) and (ema21 <= prev_ema21) and ema50_slope_dn and fan_spread_bear
            touched_fan_bear = max(c_high, float(prev_15m["high"]), float(pullback_win["high"].max())) >= ema21 - 0.25 * atr_15m
            local_sup = float(pullback_win["low"].min())
            
            is_fan_short = (htf_bear and strong_trend and not_choppy and bear_fan and touched_fan_bear and
                            c_close < c_open and c_close <= local_sup and healthy_volume and
                            (34 <= rsi_val <= 54) and (28.0 <= rsi_1h_val <= 60.0))
            
            if not (is_fan_long or is_fan_short) and not manual_check:
                return None, "", None
                
            direction, setup_type, reject_reason = None, "", ""
            sl = tp = target_zone = rr_ratio = tp_pct = 0.0
            
            if is_fan_long:
                inside_supply = any((s["low"] * 0.998) <= price <= (s["high"] * 1.002) for s in supply_zones)
                swing_low = min(c_low, float(prev_15m["low"]), float(pullback_win["low"].min()))
                sl = swing_low - (0.2 * atr_15m)
                risk_dist = price - sl
                close_walls = [r for r in resistances_1h if price < r < price * 1.0115] + [s["low"] for s in supply_zones if price < s["low"] < price * 1.0115]
                
                if inside_supply:
                    reject_reason = "цена уже внутри зоны SUPPLY (риск отбоя вниз)"
                elif risk_dist <= 0 or close_walls:
                    reject_reason = "сверху сразу стена сопротивления (<1.15%)"
                else:
                    overhead = sorted([r for r in resistances_1h if r >= price * (1 + MIN_TP_PCT / 100.0)] +
                                      [s["low"] for s in supply_zones if s["low"] >= price * (1 + MIN_TP_PCT / 100.0)])
                    nearest_wall = next(iter(overhead), None)
                    if nearest_wall is not None:
                        raw_tp = nearest_wall - (0.12 * atr_15m)
                        max_allowed_tp = price * (1 + MAX_TP_PCT / 100.0)
                        tp = min(raw_tp, max_allowed_tp)
                        target_zone = nearest_wall if raw_tp <= max_allowed_tp else 0.0
                    else:
                        tp, target_zone = price * 1.0135, 0.0
                    tp_pct, rr_ratio = (tp - price) / price * 100.0, (tp - price) / risk_dist
                    if tp_pct < MIN_TP_PCT or rr_ratio < MIN_RR_RATIO:
                        reject_reason = f"мало места до зоны ({tp_pct:.2f}%, RR 1:{rr_ratio:.2f})"
                    else:
                        if rr_ratio > MAX_RR_RATIO:
                            tp = price + (risk_dist * MAX_RR_RATIO)
                            rr_ratio, tp_pct = MAX_RR_RATIO, (tp - price) / price * 100.0
                        direction, setup_type = "LONG", "Веер 3-EMA + Тренд ADX (Ретест вверх)"
                        
            elif is_fan_short:
                inside_demand = any((d["low"] * 0.998) <= price <= (d["high"] * 1.002) for d in demand_zones)
                swing_high = max(c_high, float(prev_15m["high"]), float(pullback_win["high"].max()))
                sl = swing_high + (0.2 * atr_15m)
                risk_dist = sl - price
                close_walls = [s for s in supports_1h if price * 0.9885 < s < price] + [d["high"] for d in demand_zones if price * 0.9885 < d["high"] < price]
                
                if inside_demand:
                    reject_reason = "цена уже внутри зоны DEMAND (риск отскока вверх)"
                elif risk_dist <= 0 or close_walls:
                    reject_reason = "снизу сразу зона DEMAND (<1.15%)"
                else:
                    underfoot = sorted([s for s in supports_1h if s <= price * (1 - MIN_TP_PCT / 100.0)] +
                                       [d["high"] for d in demand_zones if d["high"] <= price * (1 - MIN_TP_PCT / 100.0)], reverse=True)
                    nearest_wall = next(iter(underfoot), None)
                    if nearest_wall is not None:
                        raw_tp = nearest_wall + (0.12 * atr_15m)
                        min_allowed_tp = price * (1 - MAX_TP_PCT / 100.0)
                        tp = max(raw_tp, min_allowed_tp)
                        target_zone = nearest_wall if raw_tp >= min_allowed_tp else 0.0
                    else:
                        tp, target_zone = price * 0.9865, 0.0
                    tp_pct, rr_ratio = (price - tp) / price * 100.0, (price - tp) / risk_dist
                    if tp_pct < MIN_TP_PCT or rr_ratio < MIN_RR_RATIO:
                        reject_reason = f"мало места до зоны ({tp_pct:.2f}%, RR 1:{rr_ratio:.2f})"
                    else:
                        if rr_ratio > MAX_RR_RATIO:
                            tp = price - (risk_dist * MAX_RR_RATIO)
                            rr_ratio, tp_pct = MAX_RR_RATIO, (price - tp) / price * 100.0
                        direction, setup_type = "SHORT", "Веер 3-EMA + Тренд ADX (Прижатие вниз)"
                        
            res_fmt = [p_fmt(r) for r in resistances_1h]
            sup_fmt = [p_fmt(s) for s in supports_1h]
            
            if direction:
                ref_cfg = get_primary_cfg()
                ok, rm_msg, lev, margin, pos_usdt, risk_usdt = calculate_smart_rm(
                    exchange, pair, price, sl, ref_cfg["deposit"], ref_cfg["risk_pct"]
                )
                if ok:
                    trade = {
                        "id": f"{symbol}{direction}{int(time.time())}", "symbol": symbol, "direction": direction,
                        "entry": p_fmt(price), "sl": p_fmt(sl), "tp": p_fmt(tp), "setup_type": setup_type,
                        "target_zone": p_fmt(target_zone) if target_zone > 0 else 0.0, "tp_pct": round(tp_pct, 2),
                        "rr_ratio": round(rr_ratio, 2), "leverage": lev, "margin_usdt": round(margin, 2),
                        "pos_size_usdt": round(pos_usdt, 2), "risk_usdt": round(risk_usdt, 2),
                        "profit_usdt": round(risk_usdt * rr_ratio, 2), "vol_ratio": round(vol_ratio, 2),
                        "rsi_val": round(rsi_val, 1), "adx_val": round(adx_15m, 1), "created_at": time.time(),
                    }
                    chart_bytes = await asyncio.to_thread(
                        render_trade_chart, df_15m, trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_val, vol_ratio, None, False
                    )
                    return trade, "", chart_bytes
                else:
                    reject_reason = f"не проходит по РМ ({rm_msg})"
                    
            if manual_check:
                tickers = await exchange.fetch_tickers([pair])
                chg_24h = float(tickers.get(pair, {}).get("percentage") or 0.0)
                chg_sign = "+" if chg_24h >= 0 else ""
                below_walls = sorted([s for s in supports_1h if s < price] + [d["high"] for d in demand_zones if d["high"] < price], reverse=True)
                above_walls = sorted([r for r in resistances_1h if r > price] + [s["low"] for s in supply_zones if s["low"] > price])
                near_sup = next(iter(below_walls), price * 0.985)
                near_res = next(iter(above_walls), price * 1.015)
                dist_sup_pct = (price - near_sup) / price * 100.0
                dist_res_pct = (near_res - price) / price * 100.0
                
                if adx_15m < 19.5:
                    fan_str = f"Слабый тренд / боковик (ADX: {adx_15m:.1f} < 19.5)"
                    plan_text = "Сейчас пила / слабый импульс: фильтр ADX блокирует вход до появления направленного движения."
                elif price > ema9 > ema21 and price > ema50:
                    fan_str = f"Раскрыт ВВЕРХ (ADX: {adx_15m:.1f})"
                    plan_text = f"Тренд вверх: ждём плавный откат к ленте EMA 21 ({p_fmt(ema21)}) без перегрева объёма."
                elif price < ema9 < ema21 and price < ema50:
                    fan_str = f"Прижат ВНИЗ (ADX: {adx_15m:.1f})"
                    plan_text = f"Тренд вниз: ждём отскок вверх к ленте EMA 21 ({p_fmt(ema21)}) при свободном коридоре до DEMAND."
                else:
                    fan_str = f"Переплетение EMA 9/21/50 (ADX: {adx_15m:.1f})"
                    dir_hint = "LONG" if htf_bull else "SHORT"
                    plan_text = f"Сейчас флэт: ждём раскрытия веера EMA по тренду 1H ({dir_hint})."
                    
                safe_reason = html.escape(reject_reason) if reject_reason else ""
                why_no_entry = f"Причина пропуска авто-входа: {safe_reason}." if safe_reason else "Авто-вход сейчас не активен (ждём тренд ADX >= 19.5 + чистый ретест веера 3-EMA)."
                
                preview_trade = {
                    "symbol": symbol, "direction": "LONG" if htf_bull else "SHORT",
                    "entry": p_fmt(price), "sl": p_fmt(price), "tp": p_fmt(price),
                    "leverage": 10, "rr_ratio": 1.5, "profit_usdt": 0.0, "risk_usdt": 0.0,
                    "margin_usdt": 0.0, "created_at": time.time(),
                }
                preview_chart = await asyncio.to_thread(
                    render_trade_chart, df_15m, preview_trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_val, vol_ratio, None, True
                )
                report = (
                    f"🔎 РАЗБОР МОНЕТЫ: {symbol}/USDT (24ч: {chg_sign}{chg_24h:.2f}%)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Цена: {p_fmt(price)} | Тренд 1H: {'Бычий 🟢' if htf_bull else ('Медвежий 🔴' if htf_bear else 'Боковик ⚪')} (RSI 1H: {rsi_1h_val:.1f})\n"
                    f"• Веер 15m: {fan_str}\n"
                    f"• Ближайший потолок: {p_fmt(near_res)} (+{dist_res_pct:.2f}%)\n"
                    f"• Ближайшее дно: {p_fmt(near_sup)} (-{dist_sup_pct:.2f}%)\n"
                    f"• Объём 15m: x{vol_ratio:.2f} · RSI 15m: {rsi_val:.1f} · ADX 15m: {adx_15m:.1f}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🧭 Ориентир по структуре:\n{plan_text}\n"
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
        await bot.send_photo(chat_id=chat_id, photo=BufferedInputFile(chart_bytes, filename=f"{symbol}{suffix}.png"),
                             caption=f"📊 {symbol}/USDT", parse_mode="HTML")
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
            await bot.send_message(chat_id, f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов открыт с 08:00 до 20:00.", parse_mode="HTML")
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
        logging.info(f"Сканирование {len(pairs)} ТОП-ликвидных пар BingX (окно входов 08:00-20:00)...")
        results = await asyncio.gather(*[analyze_pair(exchange, pair, semaphore, manual_check=False) for pair in pairs])
        
        # ИСПРАВЛЕНО: r - это кортеж (trade, msg, chart). Проверяем именно r[0].
        valid_candidates = [r for r in results if r and r[0] is not None]
        valid_candidates.sort(key=lambda r: r[0].get("rr_ratio", 1) * min(r[0].get("adx_val", 20) / 20.0, 2.0), reverse=True)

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
            if (now - sent_signals_cache.get(cache_key, 0) < 5400 or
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
                summary = f"🏁 Проверено {len(pairs)} топ-пар BingX. Трендовых сетапов (ADX >= 19.5 + чистый веер) сейчас нет."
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
            ohlcv_15m = await exchange.fetch_ohlcv(pair, timeframe=TF_EXEC, limit=45)
            ohlcv_1h = await exchange.fetch_ohlcv(pair, timeframe=TF_HTF, limit=120)
            if len(ohlcv_15m) < 30:
                return None
            df = pd.DataFrame(ohlcv_15m, columns=["ts", "open", "high", "low", "close", "vol"])
            df["EMA_9"] = calc_ema(df["close"], 9)
            df["EMA_21"] = calc_ema(df["close"], 21)
            df["EMA_50"] = calc_ema(df["close"], 50)
            df["RSI"] = calc_rsi(df["close"], 14)
            rsi_now = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 50.0
            p_fmt = lambda v: float(exchange.price_to_precision(pair, v))
            res_fmt, sup_fmt, demand_zones, supply_zones = [], [], [], []
            if len(ohlcv_1h) >= 50:
                r_1h, s_1h, demand_zones, supply_zones = find_corridor_zones(pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "vol"]))
                res_fmt, sup_fmt = [p_fmt(r) for r in r_1h], [p_fmt(s) for s in s_1h]
            return await asyncio.to_thread(
                render_trade_chart, df, trade, res_fmt, sup_fmt, demand_zones, supply_zones, rsi_now, 1.0, status_label, False
            )
        except Exception as e:
            logging.warning(f"Попытка {attempt + 1}/3 графика {trade['symbol']}: {e}")
            if attempt < 2:
                await asyncio.sleep(1.5)
    return None


async def check_and_process_trades(lookback_candles: int = 3):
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

            try:
                candles = await exchange.fetch_ohlcv(pair, timeframe="5m", limit=lookback_candles)
                # ИСПРАВЛЕНО: индекс 0 - время, 2 - high, 3 - low
                for candle in candles:
                    if candle[0] / 1000.0 >= t["created_at"]:
                        high_check = max(high_check, float(candle[2]))
                        low_check = min(low_check, float(candle[3]))
            except Exception:
                pass

            outcome = None
            hit_price = curr_price

            if t["direction"] == "LONG":
                if low_check <= t["sl"]:
                    outcome, hit_price = "LOSS", low_check
                elif high_check >= t["tp"]:
                    outcome, hit_price = "WIN", high_check
            elif t["direction"] == "SHORT":
                if high_check >= t["sl"]:
                    outcome, hit_price = "LOSS", high_check
                elif low_check <= t["tp"]:
                    outcome, hit_price = "WIN", low_check

            if outcome:
                if outcome == "WIN":
                    stats_data["wins"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] + t["profit_usdt"], 2)
                    closed_label = "TAKE-PROFIT"
                else:
                    stats_data["losses"] += 1
                    stats_data["total_pnl"] = round(stats_data["total_pnl"] - t["risk_usdt"], 2)
                    closed_label = "STOP-LOSS"
                    
                closed_keys.append(key)
                state_changed = True
                closed_chart = await build_closed_chart_bytes(exchange, pair, t, closed_label)

                for sub_id in list(subscribers):
                    cfg = get_user_cfg(sub_id)
                    s = calc_personal_sizing(t, cfg)
                    if outcome == "WIN":
                        cfg["deposit"] = round(cfg["deposit"] + s["profit_usdt"], 2)
                        notify_text = (
                            f"✅ ТЕЙК-ПРОФИТ ВЗЯТ (1:{t['rr_ratio']})! · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• ТВХ: {t['entry']} → Цена: {hit_price}\n"
                            f"• Профит: +{s['profit_usdt']:.2f}$ | Твой депозит: {cfg['deposit']:.2f}$"
                        )
                    else:
                        cfg["deposit"] = round(max(1.0, cfg["deposit"] - s["risk_usdt"]), 2)
                        notify_text = (
                            f"🛑 СРАБОТАЛ STOP-LOSS · {t['symbol']}/USDT ({t['direction']})\n"
                            f"• ТВХ: {t['entry']} → Цена: {hit_price}\n"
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
        await check_and_process_trades(lookback_candles=3)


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
    
    mode_now = "🟢 Активен (окно новых входов 08:00–20:00)" if is_entry_window() else "🌙 Ночной режим (пауза новых входов до 08:00)"
    await message.answer(
        f"🎯 Снайпер 3-EMA Веер (Баланс ADX >= 19.5 + Защита зон) запущен!\n\n"
        f"• Статус сейчас: {mode_now}\n"
        f"• Сопровождение: строго до TP или SL (без БУ и без самозакрытия)\n"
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


@dp.message(F.text == "🚀 Искать быстрый сетап")
async def btn_scan_all(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    subscribers.add(message.from_user.id)
    get_user_cfg(message.from_user.id)
    save_state()

    if is_entry_window():
        await message.answer("⏳ Ищу быстрые сетапы по вееру 3-EMA (ADX >= 19.5) среди топ-пар...")
        await scan_entire_market(chat_id=message.chat.id)
    else:
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M")
        await message.answer(
            f"🌙 Сейчас {now_str} (Иркутск). Поиск новых входов на паузе с 20:00 до 08:00.\n"
            f"Уже открытые сделки продолжают вестись строго до TP или SL.",
            parse_mode="HTML"
        )


@dp.message(F.text == "🔍 Анализ монеты")
async def btn_ask_coin(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.add(message.from_user.id)
    await message.answer("✍️ Введите тикер монеты (например: SOL, ETH, ADA) — пришлю чистый график с веером 3-EMA и зонами:", parse_mode="HTML")


@dp.message(F.text == "📈 Активные сделки")
async def btn_active_trades(message: types.Message):
    if not is_authorized(message.from_user.id):
        return
    awaiting_coin_input.discard(message.from_user.id)
    if not active_trades:
        await message.answer("📭 Сейчас нет активных сигналов на отслеживании.")
        return
        
    cfg = get_user_cfg(message.from_user.id)
    exchange = ccxt.bingx({"options": {"defaultType": "swap"}, "enableRateLimit": True})
    try:
        tickers = await exchange.fetch_tickers()
        lines = [f"📊 Сигналы на отслеживании ({len(active_trades)}/{MAX_OPEN_TRADES}):\n"]
        for t in active_trades.values():
            curr = float(tickers.get(f"{t['symbol']}/USDT:USDT", {}).get("last") or t["entry"])
            s = calc_personal_sizing(t, cfg)
            pnl_pct = ((curr - t["entry"]) / t["entry"] * 100) if t["direction"] == "LONG" else ((t["entry"] - curr) / t["entry"] * 100)
            pnl_usdt = s["pos_usdt"] * (pnl_pct / 100)
            sign = "+" if pnl_usdt >= 0 else ""
            lines.append(f"• {t['symbol']} ({t['direction']} {t['leverage']}x · 1:{t['rr_ratio']}) · ТВХ: {t['entry']} → Сейчас: {curr} · PnL: {sign}{pnl_usdt:.2f}$")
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
        f"📊 Статистика 3-EMA Снайпера (закрыто: {total_closed}):\n\n"
        f"• Тейк-профиты: {stats_data['wins']}\n"
        f"• Стоп-лоссы: {stats_data['losses']}\n"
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
        f"• Изменяются только для тебя (на второго участника не влияют)\n"
        f"• Окно новых входов: 08:00–20:00 (ведение сделок строго до TP или SL)\n\n"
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
        # ИСПРАВЛЕНО: индексация parts[1] и parts[2]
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
            await message.answer("⚠️ Введите тикер монеты латиницей, например: SOL или BTC.", parse_mode="HTML")
        return

    awaiting_coin_input.discard(message.from_user.id)
    wait_msg = await message.answer(f"⏳ Строю чистый график для {symbol}/USDT...", parse_mode="HTML")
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
