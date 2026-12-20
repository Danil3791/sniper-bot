import os
import io
import json
import time
import tempfile
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import ccxt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import requests

# === НАСТРОЙКИ БОТА (ЧЕМПИОН #0915) ===
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
ALLOWED_IDS_RAW = os.environ.get("ALLOWED_IDS", "").strip()
ALLOWED_IDS_LIST = [int(x.strip()) for x in ALLOWED_IDS_RAW.split(",") if x.strip().isdigit()]
ALLOWED_IDS_SET = set(ALLOWED_IDS_LIST)
CHAT_IDS = ALLOWED_IDS_LIST

STATE_FILE = "bot_state.json"

START_DEPOSIT = 10.0
RISK_PCT = 0.065
HEAT_SCALE = 0.55
MAX_OPEN = 6
MAX_PER_SIDE = 3
LEV_CAP = 15
FEE_ROUNDTRIP = 0.0016
BE_PLUS_R = 0.25
COOLDOWN_HOURS = 8
TOP_N_COINS = 55

LOCAL_TZ = timezone(timedelta(hours=8))
ENTRY_HOUR_START = 14
ENTRY_HOUR_END = 23

LOOP_INTERVAL_SEC = 300
HEARTBEAT_HOURS = [14, 18, 22]


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "paused" not in data:
                data["paused"] = False
            if "last_update_id" not in data:
                data["last_update_id"] = 0
            if "last_heartbeat_ts" not in data:
                data["last_heartbeat_ts"] = 0
            return data
        except Exception:
            pass
    return {
        "deposit": START_DEPOSIT,
        "active": [],
        "history": [],
        "cooldown": {},
        "stats": {"wins": 0, "losses": 0, "total_pnl": 0.0},
        "last_update_id": 0,
        "last_heartbeat_ts": 0,
        "paused": False,
    }


def save_state(state):
    tmp_fd, tmp_path = tempfile.mkstemp(dir=".", prefix="state_", suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, STATE_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def send_tg_message(text, photo_buf=None, chat_ids=None):
    targets = chat_ids if chat_ids is not None else CHAT_IDS
    if not BOT_TOKEN or not targets:
        print("[TG MOCK]:", text)
        return
    for chat_id in targets:
        try:
            if photo_buf is not None:
                photo_buf.seek(0)
                url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
                requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": text, "parse_mode": "HTML"},
                    files={"photo": ("chart.png", photo_buf, "image/png")},
                    timeout=20
                )
            else:
                url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
                kb = {
                    "keyboard": [
                        [{"text": "📊 Статус"}, {"text": "⏸ Пауза / Старт"}],
                        [{"text": "🔄 Сброс (10$)"}, {"text": "🛑 Стоп сессии"}]
                    ],
                    "resize_keyboard": True
                }
                requests.post(
                    url,
                    data={
                        "chat_id": chat_id,
                        "text": text,
                        "parse_mode": "HTML",
                        "reply_markup": json.dumps(kb, ensure_ascii=False)
                    },
                    timeout=15
                )
        except Exception as e:
            print(f"Ошибка отправки в Telegram ({chat_id}): {e}")


def send_welcome(state):
    now_local = datetime.now(LOCAL_TZ)
    in_window = ENTRY_HOUR_START <= now_local.hour < ENTRY_HOUR_END
    mode = "🟢 АКТИВЕН (входы разрешены)" if in_window else "🌙 ВНЕ ОКНА ВХОДОВ"
    if state.get("paused", False):
        mode = "⏸ ПАУЗА (входы отключены)"
    msg = (
        f"🎯 <b>СЕССИЯ ЗАПУЩЕНА (Чемпион #0915)</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"Режим: {mode}\n"
        f"Окно входов: {ENTRY_HOUR_START}:00–{ENTRY_HOUR_END}:00 UTC+8\n"
        f"Баланс: <b>{state['deposit']:.2f}$</b>\n"
        f"Открытых слотов: <b>{len(state['active'])}/{MAX_OPEN}</b>\n"
        f"Риск на сделку: {RISK_PCT*100:.1f}% (×{HEAT_SCALE} для 3-й в сторону)\n"
        f"Макс. плечо: {LEV_CAP}x | Монет в сканере: {TOP_N_COINS}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"Команды: /status · /pause · /reset_all · /stop\n"
        f"Или кнопки внизу 👇"
    )
    send_tg_message(msg)


def check_heartbeat():
    if not BOT_TOKEN or not CHAT_IDS:
        return
    try:
        now_local = datetime.now(LOCAL_TZ)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        state = load_state()

        if now_local.hour not in HEARTBEAT_HOURS:
            return

        last_hb = int(state.get("last_heartbeat_ts", 0))
        if now_ms - last_hb < 3 * 3_600_000:
            return

        total = state["stats"]["wins"] + state["stats"]["losses"]
        wr = (state["stats"]["wins"] / total * 100) if total > 0 else 0.0
        paused_tag = " ⏸" if state.get("paused", False) else ""
        msg = (
            f"💓 <b>ПУЛЬС СЕССИИ (Чемпион #0915){paused_tag}</b>\n"
            f"Время: {now_local.strftime('%H:%M')} UTC+8\n"
            f"Баланс: <b>{state['deposit']:.2f}$</b>\n"
            f"Винрейт: {wr:.1f}% (W:{state['stats']['wins']} / L:{state['stats']['losses']})\n"
            f"PnL: {state['stats']['total_pnl']:+.2f}$\n"
            f"Активных: {len(state['active'])}/{MAX_OPEN}"
        )
        send_tg_message(msg)
        state["last_heartbeat_ts"] = now_ms
        save_state(state)
        print(f"[HEARTBEAT] Отправлен в {now_local.strftime('%H:%M')} UTC+8")
    except Exception as e:
        print(f"Ошибка heartbeat: {e}")


def send_status_reply(state, chat_id):
    try:
        exchange = ccxt.bingx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
        exchange.load_markets()
        tickers = exchange.fetch_tickers()

        total = state["stats"]["wins"] + state["stats"]["losses"]
        wr = (state["stats"]["wins"] / total * 100) if total > 0 else 0.0
        paused_tag = "\n⏸ <b>ПАУЗА АКТИВНА</b> — новые входы отключены" if state.get("paused", False) else ""
        lines = [
            f"📊 <b>СТАТУС СЕССИИ (Чемпион #0915)</b>",
            f"━━━━━━━━━━━━━━━━━━━━",
            f"Баланс: <b>{state['deposit']:.2f}$</b>",
            f"Винрейт: {wr:.1f}% (W:{state['stats']['wins']} / L:{state['stats']['losses']})",
            f"PnL: {state['stats']['total_pnl']:+.2f}$",
            f"Активных: <b>{len(state['active'])}/{MAX_OPEN}</b>{paused_tag}",
        ]
        if state["active"]:
            lines.append("")
            lines.append("<b>Открытые сделки:</b>")
            for t in state["active"]:
                pair = t["pair"]
                tick = tickers.get(pair, {})
                curr = float(tick.get("last") or t["entry"])
                if t["dir"] == "LONG":
                    upnl_pct = (curr - t["entry"]) / t["entry"] * 100
                else:
                    upnl_pct = (t["entry"] - curr) / t["entry"] * 100
                upnl = t["pos"] * (upnl_pct / 100)
                sign = "+" if upnl >= 0 else ""
                lines.append(
                    f"• <b>{pair}</b> ({t['dir']}) · {t.get('strategy', '')}\n"
                    f"   Вход: {t['entry']:.6g} → {curr:.6g} | uPnL: {sign}{upnl:.2f}$"
                )
        else:
            lines.append("")
            lines.append("📭 Открытых сделок нет.")
        send_tg_message("\n".join(lines), chat_ids=[chat_id])
    except Exception as e:
        print(f"Ошибка status reply: {e}")


def check_tg_commands():
    """Опрос getUpdates и обработка команд и кнопок."""
    if not BOT_TOKEN or not CHAT_IDS:
        return
    try:
        state = load_state()
        offset = int(state.get("last_update_id", 0)) + 1
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
        r = requests.get(url, params={"offset": offset, "timeout": 0, "limit": 10}, timeout=15)
        data = r.json()
        if not data.get("ok"):
            return
        updates = data.get("result", [])
        if not updates:
            return

        to_reply = []
        stop_requested = False

        for upd in updates:
            state["last_update_id"] = upd["update_id"]
            msg = upd.get("message", {})
            user_id = msg.get("from", {}).get("id")
            chat_id = msg.get("chat", {}).get("id")
            text = (msg.get("text") or "").strip()
            if user_id not in ALLOWED_IDS_SET:
                continue

            if text in ("/status", "/stats", "📊 Статус"):
                to_reply.append(chat_id)
            elif text in ("/pause", "/resume", "⏸ Пауза / Старт"):
                state["paused"] = not bool(state.get("paused", False))
                if state["paused"]:
                    st_txt = "⏸ <b>ПОСТАВЛЕН НА ПАУЗУ</b>\nНовые сделки не открываются. Сопровождение активных продолжается."
                else:
                    st_txt = "▶️ <b>СНЯТ С ПАУЗЫ</b>\nРабота продолжается."
                send_tg_message(st_txt, chat_ids=[chat_id])
            elif text in ("/reset_all", "🔄 Сброс (10$)"):
                state = {
                    "deposit": START_DEPOSIT,
                    "active": [],
                    "history": [],
                    "cooldown": {},
                    "stats": {"wins": 0, "losses": 0, "total_pnl": 0.0},
                    "last_update_id": upd["update_id"],
                    "last_heartbeat_ts": 0,
                    "paused": False,
                }
                send_tg_message(
                    f"🔄 <b>ПОЛНЫЙ СБРОС ВЫПОЛНЕН</b>\nБаланс: <b>{START_DEPOSIT:.2f}$</b>, сделки и статистика очищены.",
                    chat_ids=[chat_id]
                )
            elif text in ("/stop", "🛑 Стоп сессии"):
                stop_requested = True
                send_tg_message(
                    "🛑 <b>СЕССИЯ ОСТАНОВЛЕНА ПО КОМАНДЕ /stop</b>\nСостояние сохранено в кэш.",
                    chat_ids=[chat_id]
                )

        save_state(state)

        for chat_id in to_reply:
            send_status_reply(state, chat_id)

        if stop_requested:
            print("[STOP] Получена команда остановки из Telegram. Завершение процесса...")
            save_state(state)
            os._exit(0)
    except Exception as e:
        print(f"Ошибка проверки команд TG: {e}")


def calc_ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def calc_rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
    rs = g / l.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.mask((l == 0) & (g > 0), 100.0).fillna(50.0)


def calc_atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, min_periods=n, adjust=False).mean()


def calc_adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr = calc_atr(h, l, c, n)
    pdi = 100.0 * pdm.ewm(alpha=1/n, min_periods=n, adjust=False).mean() / atr.replace(0, np.nan)
    ndi = 100.0 * ndm.ewm(alpha=1/n, min_periods=n, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, min_periods=n, adjust=False).mean().fillna(0.0)


def render_signal_chart(df_plot, symbol, direction, entry, sl, tp1, tp2, strategy_name):
    buf = io.BytesIO()
    fig = None
    try:
        sub = df_plot.tail(45).copy()
        sub.index = pd.to_datetime(sub["ts"], unit="ms")
        sub = sub[["open", "high", "low", "close", "vol"]].rename(columns={"vol": "volume"})

        mc = mpf.make_marketcolors(up="#26a69a", down="#ef5350", inherit=True)
        style = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, gridstyle=":")
        hlines = dict(
            hlines=[entry, sl, tp1, tp2],
            colors=["#2196f3", "#ff5252", "#ffb74d", "#00e676"],
            linestyle=["--", "-", "-.", "-"],
            linewidths=[1.2, 1.4, 1.2, 1.4]
        )
        fig, _ = mpf.plot(
            sub,
            type="candle",
            style=style,
            title=f"\n{symbol} | {direction} ({strategy_name})",
            ylabel="Price (USDT)",
            volume=True,
            hlines=hlines,
            figsize=(9, 5),
            returnfig=True
        )
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        buf.seek(0)
        return buf
    except Exception as e:
        print(f"Ошибка рендера графика {symbol}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def fetch_ohlcv_safe(exchange, symbol, timeframe="1h", limit=260):
    try:
        raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw or len(raw) < 120:
            return None
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
        df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        return df.iloc[:-1].reset_index(drop=True)
    except Exception:
        return None


def build_4h_and_1d(df1):
    h4_ms, d1_ms = 14_400_000, 86_400_000
    g4 = df1.assign(bar=(df1["ts"] // h4_ms) * h4_ms).groupby("bar")
    df4 = g4.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                 close=("close", "last"), vol=("vol", "sum"), n=("ts", "count"))
    df4 = df4[df4["n"] == 4].drop(columns="n").reset_index().rename(columns={"bar": "ts"})

    gd = df1.assign(bar=(df1["ts"] // d1_ms) * d1_ms).groupby("bar")
    dfd = gd.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                 close=("close", "last"), vol=("vol", "sum"), n=("ts", "count"))
    dfd = dfd[dfd["n"] == 24].drop(columns="n").reset_index().rename(columns={"bar": "ts"})
    return df4, dfd


def get_liquid_universe(exchange):
    markets = exchange.load_markets()
    tickers = exchange.fetch_tickers()
    ranked = []
    for sym, m in markets.items():
        if not m.get("swap") or m.get("quote") != "USDT" or not m.get("active", True):
            continue
        if not sym.isascii():
            continue
        t = tickers.get(sym, {})
        q_vol = float(t.get("quoteVolume") or 0.0)
        if q_vol > 0:
            ranked.append((q_vol, sym))
    ranked.sort(reverse=True)
    top_syms = [s for _, s in ranked[:TOP_N_COINS] if s != "BTC/USDT:USDT"]
    return ["BTC/USDT:USDT"] + top_syms


def run_bot():
    now_local = datetime.now(LOCAL_TZ)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    print(f"[{now_local.strftime('%Y-%m-%d %H:%M:%S')} UTC+8] Запуск сканера BingX (Чемпион #0915)...")

    state = load_state()
    exchange = ccxt.bingx({"enableRateLimit": True, "options": {"defaultType": "swap"}})

    symbols = get_liquid_universe(exchange)
    all_symbols = list(dict.fromkeys(symbols + [t["pair"] for t in state["active"]]))

    market_data = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_ohlcv_safe, exchange, s, "1h", 520): s for s in all_symbols}
        for fut, sym in futures.items():
            df1 = fut.result()
            if df1 is not None and len(df1) >= 250:
                market_data[sym] = df1

    if "BTC/USDT:USDT" not in market_data:
        print("Не удалось получить данные BTC/USDT:USDT.")
        return

    # 1. СОПРОВОЖДЕНИЕ ОТКРЫТЫХ СДЕЛОК (24/7)
    still_active = []
    for trade in state["active"]:
        pair = trade["pair"]
        df1 = market_data.get(pair)
        if df1 is None:
            still_active.append(trade)
            continue

        new_bars = df1[df1["ts"] >= trade["entry_ts"]]
        closed = False
        pnl = 0.0
        reason = ""

        for _, r in new_bars.iterrows():
            if int(r["ts"]) <= int(trade.get("last_checked_ts", 0)):
                continue
            trade["last_checked_ts"] = int(r["ts"])
            trade["bars"] = int(trade.get("bars", 0)) + 1
            hi, lo, cl = float(r["high"]), float(r["low"]), float(r["close"])

            if trade["dir"] == "LONG":
                if lo <= trade["sl"]:
                    be_prof = trade["risk"] * 0.5 * BE_PLUS_R if trade["tp1_hit"] else 0.0
                    pnl = (trade["realized"] + be_prof - trade["pos"] * FEE_ROUNDTRIP) if trade["tp1_hit"] else (-trade["risk"] - trade["pos"] * FEE_ROUNDTRIP)
                    reason = "Безубыток (+0.25R)" if trade["tp1_hit"] else "Stop-Loss"
                    closed = True
                    break
                if not trade["tp1_hit"] and hi >= trade["tp1"]:
                    trade["tp1_hit"] = True
                    dist_init = trade["tp1"] - trade["entry"]
                    trade["sl"] = round(trade["entry"] + dist_init * BE_PLUS_R, 8)
                    trade["realized"] += trade["risk"] * 0.5 * trade["rr1"]
                    send_tg_message(
                        f"🟡 <b>TP1 ВЗЯТ ({pair} LONG)</b>\n"
                        f"Закрыто 50% позиции. Стоп переведён в профит <b>+0.25R</b> ({trade['sl']})."
                    )
                if trade["tp1_hit"] and hi >= trade["tp2"]:
                    pnl = trade["realized"] + trade["risk"] * 0.5 * trade["rr2"] - trade["pos"] * FEE_ROUNDTRIP
                    reason = "Take-Profit 2 (Полный тейк)"
                    closed = True
                    break
                if trade["bars"] >= trade["max_b"]:
                    rem = 0.5 if trade["tp1_hit"] else 1.0
                    pnl = trade["realized"] + (trade["pos"] * rem * (cl - trade["entry"]) / trade["entry"]) - trade["pos"] * FEE_ROUNDTRIP
                    reason = "Закрытие по таймеру"
                    closed = True
                    break
            else:
                if hi >= trade["sl"]:
                    be_prof = trade["risk"] * 0.5 * BE_PLUS_R if trade["tp1_hit"] else 0.0
                    pnl = (trade["realized"] + be_prof - trade["pos"] * FEE_ROUNDTRIP) if trade["tp1_hit"] else (-trade["risk"] - trade["pos"] * FEE_ROUNDTRIP)
                    reason = "Безубыток (+0.25R)" if trade["tp1_hit"] else "Stop-Loss"
                    closed = True
                    break
                if not trade["tp1_hit"] and lo <= trade["tp1"]:
                    trade["tp1_hit"] = True
                    dist_init = trade["entry"] - trade["tp1"]
                    trade["sl"] = round(trade["entry"] - dist_init * BE_PLUS_R, 8)
                    trade["realized"] += trade["risk"] * 0.5 * trade["rr1"]
                    send_tg_message(
                        f"🟡 <b>TP1 ВЗЯТ ({pair} SHORT)</b>\n"
                        f"Закрыто 50% позиции. Стоп переведён в профит <b>+0.25R</b> ({trade['sl']})."
                    )
                if trade["tp1_hit"] and lo <= trade["tp2"]:
                    pnl = trade["realized"] + trade["risk"] * 0.5 * trade["rr2"] - trade["pos"] * FEE_ROUNDTRIP
                    reason = "Take-Profit 2 (Полный тейк)"
                    closed = True
                    break
                if trade["bars"] >= trade["max_b"]:
                    rem = 0.5 if trade["tp1_hit"] else 1.0
                    pnl = trade["realized"] + (trade["pos"] * rem * (trade["entry"] - cl) / trade["entry"]) - trade["pos"] * FEE_ROUNDTRIP
                    reason = "Закрытие по таймеру"
                    closed = True
                    break

        if closed:
            state["deposit"] = round(state["deposit"] + pnl, 2)
            state["cooldown"][pair] = now_ms + COOLDOWN_HOURS * 3_600_000
            if pnl >= 0:
                state["stats"]["wins"] += 1
            else:
                state["stats"]["losses"] += 1
            state["stats"]["total_pnl"] = round(state["stats"]["total_pnl"] + pnl, 2)
            emoji = "✅" if pnl >= 0 else "❌"
            send_tg_message(
                f"{emoji} <b>СДЕЛКА ЗАКРЫТА: {pair} ({trade['dir']})</b>\n"
                f"Причина: {reason}\n"
                f"Итог сделки: <b>{pnl:+.2f}$</b>\n"
                f"Текущий баланс: <b>{state['deposit']:.2f}$</b>"
            )
        else:
            still_active.append(trade)

    state["active"] = still_active

    # === ПРОВЕРКА ПАУЗЫ (перед поиском новых сигналов) ===
    if state.get("paused", False):
        print("Бот на паузе (/pause). Новые входы отключены.")
        save_state(state)
        return

    # 2. ПОИСК НОВЫХ СИГНАЛОВ (СТРОГО В ОКНЕ 14:00 - 23:00 UTC+8)
    if not (ENTRY_HOUR_START <= now_local.hour < ENTRY_HOUR_END):
        print(f"Вне окна торговли ({now_local.hour}:00 UTC+8). Новые входы отключены.")
        save_state(state)
        return

    if state["deposit"] <= 2.0 or len(state["active"]) >= MAX_OPEN:
        save_state(state)
        return

    btc1 = market_data["BTC/USDT:USDT"].copy()
    btc4, _ = build_4h_and_1d(btc1)
    if len(btc4) < 55 or len(btc1) < 30:
        save_state(state)
        return

    btc4["e50"] = calc_ema(btc4["close"], 50)
    btc_bull = bool((btc4["close"].iloc[-1] > btc4["e50"].iloc[-1]) and (btc4["e50"].iloc[-1] > btc4["e50"].iloc[-4]))
    btc_bear = bool((btc4["close"].iloc[-1] < btc4["e50"].iloc[-1]) and (btc4["e50"].iloc[-1] < btc4["e50"].iloc[-4]))
    btc_r24 = float(btc1["close"].iloc[-1] / btc1["close"].iloc[-25] - 1.0)

    is_4h_close = (now_local.hour % 4 == 0 and now_local.minute < 15)

    for pair in symbols:
        if pair == "BTC/USDT:USDT" or len(state["active"]) >= MAX_OPEN:
            continue
        if any(x["pair"] == pair for x in state["active"]):
            continue
        if now_ms < int(state["cooldown"].get(pair, 0)):
            continue

        df1 = market_data.get(pair)
        if df1 is None or len(df1) < 120:
            continue

        df4, dfd = build_4h_and_1d(df1)
        if len(df4) < 55 or len(dfd) < 22:
            continue

        df1 = df1.copy()
        df1["e20"] = calc_ema(df1["close"], 20)
        df1["rsi"] = calc_rsi(df1["close"], 14)
        df1["atr"] = calc_atr(df1["high"], df1["low"], df1["close"], 14)
        df1["adx"] = calc_adx(df1["high"], df1["low"], df1["close"], 14)
        df1["vr"] = df1["vol"] / df1["vol"].rolling(20).mean().replace(0, np.nan)
        df1["ret24"] = df1["close"] / df1["close"].shift(24) - 1.0
        df1["r6_hi"] = df1["high"].shift(1).rolling(6).max()
        s1 = df1["close"].rolling(20).mean()
        d1_std = df1["close"].rolling(20).std()
        df1["bb25_up"] = s1 + 2.5 * d1_std
        df1["bb25_dn"] = s1 - 2.5 * d1_std

        df4["e50"] = calc_ema(df4["close"], 50)
        df4["atr4"] = calc_atr(df4["high"], df4["low"], df4["close"], 14)
        df4["adx4"] = calc_adx(df4["high"], df4["low"], df4["close"], 14)
        dfd["e20d"] = calc_ema(dfd["close"], 20)

        sig = df1.iloc[-1]
        h4 = df4.iloc[-1]
        d1 = dfd.iloc[-1]

        entry = float(sig["close"])
        c1, atr1, rsi1, adx1, vr1 = entry, float(sig["atr"]), float(sig["rsi"]), float(sig["adx"]), float(sig["vr"])
        c4, atr4, adx4 = float(h4["close"]), float(h4["atr4"]), float(h4["adx4"])
        bd_up = bool(d1["close"] > d1["e20d"])
        bd_dn = bool(d1["close"] < d1["e20d"])

        direction, sl, rr1, rr2, max_b, strat_label = None, 0.0, 1.0, 2.6, 60, ""

        if (not btc_bear) and adx1 <= 24.0 and rsi1 <= 25.0 and c1 < float(sig["bb25_dn"]) and vr1 >= 1.5:
            direction, sl, max_b, strat_label = "LONG", entry - 2.0 * atr1, 24, "Флэт BB2.5 + RSI"
        elif (not btc_bull) and adx1 <= 24.0 and rsi1 >= 75.0 and c1 > float(sig["bb25_up"]) and vr1 >= 1.5:
            direction, sl, max_b, strat_label = "SHORT", entry + 2.0 * atr1, 24, "Флэт BB2.5 + RSI"

        elif is_4h_close and bd_up and btc_bull and adx4 >= 23.0 and float(h4["low"]) <= float(h4["e50"]) and c4 > float(h4["e50"]):
            direction, sl, rr1, rr2, max_b, strat_label = "LONG", entry - 2.2 * atr4, 1.2, 2.8, 120, "Тренд 1D + откат 4H EMA50"
        elif is_4h_close and bd_dn and btc_bear and adx4 >= 23.0 and float(h4["high"]) >= float(h4["e50"]) and c4 < float(h4["e50"]):
            direction, sl, rr1, rr2, max_b, strat_label = "SHORT", entry + 2.2 * atr4, 1.2, 2.8, 120, "Тренд 1D + откат 4H EMA50"

        elif btc_bull and btc_r24 >= 0.022 and (float(sig["ret24"]) - btc_r24) <= -0.018 and c1 > float(sig["e20"]) and vr1 >= 1.4 and adx1 >= 24.0:
            direction, sl, max_b, strat_label = "LONG", entry - 2.0 * atr1, 36, "Догоняющий альт vs BTC"
        elif btc_bear and btc_r24 <= -0.025 and (float(sig["ret24"]) - btc_r24) >= 0.020 and c1 < float(sig["e20"]) and vr1 >= 1.5 and adx1 >= 25.0:
            direction, sl, max_b, strat_label = "SHORT", entry + 2.0 * atr1, 36, "Догоняющий альт SHORT vs BTC"

        elif now_local.hour in (15, 16) and btc_bull and c1 > float(sig["r6_hi"]) and vr1 >= 1.35 and adx1 >= 25.0:
            direction, sl, max_b, strat_label = "LONG", entry - 2.0 * atr1, 16, "Пробой открытия Европы"

        if not direction:
            continue

        same_cnt = sum(1 for x in state["active"] if x["dir"] == direction)
        if same_cnt >= MAX_PER_SIDE:
            continue

        sl_pct = abs(entry - sl) / entry * 100.0
        if not (1.8 <= sl_pct <= 8.0):
            continue

        eff_risk = RISK_PCT * (HEAT_SCALE if same_cnt >= 2 else 1.0)
        risk_usd = round(state["deposit"] * eff_risk, 4)
        pos = round(risk_usd / (sl_pct / 100.0), 4)
        lev = max(1, min(int(1.0 / (1.3 * (sl_pct / 100.0) + 0.006)), LEV_CAP))
        if pos > state["deposit"] * 0.60 * lev:
            pos = round(state["deposit"] * 0.60 * lev, 4)
            risk_usd = round(pos * (sl_pct / 100.0), 4)

        dist = abs(entry - sl)
        tp1 = round(entry + dist * rr1 if direction == "LONG" else entry - dist * rr1, 8)
        tp2 = round(entry + dist * rr2 if direction == "LONG" else entry - dist * rr2, 8)
        sl = round(sl, 8)

        trade_obj = {
            "pair": pair,
            "dir": direction,
            "strategy": strat_label,
            "entry": entry,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "tp1_hit": False,
            "realized": 0.0,
            "risk": risk_usd,
            "pos": pos,
            "lev": lev,
            "rr1": rr1,
            "rr2": rr2,
            "bars": 0,
            "max_b": max_b,
            "entry_ts": int(sig["ts"]),
            "last_checked_ts": int(sig["ts"])
        }
        state["active"].append(trade_obj)

        chart_buf = render_signal_chart(df1, pair, direction, entry, sl, tp1, tp2, strat_label)
        msg = (
            f"🚀 <b>НОВЫЙ СИГНАЛ: {pair} ({direction})</b>\n"
            f"Модуль: <i>{strat_label}</i>\n\n"
            f"Вход: <code>{entry}</code>\n"
            f"Стоп-лосс: <code>{sl}</code> (-{sl_pct:.2f}%)\n"
            f"Тейк 1 (50% + БУ +0.25R): <code>{tp1}</code>\n"
            f"Тейк 2 (50%): <code>{tp2}</code>\n\n"
            f"Объём позиции: <b>{pos:.2f}$</b> (Плечо: <b>{lev}x</b>, Риск: <b>{risk_usd:.2f}$</b>)\n"
            f"Депозит: <b>{state['deposit']:.2f}$</b> | Слоты: {len(state['active'])}/{MAX_OPEN}"
        )
        send_tg_message(msg, chart_buf)

    save_state(state)
    print("Цикл завершён успешно.")


if __name__ == "__main__":
    print(f"[BOOT] BOT_TOKEN={'SET' if BOT_TOKEN else 'MISSING'}, "
          f"CHAT_IDS={CHAT_IDS}, STATE={STATE_FILE}")

    try:
        init_state = load_state()
        send_welcome(init_state)
        init_state["last_heartbeat_ts"] = int(datetime.now(timezone.utc).timestamp() * 1000)
        save_state(init_state)
    except Exception as e:
        print(f"[BOOT] Ошибка welcome: {e}")

    iteration = 0
    while True:
        iteration += 1
        print(f"\n[LOOP #{iteration}] {datetime.now(LOCAL_TZ).strftime('%Y-%m-%d %H:%M:%S')} UTC+8")

        try:
            run_bot()
        except Exception as e:
            print(f"[LOOP] Ошибка run_bot: {e}")

        try:
            check_tg_commands()
        except Exception as e:
            print(f"[LOOP] Ошибка команд TG: {e}")

        try:
            check_heartbeat()
        except Exception as e:
            print(f"[LOOP] Ошибка heartbeat: {e}")

        print(f"[LOOP] Пауза {LOOP_INTERVAL_SEC}s...")
        time.sleep(LOOP_INTERVAL_SEC)
