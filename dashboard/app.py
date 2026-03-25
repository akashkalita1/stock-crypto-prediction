"""
Flask dashboard for the Stock & Crypto Price Predictor.

This version serves two surfaces:
  - a live intraday monitor that reads monitor state from output/
  - the existing batch report / chart artifacts produced by the CLI pipeline

The dashboard never assumes the monitor worker exists. If the monitor files
are absent, it falls back to the batch views and empty monitor placeholders.
"""

from __future__ import annotations

import base64
import glob
import gzip
import json
import os
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request, send_file

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

DEFAULT_MONITOR_SETTINGS = {
    "sentiment_enabled": True,
    "poll_interval_seconds": 15,
}

ALLOWED_ASSET_TYPES = {"stock", "crypto"}
ALLOWED_INTERVALS = {"5m", "15m", "1h"}

app = Flask(__name__, template_folder="templates")
app.config["JSON_SORT_KEYS"] = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _output_path(*parts: str) -> str:
    return os.path.join(OUTPUT_DIR, *parts)


def _monitor_state_path() -> str:
    return _output_path("monitor_state.json")


def _monitor_config_path() -> str:
    return _output_path("monitor_config.json")


def _monitor_commands_path() -> str:
    return _output_path("monitor_commands.jsonl")


def _monitor_history_glob() -> str:
    return _output_path("monitor_history*.jsonl*")


def _run_metadata_path() -> str:
    return _output_path("run_metadata.json")


def _comparison_results_path() -> str:
    return _output_path("comparison_results.json")


def _load_json(path: str, default=None):
    """Read and parse JSON from *path*, returning *default* on failure."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def _write_json(path: str, payload) -> None:
    """Atomically write JSON to *path*."""
    _ensure_output_dir()
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            indent=2,
            sort_keys=False,
            default=lambda x: float(x) if hasattr(x, "__float__") else str(x),
        )
        f.write("\n")
    os.replace(tmp_path, path)


def _append_jsonl(path: str, payload: dict) -> None:
    _ensure_output_dir()
    with open(path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                payload,
                default=lambda x: float(x) if hasattr(x, "__float__") else str(x),
            )
        )
        f.write("\n")


def _safe_int(value, default: int, minimum: int | None = None, maximum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def _coerce_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _format_seconds(value) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if seconds < 60:
        return f"{int(round(seconds))}s"
    if seconds < 3600:
        return f"{int(round(seconds / 60.0))}m"
    return f"{round(seconds / 3600.0, 1)}h"


def _load_images() -> list[dict]:
    """Base64-encode every PNG in the output directory."""
    images: list[dict] = []
    for path in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.png"))):
        try:
            with open(path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            images.append({"name": os.path.basename(path), "data": encoded})
        except OSError:
            continue
    return images


def _normalize_watchlist_item(item, fallback_ticker: str | None = None) -> dict:
    """Normalize watchlist rows from a worker-generated config/state payload."""
    if isinstance(item, str):
        item = {"ticker": item}
    item = dict(item or {})

    ticker = str(
        item.get("ticker")
        or item.get("symbol")
        or item.get("name")
        or fallback_ticker
        or ""
    ).strip().upper()

    asset_type = str(item.get("asset_type") or item.get("market_type") or "stock").lower()
    if asset_type not in ALLOWED_ASSET_TYPES:
        asset_type = "stock"

    interval = str(item.get("interval") or "15m")
    if interval not in ALLOWED_INTERVALS:
        interval = "15m"

    raw_freshness = item.get("freshness")
    if raw_freshness is None and item.get("freshness_seconds") is not None:
        raw_freshness = _format_seconds(item.get("freshness_seconds"))

    reason = item.get("reason") or item.get("summary") or item.get("explanation") or ""
    if not reason and isinstance(item.get("reasons"), list):
        reason = "; ".join(str(entry) for entry in item.get("reasons", [])[:3])

    return {
        "ticker": ticker,
        "asset_type": asset_type,
        "interval": interval,
        "enabled": _coerce_bool(item.get("enabled", True), default=True),
        "sentiment_enabled": _coerce_bool(item.get("sentiment_enabled", True), default=True),
        "stance": str(item.get("stance") or item.get("bias") or item.get("signal_state") or "NEUTRAL").upper(),
        "action": str(item.get("action") or item.get("signal") or "HOLD").upper(),
        "confidence": item.get("confidence"),
        "freshness": raw_freshness or item.get("freshness_text") or item.get("age") or "unknown",
        "freshness_seconds": item.get("freshness_seconds"),
        "last_update": item.get("last_update") or item.get("last_update_time") or item.get("updated_at") or item.get("timestamp"),
        "model_age": item.get("model_age") or item.get("model_age_minutes") or item.get("model_age_text"),
        "sentiment_status": item.get("sentiment_status") or item.get("news_status") or "news unavailable",
        "reason": reason,
        "reasons": item.get("reasons") or [],
        "status": str(item.get("status") or ("error" if item.get("error") else "ok")).lower(),
        "price": item.get("price") or item.get("last_price") or item.get("current_close") or item.get("close"),
        "change_pct": item.get("change_pct") or item.get("pct_change"),
        "error": item.get("error"),
        "streak": item.get("streak") or item.get("consecutive_bars"),
        "retrain_due_at": item.get("retrain_due_at") or item.get("next_retrain_at"),
        "components": item.get("components") or {},
    }


def _normalize_config(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    watchlist = raw.get("watchlist")
    if watchlist is None:
        watchlist = raw.get("items")
    if watchlist is None:
        watchlist = raw.get("tickers")
    if watchlist is None and isinstance(raw.get("state"), dict):
        state_watchlist = raw["state"].get("watchlist")
        if state_watchlist is not None:
            watchlist = state_watchlist

    normalized_watchlist = []
    if isinstance(watchlist, dict):
        for ticker, item in watchlist.items():
            normalized_watchlist.append(_normalize_watchlist_item(item, fallback_ticker=ticker))
    elif isinstance(watchlist, list):
        normalized_watchlist = [_normalize_watchlist_item(item) for item in watchlist]

    settings = dict(DEFAULT_MONITOR_SETTINGS)
    raw_settings = raw.get("settings")
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    settings.update(raw_settings)
    settings["sentiment_enabled"] = _coerce_bool(
        raw.get("sentiment_enabled", settings.get("sentiment_enabled", True)),
        default=True,
    )
    settings["poll_interval_seconds"] = _safe_int(
        settings.get("poll_interval_seconds"), DEFAULT_MONITOR_SETTINGS["poll_interval_seconds"], minimum=5, maximum=300
    )

    return {
        "watchlist": [item for item in normalized_watchlist if item.get("ticker")],
        "settings": settings,
        "last_updated": raw.get("last_updated") or raw.get("updated_at") or raw.get("timestamp"),
        "source": raw.get("source") or "monitor_config.json",
    }


def _load_monitor_config() -> dict:
    return _normalize_config(_load_json(_monitor_config_path(), default={}))


def _normalize_state(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    items = raw.get("watchlist")
    if items is None:
        items = raw.get("items")
    if items is None:
        items = raw.get("tickers")
    if isinstance(items, dict):
        items = [
            dict(state or {}, ticker=ticker)
            for ticker, state in items.items()
        ]
    if items is None and isinstance(raw.get("by_ticker"), dict):
        items = list(raw["by_ticker"].values())
    if items is None and isinstance(raw.get("signals"), dict):
        items = [
            dict({"ticker": ticker}, **(value if isinstance(value, dict) else {"value": value}))
            for ticker, value in raw["signals"].items()
        ]

    if not isinstance(items, list):
        items = []

    normalized_items = [_normalize_watchlist_item(item) for item in items]

    status = str(raw.get("status") or raw.get("monitor_status") or ("healthy" if normalized_items else "idle")).lower()
    summary_raw = raw.get("summary")
    summary = dict(summary_raw) if isinstance(summary_raw, dict) else {}
    summary.setdefault("total", len(normalized_items))
    summary.setdefault("enabled", sum(1 for item in normalized_items if item.get("enabled")))
    summary.setdefault("bullish", sum(1 for item in normalized_items if item.get("stance") == "BULLISH"))
    summary.setdefault("bearish", sum(1 for item in normalized_items if item.get("stance") == "BEARISH"))
    summary.setdefault("neutral", sum(1 for item in normalized_items if item.get("stance") == "NEUTRAL"))
    summary.setdefault("buy", sum(1 for item in normalized_items if item.get("action") == "BUY"))
    summary.setdefault("sell", sum(1 for item in normalized_items if item.get("action") == "SELL"))
    summary.setdefault("hold", sum(1 for item in normalized_items if item.get("action") == "HOLD"))
    summary.setdefault("errored", sum(1 for item in normalized_items if item.get("status") == "error"))
    summary.setdefault("stale", sum(1 for item in normalized_items if str(item.get("freshness", "")).lower() in {"stale", "expired"}))

    alerts = raw.get("alerts") or raw.get("events") or []
    if isinstance(alerts, dict):
        alerts = list(alerts.values())
    if not isinstance(alerts, list):
        alerts = []

    normalized_alerts = []
    for alert in alerts[:50]:
        if isinstance(alert, str):
            normalized_alerts.append({"message": alert, "timestamp": None})
            continue
        alert = dict(alert or {})
        payload = alert.get("payload") if isinstance(alert.get("payload"), dict) else {}
        normalized_alerts.append(
            {
                "timestamp": alert.get("timestamp") or alert.get("created_at") or alert.get("time"),
                "ticker": str(alert.get("ticker") or alert.get("symbol") or "").upper() or None,
                "event_type": alert.get("event_type") or alert.get("type") or alert.get("kind") or "event",
                "action": str(
                    alert.get("action")
                    or alert.get("signal")
                    or alert.get("recommendation")
                    or payload.get("action")
                    or ""
                ).upper() or None,
                "stance": str(alert.get("stance") or alert.get("bias") or payload.get("stance") or "").upper() or None,
                "confidence": alert.get("confidence") or payload.get("confidence"),
                "message": alert.get("message") or alert.get("reason") or alert.get("summary") or payload.get("summary") or "",
                "details": alert.get("details"),
                "severity": str(alert.get("severity") or "info").lower(),
            }
        )

    pending_actions = raw.get("pending_actions") or raw.get("commands") or []
    if isinstance(pending_actions, dict):
        pending_actions = list(pending_actions.values())
    if not isinstance(pending_actions, list):
        pending_actions = []

    commands = []
    for command in pending_actions[:25]:
        if isinstance(command, str):
            commands.append({"message": command})
            continue
        command = dict(command or {})
        commands.append(
            {
                "timestamp": command.get("timestamp") or command.get("created_at"),
                "type": command.get("type") or command.get("command") or "command",
                "ticker": str(command.get("ticker") or command.get("symbol") or "").upper() or None,
                "message": command.get("message") or command.get("details") or "",
            }
        )

    return {
        "status": status,
        "updated_at": raw.get("generated_at") or raw.get("updated_at") or raw.get("timestamp") or raw.get("last_updated"),
        "source": raw.get("source") or "monitor_state.json",
        "summary": summary,
        "watchlist": normalized_items,
        "alerts": normalized_alerts,
        "pending_actions": commands,
        "error": raw.get("error"),
    }


def _load_monitor_state() -> dict:
    return _normalize_state(_load_json(_monitor_state_path(), default={}))


def _load_monitor_commands() -> list[dict]:
    path = _monitor_commands_path()
    if not os.path.exists(path):
        return []
    commands: list[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    commands.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    commands.reverse()
    return commands[:50]


def _load_monitor_history_records() -> list[dict]:
    records: list[dict] = []
    for path in sorted(glob.glob(_monitor_history_glob()), key=os.path.getmtime, reverse=True):
        opener = gzip.open if path.endswith(".gz") else open
        try:
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        records.append(record)
        except OSError:
            continue

    records.sort(key=lambda item: str(item.get("timestamp") or item.get("updated_at") or ""), reverse=True)
    return records


def _build_monitor_snapshot() -> dict:
    config = _load_monitor_config()
    state = _load_monitor_state()
    commands = _load_monitor_commands()
    history = _load_monitor_history_records()

    watchlist_map = {item["ticker"]: item for item in config["watchlist"]}
    for item in state["watchlist"]:
        ticker = item.get("ticker")
        if ticker:
            merged = dict(watchlist_map.get(ticker, {}))
            merged.update(item)
            watchlist_map[ticker] = _normalize_watchlist_item(merged, fallback_ticker=ticker)

    watchlist = sorted(watchlist_map.values(), key=lambda item: item["ticker"])

    summary = dict(state["summary"])
    summary["watchlist_total"] = len(watchlist)
    summary["enabled_total"] = sum(1 for item in watchlist if item.get("enabled"))
    summary["has_state"] = bool(state["watchlist"])
    summary["history_count"] = len(history)
    summary["pending_commands"] = len(commands)
    summary["sentiment_enabled"] = bool(config["settings"].get("sentiment_enabled", True))
    summary["poll_interval_seconds"] = config["settings"].get("poll_interval_seconds", 15)

    recent_events = (state["alerts"] or history[:12])[:12]

    return {
        "updated_at": state["updated_at"] or config["last_updated"] or _utc_now_iso(),
        "status": state["status"],
        "summary": summary,
        "config": config,
        "state": state,
        "watchlist": watchlist,
        "recent_events": recent_events,
        "recent_history": history[:50],
        "pending_commands": commands[:25],
        "files": {
            "state": os.path.exists(_monitor_state_path()),
            "config": os.path.exists(_monitor_config_path()),
            "history": bool(glob.glob(_monitor_history_glob())),
        },
    }


def _build_batch_context() -> dict:
    metadata = _load_json(_run_metadata_path(), default={}) or {}
    comparison_results = _load_json(_comparison_results_path(), default=[])
    images = _load_images()

    report_tickers = [
        file_name.replace("accuracy_report_", "").replace(".html", "")
        for file_name in os.listdir(OUTPUT_DIR)
        if file_name.startswith("accuracy_report_") and file_name.endswith(".html")
    ] if os.path.exists(OUTPUT_DIR) else []

    return {
        "metadata": metadata,
        "comparison_results": comparison_results or [],
        "images": images,
        "report_tickers": report_tickers,
    }


def _queue_command(command_type: str, payload: dict) -> dict:
    command = {
        "timestamp": _utc_now_iso(),
        "type": command_type,
        **payload,
    }
    _append_jsonl(_monitor_commands_path(), command)
    return command


def _upsert_watchlist_item(watchlist: list[dict], item: dict) -> list[dict]:
    ticker = item["ticker"]
    replaced = False
    updated = []
    for existing in watchlist:
        if existing.get("ticker") == ticker:
            merged = dict(existing)
            merged.update(item)
            updated.append(_normalize_watchlist_item(merged, fallback_ticker=ticker))
            replaced = True
        else:
            updated.append(existing)
    if not replaced:
        updated.append(_normalize_watchlist_item(item, fallback_ticker=ticker))
    return sorted(updated, key=lambda row: row["ticker"])


def _remove_watchlist_item(watchlist: list[dict], ticker: str) -> list[dict]:
    ticker = ticker.strip().upper()
    return [item for item in watchlist if item.get("ticker") != ticker]


def _merge_config_payload(existing: dict, payload: dict) -> dict:
    payload = dict(payload or {})
    merged = dict(existing)

    if "watchlist" in payload:
        watchlist = payload.get("watchlist") or []
        if isinstance(watchlist, dict):
            watchlist = list(watchlist.values())
        merged["watchlist"] = [_normalize_watchlist_item(item) for item in watchlist if _normalize_watchlist_item(item).get("ticker")]

    if "settings" in payload:
        settings = dict(merged.get("settings") or {})
        settings.update(payload.get("settings") or {})
        merged["settings"] = {
            "sentiment_enabled": _coerce_bool(settings.get("sentiment_enabled", True), default=True),
            "poll_interval_seconds": _safe_int(
                settings.get("poll_interval_seconds"),
                DEFAULT_MONITOR_SETTINGS["poll_interval_seconds"],
                minimum=5,
                maximum=300,
            ),
        }

    for key in ("status", "last_updated", "source"):
        if key in payload:
            merged[key] = payload[key]

    return _normalize_config(merged)


def _serialize_monitor_config(config: dict, existing_raw: dict | None = None) -> dict:
    raw = existing_raw if isinstance(existing_raw, dict) else {}
    version = int(raw.get("version", 0) or 0) + 1
    settings = {
        "sentiment_enabled": _coerce_bool(
            config.get("settings", {}).get("sentiment_enabled", True),
            default=True,
        ),
        "poll_interval_seconds": _safe_int(
            config.get("settings", {}).get("poll_interval_seconds", DEFAULT_MONITOR_SETTINGS["poll_interval_seconds"]),
            DEFAULT_MONITOR_SETTINGS["poll_interval_seconds"],
            minimum=5,
            maximum=300,
        ),
    }
    return {
        "version": version,
        "updated_at": _utc_now_iso(),
        "sentiment_enabled": settings["sentiment_enabled"],
        "settings": settings,
        "items": [
            {
                "ticker": item["ticker"],
                "asset_type": item["asset_type"],
                "interval": item["interval"],
                "enabled": _coerce_bool(item.get("enabled", True), default=True),
                "sentiment_enabled": _coerce_bool(
                    item.get("sentiment_enabled", config.get("settings", {}).get("sentiment_enabled", True)),
                    default=config.get("settings", {}).get("sentiment_enabled", True),
                ),
            }
            for item in config.get("watchlist", [])
            if item.get("ticker")
        ],
    }


# ── Routes ───────────────────────────────────────────────────────────────────


@app.route("/")
def index():
    monitor = _build_monitor_snapshot()
    batch = _build_batch_context()

    return render_template(
        "index.html",
        monitor=monitor,
        metadata=batch["metadata"],
        images=batch["images"],
        report_tickers=batch["report_tickers"],
        comparison_results=batch["comparison_results"],
    )


@app.route("/accuracy/<ticker>")
def accuracy_report(ticker):
    report_path = os.path.join(OUTPUT_DIR, f"accuracy_report_{ticker}.html")
    if not os.path.exists(report_path):
        return f"Accuracy report for {ticker} not found.", 404
    return send_file(report_path)


@app.route("/api/report")
def api_report():
    data = _load_json(_run_metadata_path())
    if data is None:
        return jsonify({"error": "run_metadata.json not found"}), 404
    return jsonify(data)


@app.route("/api/compare")
def api_compare():
    data = _load_json(_comparison_results_path())
    if data is None:
        return jsonify([])
    return jsonify(data)


@app.route("/api/monitor/state")
def api_monitor_state():
    return jsonify(_build_monitor_snapshot())


@app.route("/api/monitor/history")
def api_monitor_history():
    limit = request.args.get("limit")
    offset = request.args.get("offset")
    page = _safe_int(request.args.get("page", 1), 1, minimum=1)
    page_size = _safe_int(request.args.get("page_size", limit or 25), 25, minimum=1, maximum=200)
    ticker = (request.args.get("ticker") or "").strip().upper()
    event_type = (request.args.get("event_type") or "").strip().lower()

    records = _load_monitor_history_records()
    if ticker:
        records = [record for record in records if str(record.get("ticker") or record.get("symbol") or "").upper() == ticker]
    if event_type:
        records = [
            record for record in records
            if str(record.get("event_type") or record.get("type") or record.get("kind") or "").lower() == event_type
        ]

    total = len(records)
    if offset is not None:
        start = _safe_int(offset, 0, minimum=0)
    else:
        start = (page - 1) * page_size
    end = start + page_size
    items = records[start:end]

    return jsonify(
        {
            "page": page,
            "page_size": page_size,
            "total": total,
            "has_more": end < total,
            "items": items,
        }
    )


@app.route("/api/monitor/config", methods=["GET", "PUT", "PATCH"])
def api_monitor_config():
    if request.method == "GET":
        return jsonify(_load_monitor_config())

    payload = request.get_json(silent=True) or {}
    existing = _load_monitor_config()
    merged = _merge_config_payload(existing, payload)
    _write_json(
        _monitor_config_path(),
        _serialize_monitor_config(merged, _load_json(_monitor_config_path(), default={})),
    )
    return jsonify({"ok": True, "config": merged})


@app.route("/api/monitor/settings", methods=["GET", "PATCH", "PUT"])
def api_monitor_settings():
    config = _load_monitor_config()
    if request.method == "GET":
        return jsonify(config["settings"])

    payload = request.get_json(silent=True) or {}
    existing = dict(config)
    existing["settings"] = dict(config["settings"])
    existing["settings"].update(payload)
    merged = _merge_config_payload(config, {"settings": existing["settings"]})
    _write_json(
        _monitor_config_path(),
        _serialize_monitor_config(merged, _load_json(_monitor_config_path(), default={})),
    )
    return jsonify({"ok": True, "settings": merged["settings"]})


@app.route("/api/monitor/watchlist", methods=["GET", "POST", "PUT", "DELETE"])
def api_monitor_watchlist():
    config = _load_monitor_config()
    watchlist = list(config["watchlist"])

    if request.method == "GET":
        return jsonify({"watchlist": watchlist})

    payload = request.get_json(silent=True) or {}

    if request.method == "DELETE":
        ticker = str(payload.get("ticker") or request.args.get("ticker") or "").strip().upper()
        if not ticker:
            return jsonify({"error": "ticker is required"}), 400
        updated = _remove_watchlist_item(watchlist, ticker)
        merged = _merge_config_payload(config, {"watchlist": updated})
        _write_json(
            _monitor_config_path(),
            _serialize_monitor_config(merged, _load_json(_monitor_config_path(), default={})),
        )
        return jsonify({"ok": True, "watchlist": merged["watchlist"]})

    if "watchlist" in payload and isinstance(payload["watchlist"], list):
        updated = [_normalize_watchlist_item(item) for item in payload["watchlist"]]
        merged = _merge_config_payload(config, {"watchlist": updated})
        _write_json(
            _monitor_config_path(),
            _serialize_monitor_config(merged, _load_json(_monitor_config_path(), default={})),
        )
        return jsonify({"ok": True, "watchlist": merged["watchlist"]})

    ticker = str(payload.get("ticker") or "").strip().upper()
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400

    item = {
        "ticker": ticker,
        "asset_type": payload.get("asset_type") or "stock",
        "interval": payload.get("interval") or "15m",
        "enabled": _coerce_bool(payload.get("enabled", True), default=True),
        "sentiment_enabled": _coerce_bool(payload.get("sentiment_enabled", config["settings"].get("sentiment_enabled", True)), default=config["settings"].get("sentiment_enabled", True)),
    }
    for key in ("stance", "action", "confidence", "freshness", "last_update", "model_age", "sentiment_status", "reason", "status"):
        if key in payload:
            item[key] = payload[key]

    updated = _upsert_watchlist_item(watchlist, item)
    merged = _merge_config_payload(config, {"watchlist": updated})
    _write_json(
        _monitor_config_path(),
        _serialize_monitor_config(merged, _load_json(_monitor_config_path(), default={})),
    )
    return jsonify({"ok": True, "watchlist": merged["watchlist"], "item": item})


@app.route("/api/monitor/retrain", methods=["POST"])
def api_monitor_retrain():
    payload = request.get_json(silent=True) or {}
    ticker = str(payload.get("ticker") or "").strip().upper()
    tickers = payload.get("tickers")
    scope = str(payload.get("scope") or "").strip().lower()

    if tickers is None:
        if ticker:
            tickers = [ticker]
        elif scope == "all":
            tickers = [item["ticker"] for item in _load_monitor_config()["watchlist"]]
        else:
            tickers = []

    if isinstance(tickers, str):
        tickers = [part.strip().upper() for part in tickers.split(",") if part.strip()]
    else:
        tickers = [str(part).strip().upper() for part in tickers if str(part).strip()]

    command = _queue_command(
        "retrain",
        {
            "tickers": tickers,
            "scope": "all" if not tickers else "selected",
            "requested_by": "dashboard",
            "reason": payload.get("reason") or "manual retrain request",
        },
    )

    return jsonify({"ok": True, "queued": True, "command": command})


@app.route("/api/monitor/refresh", methods=["POST"])
def api_monitor_refresh():
    """Compatibility hook for worker-driven refresh acknowledgment."""
    command = _queue_command("refresh", {"requested_by": "dashboard"})
    return jsonify({"ok": True, "queued": True, "command": command})
