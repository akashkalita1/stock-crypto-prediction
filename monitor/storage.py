"""Persistence helpers for monitor config, state, actions, and history."""

from __future__ import annotations

import gzip
import json
import os
from glob import glob
from typing import Any, Iterable

from monitor.config import MonitorSettings, utc_now_iso
from monitor.types import MonitorEvent, MonitorSnapshot, MonitorState, MonitorWatchlistConfig


def _json_default(value: Any) -> Any:
    if hasattr(value, "__float__"):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


class MonitorStorage:
    """Read/write access to all monitor persistence artifacts."""

    def __init__(self, settings: MonitorSettings | None = None) -> None:
        self.settings = settings or MonitorSettings()
        self.output_dir = self.settings.output_dir
        self.state_path = os.path.join(self.output_dir, self.settings.state_filename)
        self.config_path = os.path.join(self.output_dir, self.settings.config_filename)
        self.history_path = os.path.join(self.output_dir, self.settings.history_filename)
        self.actions_path = os.path.join(self.output_dir, self.settings.actions_filename)
        self.history_meta_path = os.path.join(self.output_dir, self.settings.history_meta_filename)
        self.model_dir = os.path.join(self.output_dir, self.settings.model_dirname)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

    def _read_json(self, path: str) -> dict[str, Any] | None:
        try:
            with open(path) as handle:
                return json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write_json(self, path: str, payload: dict[str, Any]) -> None:
        with open(path, "w") as handle:
            json.dump(payload, handle, indent=2, default=_json_default)

    def load_watchlist_config(self) -> MonitorWatchlistConfig:
        return MonitorWatchlistConfig.from_dict(self._read_json(self.config_path))

    def save_watchlist_config(self, config: MonitorWatchlistConfig) -> MonitorWatchlistConfig:
        existing = self.load_watchlist_config()
        config.version = max(existing.version, config.version) + 1
        config.updated_at = utc_now_iso()
        self._write_json(self.config_path, config.to_dict())
        return config

    def load_state(self) -> MonitorState:
        return MonitorState.from_dict(self._read_json(self.state_path))

    def save_state(self, state: MonitorState) -> MonitorState:
        state.generated_at = utc_now_iso()
        self._write_json(self.state_path, state.to_dict())
        return state

    def _load_history_meta(self) -> dict[str, Any]:
        meta = self._read_json(self.history_meta_path)
        if not meta:
            meta = {
                "active_month": None,
                "last_written_at": None,
                "archives": [],
            }
        meta.setdefault("archives", [])
        return meta

    def _save_history_meta(self, meta: dict[str, Any]) -> None:
        self._write_json(self.history_meta_path, meta)

    def _archive_current_history_if_needed(self, current_month: str, meta: dict[str, Any]) -> None:
        active_month = meta.get("active_month")
        if not active_month or active_month == current_month:
            return
        if not os.path.exists(self.history_path):
            meta["active_month"] = current_month
            return
        archive_path = os.path.join(self.output_dir, f"monitor_history_{active_month}.jsonl.gz")
        if not os.path.exists(archive_path):
            os.replace(self.history_path, archive_path)
            archives = set(meta.get("archives", []))
            archives.add(os.path.basename(archive_path))
            meta["archives"] = sorted(archives)
        meta["active_month"] = current_month

    def append_history_record(self, record: dict[str, Any] | MonitorEvent) -> None:
        payload = record.to_dict() if isinstance(record, MonitorEvent) else dict(record)
        payload.setdefault("timestamp", utc_now_iso())
        timestamp = str(payload["timestamp"])
        current_month = timestamp[:7]

        meta = self._load_history_meta()
        self._archive_current_history_if_needed(current_month, meta)
        meta["active_month"] = current_month
        meta["last_written_at"] = timestamp
        self._save_history_meta(meta)

        with gzip.open(self.history_path, "at") as handle:
            handle.write(json.dumps(payload, default=_json_default) + "\n")

    def append_history_records(self, records: Iterable[dict[str, Any] | MonitorEvent]) -> None:
        for record in records:
            self.append_history_record(record)

    def read_history(
        self,
        *,
        limit: int | None = None,
        ticker: str | None = None,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        paths = [self.history_path]
        paths.extend(sorted(glob(os.path.join(self.output_dir, "monitor_history_*.jsonl.gz"))))
        seen_paths = []
        records: list[dict[str, Any]] = []
        for path in paths:
            if path in seen_paths or not os.path.exists(path):
                continue
            seen_paths.append(path)
            with gzip.open(path, "rt") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ticker and payload.get("ticker") != ticker:
                        continue
                    if event_type and payload.get("event_type") != event_type:
                        continue
                    records.append(payload)
        records.sort(key=lambda item: item.get("timestamp", ""))
        if limit is not None and limit >= 0:
            return records[-limit:]
        return records

    def _append_command(self, command: dict[str, Any]) -> dict[str, Any]:
        payload = dict(command)
        payload.setdefault("timestamp", utc_now_iso())
        with open(self.actions_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=_json_default) + "\n")
        return payload

    def load_actions(self) -> dict[str, Any]:
        commands: list[dict[str, Any]] = []
        if os.path.exists(self.actions_path):
            try:
                with open(self.actions_path, encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(payload, dict):
                            commands.append(payload)
            except OSError:
                commands = []

        retrain_requests: set[str] = set()
        refresh_requested = False
        for command in commands:
            command_type = str(command.get("type") or "").lower()
            if command_type == "refresh":
                refresh_requested = True
            if command_type != "retrain":
                continue
            tickers = command.get("tickers")
            if isinstance(tickers, str):
                tickers = [part.strip().upper() for part in tickers.split(",") if part.strip()]
            elif isinstance(tickers, list):
                tickers = [str(part).strip().upper() for part in tickers if str(part).strip()]
            else:
                ticker = str(command.get("ticker") or "").strip().upper()
                tickers = [ticker] if ticker else []
            retrain_requests.update(tickers)
            if str(command.get("scope") or "").lower() == "all":
                retrain_requests.add("*")

        return {
            "commands": commands,
            "retrain_requests": sorted(retrain_requests),
            "refresh_requested": refresh_requested,
            "updated_at": commands[-1]["timestamp"] if commands else utc_now_iso(),
        }

    def save_actions(self, payload: dict[str, Any]) -> dict[str, Any]:
        commands = payload.get("commands", []) if isinstance(payload, dict) else []
        with open(self.actions_path, "w", encoding="utf-8") as handle:
            for command in commands:
                handle.write(json.dumps(command, default=_json_default) + "\n")
        return self.load_actions()

    def request_retrain(self, ticker: str) -> dict[str, Any]:
        return self._append_command(
            {
                "type": "retrain",
                "ticker": ticker.upper(),
                "tickers": [ticker.upper()],
                "scope": "selected",
            }
        )

    def consume_retrain_requests(self) -> tuple[list[str], bool]:
        actions = self.load_actions()
        requests = [str(symbol).upper() for symbol in actions.get("retrain_requests", [])]
        refresh_requested = bool(actions.get("refresh_requested"))
        if actions.get("commands"):
            self.save_actions({"commands": []})
        if "*" in requests:
            requests = ["*"]
        return requests, refresh_requested

    def state_snapshot(self, state: MonitorState) -> dict[str, Any]:
        return state.to_dict()
