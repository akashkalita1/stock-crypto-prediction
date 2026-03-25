"""
Flask dashboard for the Stock & Crypto Price Predictor.
Serves a single-page dark-themed UI that displays run metrics, charts,
and forecast data produced by the main pipeline.
"""

import base64
import glob
import json
import os

from flask import Flask, jsonify, render_template, send_file

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

app = Flask(__name__, template_folder="templates")


def _load_json(path: str) -> dict | list | None:
    """Read and parse a JSON file, returning *None* on any failure."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _load_images() -> list[dict]:
    """Base64-encode every PNG in the output directory.

    Silently skips individual files that cannot be read so one corrupt
    or locked image never takes down the whole grid.
    """
    images: list[dict] = []
    for path in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.png"))):
        try:
            with open(path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            images.append({
                "name": os.path.basename(path),
                "data": encoded,
            })
        except OSError:
            pass
    return images


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    metadata_path = os.path.join(OUTPUT_DIR, "run_metadata.json")
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        metadata = {}

    images = _load_images()

    report_tickers = [
        f.replace("accuracy_report_", "").replace(".html", "")
        for f in os.listdir(OUTPUT_DIR)
        if f.startswith("accuracy_report_") and f.endswith(".html")
    ] if os.path.exists(OUTPUT_DIR) else []

    return render_template("index.html", metadata=metadata, images=images,
                           report_tickers=report_tickers)


@app.route("/accuracy/<ticker>")
def accuracy_report(ticker):
    report_path = os.path.join(OUTPUT_DIR, f"accuracy_report_{ticker}.html")
    if not os.path.exists(report_path):
        return f"Accuracy report for {ticker} not found.", 404
    return send_file(report_path)


@app.route("/api/report")
def api_report():
    data = _load_json(os.path.join(OUTPUT_DIR, "run_metadata.json"))
    if data is None:
        return jsonify({"error": "run_metadata.json not found"}), 404
    return jsonify(data)


@app.route("/api/compare")
def api_compare():
    data = _load_json(os.path.join(OUTPUT_DIR, "comparison_results.json"))
    if data is None:
        return jsonify([])
    return jsonify(data)
