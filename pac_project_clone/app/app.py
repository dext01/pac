"""Flask web application for demand forecasting service."""
import os
import sys
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask, render_template, request, jsonify
from predictor import (
    forecast, test_evaluation, available_categories,
    all_metrics, training_history
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)


@app.route("/")
def index():
    categories = available_categories()
    metrics = all_metrics()
    return render_template("index.html", categories=categories, metrics=metrics)


@app.route("/api/forecast")
def api_forecast():
    try:
        category = request.args.get("category", "").strip()
        horizon = int(request.args.get("horizon", 12))
        horizon = max(1, min(horizon, 52))
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid parameters: {e}"}), 400

    cats = available_categories()
    if not cats:
        return jsonify({"error": "Models not trained. Run: python model/train.py"}), 503
    if category not in cats:
        category = cats[0]

    try:
        result = forecast(category, horizon)
        log.info("Forecast: category=%s horizon=%s", category, horizon)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        log.exception("Forecast error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/test_evaluation")
def api_test_evaluation():
    category = request.args.get("category", "").strip()
    cats = available_categories()
    if not cats:
        return jsonify({"error": "Models not trained"}), 503
    if category not in cats:
        category = cats[0]
    try:
        return jsonify(test_evaluation(category))
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        log.exception("Test evaluation error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/training_history")
def api_training_history():
    category = request.args.get("category", "").strip()
    cats = available_categories()
    if not cats:
        return jsonify({"error": "No models"}), 503
    if category not in cats:
        category = cats[0]
    return jsonify(training_history(category))


@app.route("/api/categories")
def api_categories():
    return jsonify(available_categories())


@app.route("/api/metrics")
def api_metrics():
    return jsonify(all_metrics())


@app.route("/health")
def health():
    cats = available_categories()
    return jsonify({"status": "ok", "models_ready": len(cats), "categories": cats})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host="0.0.0.0", port=port)
