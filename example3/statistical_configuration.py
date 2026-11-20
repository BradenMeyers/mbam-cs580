import numpy as np

# One experiment: y observed at x = 1, 2, ..., 10.
records = [
    {"x": np.arange(1.0, 11.0)},
]

kwargs = dict(
    prediction_layout=[10],   # 10 predictions (one per x) for the one record
)


# --- Plotting hooks (both optional) --------------------------------------
# `relevon plot predictions` infers the x axis from the records when it can.
# Here the record is a single-key mapping {"x": array}, which the template says
# inference already handles, so these hooks are not required. They are written
# out so you can see the contract and edit them.

def plot_record(record):
    """Return one x value per prediction this record emits.

    The record emits len(record["x"]) predictions, so return exactly that many
    x values, in the same order as the predictions. `series` is optional; it
    would split the points into separate traces (e.g. one per dose).
    """
    return {"x": [float(v) for v in record["x"]]}


def plot_predictions(values, records, observed=None):
    """Full control: return a Plotly figure as plain JSON (no plotly import).

    values:   flat vector of ALL predictions, records concatenated in order
              (length = sum(prediction_layout) = 10 here).
    records:  the `records` list above.
    observed: the overlay data set vector (same layout as `values`), or None.
    """
    values = np.asarray(values, dtype=float)
    x = np.concatenate([np.asarray(r["x"], dtype=float) for r in records])

    traces = [{
        "type": "scatter", "mode": "lines+markers", "name": "predicted  y = k1·x/(k2 + x)",
        "x": x.tolist(), "y": values.tolist(),
    }]
    if observed is not None:
        traces.append({
            "type": "scatter", "mode": "markers", "name": "observed",
            "x": x.tolist(), "y": np.asarray(observed, dtype=float).tolist(),
        })

    return {
        "data": traces,
        "layout": {
            "title": {"text": "y = k1·x / (k2 + x)"},
            "xaxis": {"title": {"text": "x"}},
            "yaxis": {"title": {"text": "y"}},
        },
    }
