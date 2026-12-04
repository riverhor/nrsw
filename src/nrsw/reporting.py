"""JSON output and the document branch's spectral field weights."""
import json
from pathlib import Path

from .api import Calibration, _select, score_rows


def write_json(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def trace(model, dataset, calibration: Calibration | None, *, score_rule="mean"):
    """Return combined scores and field energies from the refitted document branch."""
    query = _select(dataset, ("inference", "evaluation"))
    batch, scores = score_rows(model, query, calibration, score_rule=score_rule)
    serving = model.document.teachers[-1].evidence
    measured = serving.evaluate(batch.local_features[batch.local_valid])
    complete = iter(zip(measured["alpha"], measured["energy"], strict=True))
    rows = []
    for identifier, score, valid in zip(batch.ids, scores, batch.local_valid, strict=True):
        weights, energies = next(complete) if valid else (None, None)
        rows.append({"id": identifier, "title": identifier, "note": "", "edited_fields": [],
                     "score": float(score), "spectral_peak": float(energies.max()) if valid else 0.0,
                     "weights": weights.tolist() if valid else None,
                     "energies": energies.tolist() if valid else None})
    cuts = [] if calibration is None else sorted(calibration.cuts.values(), key=lambda cut: cut.eta)
    counts = model.metadata["role_counts"]
    return {"dataset": "custom", "layout": model.layout.layout_id, "training_identity": model.training_identity,
            "score_rule": score_rule, "fields": list(model.layout.fields),
            "examples": rows, "training": {"genuine": counts["N"] + counts["BANK"],
            "forged": counts["F"], "calibration": cuts[0].n if cuts else 0},
            "thresholds": [{"fpr": cut.eta, "threshold": cut.threshold} for cut in cuts if cut.available]}
