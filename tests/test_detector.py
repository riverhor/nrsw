import json
from dataclasses import replace

import numpy as np
import pytest

import nrsw
from nrsw.cli import main
from nrsw.field_classifiers import FieldClassifierModel
from nrsw.reporting import trace
from _fixtures import example_data


def test_calibrated_scores_survive_save_load(tmp_path):
    training, genuine, evaluation = example_data()
    model = nrsw.fit(training)
    assert isinstance(model, FieldClassifierModel)
    assert all(head is not None for head in model.signed_heads + model.pixel_heads)
    cuts = nrsw.calibrate(model, genuine, ("0.05",))
    model_path = tmp_path/"model"
    assert nrsw.save_model(model, model_path)["schema"] == "nrsw.field-classifier-model.v1"
    restored = nrsw.load_model(model_path)
    result = nrsw.predict(model, evaluation, cuts, "0.05")
    assert result == nrsw.predict(restored, evaluation, cuts, "0.05")
    detail = trace(restored, evaluation, cuts)
    assert detail["training_identity"] == model.training_identity
    assert [row["score"] for row in detail["examples"]] == [row["score"] for row in result["rows"]]
    assert all(row["flagged"] == (row["score"] > result["threshold"]["threshold"]) for row in result["rows"])
    assert {row["id"] for row in detail["examples"] if row["weights"] is None} == {"missing-fields"}
    np.testing.assert_allclose([sum(row["weights"]) for row in detail["examples"] if row["weights"]], 1.)


def test_archived_document_only_state_and_missing_pixels(tmp_path):
    (tmp_path/"COMPLETION.json").write_text(json.dumps({"schema":"nrsw.joint-model.v1"}), "utf-8")
    with pytest.raises(ValueError,match="document-only checkpoint"):
        nrsw.load_model(tmp_path)
    training = example_data()[0]
    incomplete = replace(training, pixel_features=None, pixel_available=None, field_available=None)
    with pytest.raises(ValueError,match="pixel measurements"):
        nrsw.fit(incomplete)
    with pytest.raises(ValueError,match="document-only"):
        nrsw.fit(training, field_classifiers=False)
    assert nrsw.fit(training, field_classifiers=True).training_identity == nrsw.fit(training).training_identity


def test_cli_feature_workflow(tmp_path):
    path = lambda name: str(tmp_path/name)
    for name, features in zip(("train", "cal", "test"), example_data(), strict=True):
        nrsw.save_feature_dataset(features, path(name+".npz"))
    assert main(["train","--features",path("train.npz"),"--model",path("model"),"--field-classifiers"]) == 0
    assert main(["calibrate","--features",path("cal.npz"),"--model",path("model"),
                 "--fpr","0.05","--output",path("cuts.json")]) == 0
    common=["--features",path("test.npz"),"--model",path("model"),"--calibration",path("cuts.json"),"--fpr","0.05"]
    assert main(["predict",*common,"--trace",path("fields.json"),"--output",path("scores.json")]) == 0
    assert main(["evaluate",*common,"--output",path("rates.json")]) == 0
