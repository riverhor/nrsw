import numpy as np
from nrsw import FeatureDataset
from dataclasses import replace

FIELDS = ("name", "number", "valid_until")
SAMPLE_NAMES = {
    "genuine": ("Unaltered card", "All three fields come from the same synthetic reference layout.", None),
    "number-edit": ("Edited card number", "The number descriptor was altered in this example.", "number"),
    "date-edit": ("Edited expiry date", "The expiry descriptor was altered in this example.", "valid_until"),
    "name-edit": ("Edited name", "The name descriptor was altered in this example.", "name"),
    "missing-fields": ("Fields unavailable", "Only the global descriptors are available for this card.", None),
}


def _descriptors(rng, edits):
    n = len(edits)
    layout = np.linspace(-0.6, 0.6, 18).reshape(1, 3, 6)
    common = rng.normal(0, 0.18, (n, 1, 6))
    fields = layout + common + rng.normal(0, 0.13, (n, 3, 6))
    for row, field in enumerate(edits):
        if field >= 0:
            fields[row, field, 0] += rng.normal(1.7, 0.28)
            fields[row, field, 1] -= rng.normal(1.15, 0.19)
    sd = rng.normal(0, 0.28, (n, 4))
    mobile = common[:, 0] + rng.normal(0, 0.14, (n, 6))
    return sd, fields, mobile


def _packet(rng, ids, roles, edits, *, missing=None):
    sd, fields, mobile = _descriptors(rng, edits)
    valid = np.array([identifier != missing for identifier in ids], dtype=bool)
    fields[~valid] = np.nan
    tags = np.zeros((len(ids), len(FIELDS)), dtype=bool)
    for i, role in enumerate(roles):
        if role == "support":
            tags[i, edits[i]] = True
    metadata = {"layout_id": "specimen-card", "field_order": list(FIELDS),
                "extractor": {"name": "nrsw synthetic descriptors", "version": 1}}
    return FeatureDataset(sd, fields, mobile, valid, (np.asarray(edits) >= 0).astype(int),
                          np.asarray(roles), np.asarray(ids), np.asarray(ids), tags, metadata)


def example_data():
    rng = np.random.default_rng(146)
    roles = ["anchor"] * 24 + ["bank"] * 72 + ["support"] * 15
    training = _packet(rng, [f"train-{i:03d}" for i in range(len(roles))], roles,
                       [-1] * 96 + [i % 3 for i in range(15)])
    calibration = _packet(rng, [f"cal-{i:03d}" for i in range(320)], ["calibration"] * 320, [-1] * 320)
    ids = list(SAMPLE_NAMES) + [f"test-{i:03d}" for i in range(160)]
    edits = [-1, 1, 2, 0, -1] + [-1] * 80 + [i % 3 for i in range(80)]
    test = _packet(rng, ids, ["evaluation"] * len(ids), edits, missing="missing-fields")
    datasets = []
    for data in [training, calibration, test]:
        available = np.tile(data.local_valid[:, None], (1, len(FIELDS)))
        pixels = rng.uniform(.01, .08, (*available.shape, 7))
        pixels[~available] = 0
        pixels[data.candidate_mask] += .2
        datasets.append(replace(data, pixel_features=pixels, pixel_available=available,
                                field_available=available.copy()))
    return datasets


