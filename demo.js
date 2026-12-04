"use strict";

const byId = (id) => document.getElementById(id);
const sourceSelect = byId("source-select");
const documentSelect = byId("example-select");
const thresholdSelect = byId("threshold-select");
const scoreRuleSelect = byId("score-rule-select");
const traceFile = byId("trace-file");
const restoreButton = byId("restore");
const randomSampleButton = byId("upload-random");
const randomGenuineButton = byId("upload-random-genuine");
const randomForgedButton = byId("upload-random-forged");
const randomMatchingButton = byId("upload-random-matching");
const sampleField = byId("sample-field");
const sampleTechnique = byId("sample-technique");
const uploadForm = byId("upload-form");
const uploadFile = byId("upload-file");
const uploadSubmit = byId("upload-submit");
const numberFormat = new Intl.NumberFormat(locale, { maximumSignificantDigits: 8 });
const integerFormat = new Intl.NumberFormat(locale);
const percentFormat = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 4 });
const weightFormat = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 2 });
const evaluationRateFormat = new Intl.NumberFormat(locale, { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });

const fieldLabels = { name: "Name", number: "Permit number", valid_until: "Valid until" };
const referenceValues = { name: "Avery Rowan", number: "NB 094 381", valid_until: "18 NOV 2028" };
const editedValues = { name: "Avery Robin", number: "NB 094 881", valid_until: "18 NOV 2030" };
const sourceNames = { specimen: "Document images", synthetic: "Simulated features", custom: "Local model" };
const completeModelSchema = "nrsw.field-classifier-model.v2";
const editTechniques = {
  fraud_crop_and_replace: "Crop and replace",
  fraud_inpaint_and_rewrite: "Inpaint and rewrite"
};
const evaluationMethods = {
  nrsw: "NRSW",
  diagonal: "Diagonal (same field labels)",
  genuine: "Genuine-only evidence",
  concat: "Field concatenation",
  global: "Whole-image features only"
};
const slovakLayouts = new Set(["idspace-svk"]);
const builtIn = new Map();
const drawnSamples = new Set();
const drawnMatchingSamples = new Set();

let defaultSource;
let trace;
let previewUrl;
let pendingUpload;
let lastRandomSample;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function fieldLabel(field) {
  if (trace.dataset === "synthetic" && Object.hasOwn(fieldLabels, field)) return t(fieldLabels[field]);
  if (locale === "zh-CN" && trace.field_labels_zh && Object.hasOwn(trace.field_labels_zh, field)) return trace.field_labels_zh[field];
  if (trace.field_labels && Object.hasOwn(trace.field_labels, field)) return trace.field_labels[field];
  const specimen = builtIn.get("specimen");
  if (specimen && slovakLayouts.has(trace.layout)) {
    const label = (locale === "zh-CN" ? specimen.field_labels_zh : specimen.field_labels)?.[field];
    if (label) return label;
  }
  return field.replaceAll("_", " ");
}

function localized(item, name) {
  const translated = item[`${name}_zh`];
  if (locale === "zh-CN" && typeof translated === "string" && translated.trim()) return translated;
  const value = item[name];
  return typeof value === "string" && value.trim() ? t(value) : undefined;
}

function option(value, label) {
  const node = element("option", label);
  node.value = value;
  return node;
}

function verify(condition, message) {
  if (!condition) throw new Error(t(message));
}

function validateThresholds(thresholds) {
  verify(Array.isArray(thresholds), "The prediction file is missing its list of thresholds.");
  const budgets = new Set();
  for (const cut of thresholds) {
    verify(cut && Number.isFinite(cut.fpr) && cut.fpr > 0 && cut.fpr < 1 && !budgets.has(cut.fpr), "Each threshold needs a different target false-positive rate between 0 and 1.");
    verify(cut.threshold === null || Number.isFinite(cut.threshold), "Each threshold must be a finite score or null.");
    budgets.add(cut.fpr);
  }
}

function validate(data) {
  verify(data && typeof data === "object", "Open a prediction file exported by NRSW.");
  verify(Object.hasOwn(sourceNames, data.dataset), "The prediction file has an unknown data source.");
  verify(
    Array.isArray(data.fields) && data.fields.length > 0 &&
      data.fields.every((name) => typeof name === "string" && name.trim()) &&
      new Set(data.fields).size === data.fields.length,
    "Field names in the prediction file must be unique."
  );
  for (const labels of [data.field_labels, data.field_labels_zh]) {
    if (labels === undefined) continue;
    verify(
      labels && typeof labels === "object" &&
      Object.entries(labels).every(([field, label]) => data.fields.includes(field) && typeof label === "string" && label.trim()),
      "A field label must belong to this layout."
    );
  }
  verify(Array.isArray(data.examples) && data.examples.length > 0, "The file contains no document predictions.");
  const ids = new Set();
  for (const sample of data.examples) {
    verify(sample && typeof sample.id === "string" && sample.id.trim() && !ids.has(sample.id), "Each prediction needs a unique document ID.");
    ids.add(sample.id);
    verify(Number.isFinite(sample.score), "Each prediction needs a finite score.");
    for (const key of ["weights", "energies"]) {
      const values = sample[key];
      if (values === null) continue;
      verify(Array.isArray(values) && values.length === data.fields.length, "Each field needs one weight and one energy value.");
      verify(
        values.every((value) => value === null ||
          (Number.isFinite(value) && value >= 0 && (key !== "weights" || value <= 1 + 1e-9))),
        "Weights must be between 0 and 1, and energies must be nonnegative. Use null for a missing field."
      );
    }
    verify(
      sample.edited_fields === undefined ||
        (Array.isArray(sample.edited_fields) && sample.edited_fields.every((field) => data.fields.includes(field))),
      "An edited field named in the file does not belong to this layout."
    );
    if (data.dataset === "specimen") {
      verify(
        typeof sample.image === "string" && /^\.\/specimens\/[\w-]+\.(?:png|jpe?g|webp)$/i.test(sample.image) &&
        ["genuine", "forged"].includes(sample.label),
        "Each document needs a bundled image and a dataset label."
      );
    }
    if (sample.boxes !== undefined) {
      verify(
        sample.boxes && typeof sample.boxes === "object" &&
        Object.entries(sample.boxes).every(([field, box]) =>
          data.fields.includes(field) && Array.isArray(box) && box.length === 4 &&
          box.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) &&
          box[0] < box[2] && box[1] < box[3]),
        "Each field outline must lie inside its document image."
      );
    }
  }
  validateThresholds(data.thresholds);
  verify(data.score_rule === undefined || ["mean", "maximum"].includes(data.score_rule), "Unknown branch scoring rule.");
  if (data.score_variants !== undefined) {
    verify(data.score_rule !== "maximum", "A trace with two scoring rules must use the mean as its base score.");
    const alternative = data.score_variants?.maximum;
    verify(alternative && Array.isArray(alternative.scores) &&
      alternative.scores.length === data.examples.length && alternative.scores.every(Number.isFinite),
      "The maximum rule needs one score per document.");
    validateThresholds(alternative.thresholds);
    verify(alternative.thresholds.length === data.thresholds.length &&
      alternative.thresholds.every((cut, index) => cut.fpr === data.thresholds[index].fpr),
      "The scoring rules must report the same false-positive rate targets.");
  }
  return data;
}

function hasTrainingIdentity(data) {
  return typeof data?.training_identity === "string" && /^[0-9a-f]{64}$/.test(data.training_identity);
}

function validateImportedPrediction(data) {
  const current = data?.model_schema === completeModelSchema;
  verify(hasTrainingIdentity(data) &&
    ((data.dataset === "specimen" && current) ||
      (data.dataset === "custom" && (current || data.model_schema === undefined))),
    "Open a prediction file exported by NRSW 0.5 or later.");
  return validate(data);
}

function showStatus(message, isError = false) {
  const status = byId("status");
  status.hidden = !message;
  status.textContent = t(message);
  status.classList.toggle("error", isError);
}

function titleOf(sample) {
  return localized(sample, "title") ?? sample.id;
}

function currentSample() {
  return trace.examples[Number(documentSelect.value)];
}

function currentCut() {
  return thresholdSelect.value === "" ? undefined : activeScores(trace).thresholds[Number(thresholdSelect.value)];
}

function activeScores(data) {
  return scoreRuleSelect.value === "maximum" ? (data.score_variants?.maximum ?? data) : data;
}

function showThresholds(fpr) {
  const { thresholds } = activeScores(trace);
  thresholdSelect.replaceChildren(...thresholds.map((cut, i) => {
    const suffix = cut.threshold === null ? t(" (unavailable)") : "";
    return option(i, percentFormat.format(cut.fpr) + suffix);
  }));
  thresholdSelect.disabled = thresholds.length === 0;
  if (thresholdSelect.disabled) thresholdSelect.append(option("", t("Score only")));
  const saved = thresholds.findIndex((cut) => cut.fpr === fpr);
  const primary = thresholds.findIndex((cut) => cut.fpr === 0.01 && cut.threshold !== null);
  const available = thresholds.findIndex((cut) => cut.threshold !== null);
  const preferred = [saved, primary, available].find((index) => index >= 0);
  if (preferred !== undefined) thresholdSelect.value = preferred;
}

function showFitSummary() {
  const fields = [
    ["genuine", "genuine-count"],
    ["forged", "forged-count"],
    ["calibration", "calibration-count"]
  ];
  let hasCount = false;
  for (const [field, id] of fields) {
    const count = trace.training?.[field];
    const known = Number.isInteger(count) && count >= 0;
    byId(id).textContent = known ? integerFormat.format(count) : "—";
    hasCount ||= known;
  }
  byId("fit-summary").hidden = !hasCount;
}

function specimenOptions(data) {
  const groups = { genuine: element("optgroup"), forged: element("optgroup") };
  groups.genuine.label = t("Unaltered");
  groups.forged.label = t("Altered");
  const titles = data.examples.map(titleOf);
  const counts = new Map();
  for (const title of titles) counts.set(title, (counts.get(title) ?? 0) + 1);
  data.examples.forEach((sample, i) => {
    const title = titles[i];
    const pairNumber = typeof sample.pair_id === "string" ? sample.pair_id.match(/^card-(\d+)$/)?.[1] : undefined;
    const label = sample.label === "forged" && counts.get(title) > 1 && pairNumber ?
      t("{title} · card {number}").replace("{title}", title).replace("{number}", pairNumber) : title;
    groups[sample.label].append(option(i, label));
  });
  return Object.values(groups).filter((group) => group.children.length);
}

function useTrace(data, imported = false, imageUrl) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = imageUrl;
  trace = data;
  restoreButton.hidden = !(defaultSource && imported);
  byId("source-control").hidden = imported || builtIn.size < 2;
  if (!imported) sourceSelect.value = data.dataset;
  byId("source-label").textContent = t(imageUrl ? "Uploaded document" : imported ? "Opened prediction file" : sourceNames[data.dataset]);
  byId("dataset-scope").textContent = t(imageUrl ? "NRSW measured this image. Select a target false-positive rate to see its decision." : {
    specimen: "Choose a document image to inspect its saved NRSW prediction.",
    synthetic: "These predictions use simulated features. The illustrations show the fields they represent.",
    custom: "These scores come from a locally trained detector."
  }[data.dataset]);
  documentSelect.replaceChildren(...(data.dataset === "specimen" ? specimenOptions(data) :
    data.examples.map((sample, i) => option(i, titleOf(sample)))));
  const savedSample = data.examples.findIndex((sample) => sample.id === data.selected_id);
  const firstEdit = data.examples.findIndex((sample) => data.dataset === "synthetic" ? sample.id === "number-edit" : sample.label === "forged");
  documentSelect.value = [savedSample, firstEdit, 0].find((index) => index >= 0);
  byId("score-rule-control").hidden = !data.score_variants;
  if (!data.score_variants) scoreRuleSelect.value = "mean";
  if (data.selected_score_rule === "maximum" && data.score_variants) scoreRuleSelect.value = "maximum";
  showThresholds(data.selected_fpr);
  const specimen = builtIn.get("specimen");
  if (specimen) renderEvaluation(activeScores(specimen));
  showFitSummary();
  showStatus("");
  byId("inspector").hidden = false;
  showDocument();
}

function permit(card, sample) {
  const heading = element("div", undefined, "permit-heading");
  const seal = element("span", "N", "permit-seal");
  seal.setAttribute("aria-hidden", "true");
  const title = element("span", "Northbank Archive", "permit-title");
  title.append(element("small", t("Reader permit · Fictional")));
  heading.append(seal, title);
  const portrait = element("div", undefined, "permit-photo");
  portrait.setAttribute("aria-hidden", "true");
  const fields = element("dl", undefined, "permit-fields");
  trace.fields.forEach((field, i) => {
    const edited = sample?.edited_fields?.includes(field);
    const missing = Boolean(sample && sample.energies?.[i] == null && sample.weights?.[i] == null);
    const values = edited ? editedValues : referenceValues;
    const text = Object.hasOwn(values, field) ? values[field] : t("Example value");
    const item = element("div", undefined, "permit-field");
    item.dataset.field = field;
    item.classList.toggle("edited", Boolean(edited));
    item.classList.toggle("missing", missing);
    item.append(element("dt", fieldLabel(field)), element("dd", missing ? t("Unavailable") : text));
    fields.append(item);
  });
  card.replaceChildren(heading, portrait, fields);
}

function selectField(field) {
  for (const item of document.querySelectorAll(".permit-field")) {
    item.classList.toggle("active", item.dataset.field === field);
  }
  for (const box of byId("specimen-documents").querySelectorAll(".field-box")) {
    box.hidden = box.dataset.field !== field;
  }
  for (const row of byId("field-rows").rows) {
    const active = row.dataset.field === field;
    row.classList.toggle("selected", active);
    row.querySelector("button")?.setAttribute("aria-pressed", String(active));
  }
}

function fieldRow(field, weight, energy, interactive) {
  const row = element("tr");
  row.dataset.field = field;
  const heading = element("th");
  heading.scope = "row";
  if (interactive) {
    const button = element("button", fieldLabel(field), "field-button");
    button.type = "button";
    button.addEventListener("click", () => selectField(field));
    heading.append(button);
  } else {
    heading.textContent = fieldLabel(field);
  }
  const weightCell = element("td");
  if (weight === null) {
    weightCell.append(element("span", t("Unavailable")));
  } else {
    const value = element("div", undefined, "weight-cell");
    const track = element("span", undefined, "weight-track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("span");
    fill.style.width = String(Math.min(weight * 100, 100)) + "%";
    track.append(fill);
    value.append(track, element("span", weightFormat.format(weight), "num"));
    weightCell.append(value);
  }
  const energyCell = element("td", energy === null ? "—" : numberFormat.format(energy), "num");
  row.append(heading, weightCell, energyCell);
  return row;
}

function specimenImage(sample, caption, companionIndex) {
  const frame = element("div", undefined, "specimen-frame");
  const image = element("img");
  image.src = sample.image;
  image.alt = titleOf(sample);
  image.addEventListener("error", () => {
    frame.replaceChildren(element("p", t("Document image unavailable."), "image-message"));
  });
  frame.append(image);
  for (const [field, [x0, y0, x1, y1]] of Object.entries(sample.boxes ?? {})) {
    const box = element("span", undefined, "field-box");
    box.hidden = true;
    box.dataset.field = field;
    box.setAttribute("aria-hidden", "true");
    Object.assign(box.style, {
      left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`
    });
    frame.append(box);
  }
  const figure = element("figure");
  const label = element("figcaption", t(caption));
  if (companionIndex >= 0) {
    const inspect = element("button", t("Inspect"), "quiet-button");
    inspect.type = "button";
    inspect.setAttribute("aria-label", t("Inspect {document}").replace("{document}", titleOf(sample)));
    inspect.addEventListener("click", () => {
      documentSelect.value = companionIndex;
      showDocument();
      documentSelect.focus();
    });
    label.append(inspect);
  }
  figure.append(frame, label);
  return figure;
}

function httpsLink(label, url) {
  try {
    const linkUrl = new URL(url);
    if (linkUrl.protocol === "https:") {
      const link = element("a", label);
      link.href = linkUrl.href;
      return link;
    }
  } catch {}
  return document.createTextNode(label);
}

function showSpecimen(sample) {
  const images = byId("specimen-documents");
  images.replaceChildren(specimenImage(sample, "Scored document"));
  const match = sample.pair_id === undefined ? -1 : trace.examples.findIndex((item) =>
    item.pair_id === sample.pair_id && item.label !== sample.label);
  images.classList.toggle("paired", match >= 0 && sample.label === "forged");
  if (match >= 0) {
    const counterpart = trace.examples[match];
    if (sample.label === "genuine") {
      const comparison = element("details", undefined, "sample-comparison");
      const summary = element("summary", t("Compare with the altered version"));
      comparison.append(summary, specimenImage(counterpart, "Matching altered image", match));
      images.append(comparison);
    } else {
      images.append(specimenImage(counterpart, "Matching unaltered image", match));
    }
  }

  const facts = byId("specimen-facts");
  facts.hidden = !sample.edited_fields?.length;
  facts.replaceChildren();
  if (sample.edited_fields?.length) {
    facts.append(element("dt", t("Annotated edit")), element("dd", sample.edited_fields.map(fieldLabel).join(locale === "zh-CN" ? "、" : ", ")));
  }
  byId("sample-label-value").textContent = t(sample.label === "genuine" ? "Unaltered" : "Altered");
  const specimenNote = byId("specimen-note");
  specimenNote.textContent = localized(sample, "note") ?? "";
  specimenNote.hidden = !specimenNote.textContent;

  const credit = byId("document-credit");
  const source = trace.source;
  credit.hidden = !source || typeof source.name !== "string";
  if (!credit.hidden) {
    credit.replaceChildren(httpsLink(source.name, source.url));
    if (typeof source.license === "string") credit.append(" · ", httpsLink(source.license, source.license_url));
  }
}

function showDocument() {
  const sample = currentSample();
  const synthetic = trace.dataset === "synthetic";
  const specimen = trace.dataset === "specimen";
  const hasImage = specimen || previewUrl;
  const label = byId("image-scope");
  label.hidden = !synthetic && !hasImage;
  const layoutName = slovakLayouts.has(trace.layout) ? "Slovak identity-card layout" : "Source images";
  label.textContent = synthetic ? t("Illustrations") : localized(trace, "layout_name") ?? t(layoutName);
  byId("illustrations").hidden = !synthetic;
  byId("specimen-documents").hidden = !hasImage;
  if (!hasImage) byId("specimen-documents").replaceChildren();
  byId("sample-label").hidden = !specimen;
  byId("specimen-facts").hidden = true;
  byId("specimen-note").hidden = true;
  byId("custom-document").hidden = synthetic || hasImage;
  byId("document-credit").hidden = true;
  if (synthetic) {
    const reference = byId("reference-card");
    const candidate = byId("candidate-card");
    reference.setAttribute("aria-label", t("Fictional reference card"));
    candidate.setAttribute("aria-label", t("Fictional example card"));
    permit(reference);
    permit(candidate, sample);
    byId("candidate-caption").textContent = titleOf(sample);
  } else if (specimen) {
    showSpecimen(sample);
  } else if (previewUrl) {
    const images = byId("specimen-documents");
    images.classList.remove("paired");
    images.replaceChildren(specimenImage({ ...sample, image: previewUrl }, "Uploaded document"));
  } else {
    const title = element("strong", titleOf(sample));
    byId("custom-document").replaceChildren(title);
    if (titleOf(sample) !== sample.id) {
      byId("custom-document").append(element("span", sample.id, "muted"));
    }
    if (typeof trace.layout === "string" && trace.layout) {
      byId("custom-document").append(element("span", t("Registered layout {layout}").replace("{layout}", trace.layout), "muted"));
    }
  }

  const note = byId("example-note");
  note.textContent = (specimen ? localized(trace, "note") : localized(sample, "note")) ?? "";
  note.hidden = !note.textContent;
  const outlined = new Set(Object.keys(sample.boxes ?? {}));
  const interactive = (field) => synthetic || Boolean(hasImage && outlined.has(field));
  byId("evidence-help").textContent = t("Energy and weight describe each field in the document classifier. The final score also considers the available field classifiers.") +
    (synthetic || (hasImage && outlined.size) ? ` ${t("Select an underlined field to see where it was measured.")}` : "");
  const weights = sample.weights ?? trace.fields.map(() => null);
  byId("field-rows").replaceChildren(...trace.fields.map((field, i) => fieldRow(field, weights[i], sample.energies?.[i] ?? null, interactive(field))));
  const largestWeight = weights.reduce((best, weight, i) => interactive(trace.fields[i]) && (weight ?? -1) > (weights[best] ?? -1) ? i : best, -1);
  const firstEdited = synthetic ? sample.edited_fields?.[0] : undefined;
  selectField(firstEdited ?? trace.fields[largestWeight]);
  showDecision();
}

function showDecision() {
  const sample = currentSample();
  const score = activeScores(trace).scores?.[Number(documentSelect.value)] ?? sample.score;
  const cut = currentCut();
  const threshold = cut?.threshold;
  const hasCut = Number.isFinite(threshold);
  const review = hasCut && score > threshold;
  const decision = byId("decision-value");
  decision.textContent = t(hasCut ? (review ? "Flagged for review" : "Not flagged") : "Score only");
  decision.closest(".decision").classList.toggle("review", review);
  const measured = sample.energies?.length === trace.fields.length && sample.energies.every(Number.isFinite);
  const peak = measured ? Math.max(...sample.energies) : 0;
  const peakFields = measured ? trace.fields.filter((_, i) => sample.energies[i] === peak) : [];
  byId("peak-value").textContent = numberFormat.format(peak);
  byId("peak-field").textContent = peakFields.length ? peakFields.map(fieldLabel).join(", ") : t("Unavailable");
  const rule = trace.score_variants ? scoreRuleSelect.value : (trace.score_rule ?? "mean");
  byId("score-rule-name").textContent = t(rule === "maximum" ? "Maximum control score" : "NRSW score");
  byId("score-value").textContent = numberFormat.format(score);
  byId("threshold-value").textContent = hasCut ? numberFormat.format(threshold) : t("Unavailable");
}

function showRandomSample(label, subset) {
  const specimen = builtIn.get("specimen");
  if (!specimen) return;
  const previous = trace === specimen ? currentSample() : lastRandomSample;
  const otherLabel = previous && (previous.label === "genuine" ? "forged" : "genuine");
  const matches = specimen.examples.filter((sample) => sample.label === (label ?? otherLabel));
  const pool = subset ?? (matches.length ? matches : specimen.examples);
  if (!pool.length) return;
  if (pendingUpload) cancelUpload();
  const different = pool.filter((sample) => sample !== previous);
  const eligible = different.length ? different : pool;
  const drawn = subset ? drawnMatchingSamples : drawnSamples;
  let choices = eligible.filter((sample) => !drawn.has(sample));
  if (!choices.length) {
    for (const sample of pool) drawn.delete(sample);
    choices = eligible;
  }
  const sample = choices[Math.floor(Math.random() * choices.length)];
  drawn.add(sample);
  lastRandomSample = sample;
  showGallerySample(specimen, sample, trace && currentCut()?.fpr);
}

function showGallerySample(specimen, sample, fpr) {
  if (trace !== specimen) useTrace(specimen);
  const cut = specimen.thresholds.findIndex((entry) => entry.fpr === fpr);
  if (cut >= 0) thresholdSelect.value = cut;
  documentSelect.value = specimen.examples.indexOf(sample);
  byId("source-label").textContent = t("Saved sample prediction");
  showDocument();
  byId("demo-title").focus();
}

byId("figure-example").addEventListener("click", () => {
  const specimen = builtIn.get("specimen");
  const sample = specimen?.examples.find(row => row.id === "card-2-forged");
  if (!sample) return;
  if (pendingUpload) cancelUpload();
  showGallerySample(specimen, sample, 0.01);
  scoreRuleSelect.value = "mean";
  scoreRuleSelect.dispatchEvent(new Event("change"));
});

function matchingAlteredSamples() {
  const specimen = builtIn.get("specimen");
  return specimen.examples.filter((sample) => sample.label === "forged" &&
    (!sampleField.value || sample.edited_fields?.includes(sampleField.value)) &&
    (!sampleTechnique.value || sample.formation === sampleTechnique.value));
}

function updateSampleMatches() {
  const count = matchingAlteredSamples().length;
  randomMatchingButton.disabled = count === 0;
  byId("sample-matches").textContent = count === 0 ? t("No samples match both filters.") :
    t("Matching samples: {count}").replace("{count}", integerFormat.format(count));
}

function setupAlteredSampleFilters(specimen) {
  const altered = specimen.examples.filter((sample) => sample.label === "forged");
  const fields = new Set(altered.flatMap((sample) => sample.edited_fields ?? []));
  const techniques = new Set(altered.map((sample) => sample.formation));
  if (!fields.size && ![...techniques].some((key) => Object.hasOwn(editTechniques, key))) return;
  const labels = locale === "zh-CN" ? specimen.field_labels_zh : specimen.field_labels;
  sampleField.replaceChildren(option("", t("Any field")), ...specimen.fields.filter((field) => fields.has(field))
    .map((field) => option(field, labels?.[field] ?? field.replaceAll("_", " "))));
  sampleTechnique.replaceChildren(option("", t("Any technique")), ...Object.entries(editTechniques)
    .filter(([key]) => techniques.has(key)).map(([key, label]) => option(key, t(label))));
  updateSampleMatches();
  byId("sample-filters").hidden = false;
}

function renderEvaluation(specimen) {
  const data = specimen.evaluation;
  const targets = specimen.thresholds.map((cut) => cut.fpr).sort((a, b) => a - b);
  const positiveInteger = (value) => Number.isSafeInteger(value) && value > 0;
  const probability = (value) => Number.isFinite(value) && value >= 0 && value <= 1;
  if (!data || ![data.genuine, data.forged, data.groups].every(positiveInteger) ||
      data.groups > data.genuine + data.forged || !targets.length || !Array.isArray(data.methods)) return;
  const methods = new Map();
  for (const method of data.methods) {
    if (!method || !Object.hasOwn(evaluationMethods, method.id) || methods.has(method.id) ||
        !Array.isArray(method.rates) || method.rates.length !== targets.length) return;
    const rates = new Map();
    for (const rate of method.rates) {
      if (!rate || !targets.includes(rate.target) || rates.has(rate.target) ||
          !probability(rate.fpr) || !probability(rate.fnr)) return;
      rates.set(rate.target, rate);
    }
    methods.set(method.id, rates);
  }
  if (!methods.has("nrsw")) return;

  byId("evaluation-scope").textContent = t("{total} synthetic Slovak identity-card images from IDSpace · {genuine} unaltered · {forged} altered · {groups} source groups")
    .replace("{total}", integerFormat.format(data.genuine + data.forged))
    .replace("{genuine}", integerFormat.format(data.genuine))
    .replace("{forged}", integerFormat.format(data.forged))
    .replace("{groups}", integerFormat.format(data.groups));
  const table = byId("evaluation-rates");
  for (const body of [...table.tBodies]) body.remove();
  for (const target of targets) {
    const group = table.createTBody();
    const targetCell = element("th", percentFormat.format(target), "evaluation-target num");
    targetCell.scope = "rowgroup";
    targetCell.rowSpan = methods.size;
    for (const [id, rates] of methods) {
      const row = group.insertRow();
      const label = id === "nrsw" ? t(evaluationMethods[id]) + " · " + t(scoreRuleSelect.value === "maximum" ? "Maximum" : "Equal-weight average") : t(evaluationMethods[id]);
      const methodCell = element("th", label);
      methodCell.scope = "row";
      if (!row.previousElementSibling) row.append(targetCell);
      const rate = rates.get(target);
      row.classList.toggle("evaluation-nrsw", id === "nrsw");
      row.append(methodCell, element("td", evaluationRateFormat.format(rate.fnr), "num"),
        element("td", evaluationRateFormat.format(rate.fpr), "num"));
    }
  }
  byId("evaluation").hidden = false;
  byId("evaluation-nav").hidden = false;
  byId("evaluation-shortcut").hidden = false;


}

function downloadPrediction() {
  const sample = currentSample();
  const data = { ...trace, examples: [sample], selected_id: sample.id, selected_fpr: currentCut()?.fpr };
  if (trace.score_variants) {
    const maximum = trace.score_variants.maximum;
    data.score_variants = { maximum: { thresholds: maximum.thresholds,
      scores: [maximum.scores[Number(documentSelect.value)]] } };
    data.selected_score_rule = scoreRuleSelect.value;
  }
  const json = JSON.stringify(data, null, 2);
  const file = new Blob([json + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(file);
  const link = element("a");
  link.href = url;
  link.download = "nrsw-prediction.json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function uploadStatus(message, isError = false) {
  const status = byId("upload-status");
  status.textContent = t(message);
  status.hidden = !message;
  status.classList.toggle("error", isError);
}

function isLoopback(host) {
  return ["localhost", "127.0.0.1", "[::1]"].includes(host);
}

function predictionApi() {
  if (location.protocol === "file:") return;
  if (isLoopback(location.hostname)) {
    if (new URLSearchParams(location.search).get("inference") !== "local") return;
    return {base: new URL("/", location.href), gradio: false};
  }
  const settings = document.querySelector('meta[name="nrsw-prediction-api"]');
  const configured = settings.content.trim();
  if (!configured && !isLoopback(location.hostname)) return;
  try {
    const base = new URL(configured || ".", location.href);
    const loopback = base.origin === location.origin && base.protocol === "http:" && isLoopback(base.hostname);
    if ((!loopback && base.protocol !== "https:") || base.username || base.password || base.search || base.hash) return;
    const gradio = settings.dataset.transport === "gradio";
    if (gradio && !base.hostname.endsWith(".hf.space")) return;
    if (!base.pathname.endsWith("/")) base.pathname += "/";
    return { base, gradio };
  } catch {
    return;
  }
}

function updateUploadForm() {
  byId("upload-name").textContent = uploadFile.files[0]?.name ?? t("No image selected");
  uploadSubmit.disabled = !uploadFile.files.length || Boolean(pendingUpload);
  uploadForm.setAttribute("aria-busy", String(Boolean(pendingUpload)));
}

function cancelUpload() {
  pendingUpload?.abort();
  pendingUpload = undefined;
  uploadStatus("");
  updateUploadForm();
}

uploadFile.addEventListener("change", cancelUpload);

const uploadTypes = { "image/jpeg": "JPEG", "image/png": "PNG" };
const uploadRequest = { credentials: "omit", redirect: "error", referrerPolicy: "no-referrer" };
const maxUploadBytes = 8 * 1024 * 1024;
const maxEventStreamBytes = 128 * 1024;
const predictionErrors = {
  invalid_image: "The image could not be read. Choose a clear JPEG or PNG.",
  alignment_failed: "The card could not be aligned. Use a clear, complete image of the supported layout.",
  busy: "The detector is busy. Try again shortly.",
  invalid_fpr: "The selected false-positive rate is unavailable.",
  unavailable: "Live detection is temporarily unavailable.",
  too_large: "The image exceeds the upload limit.",
  unsupported_type: "Choose one of the supported image formats.",
  server_error: "Detection failed. Try again shortly."
};

function predictionError(data, status) {
  if (Object.hasOwn(predictionErrors, data?.error)) return predictionErrors[data.error];
  if (status === 413) return predictionErrors.too_large;
  if (status === 429) return predictionErrors.busy;
  if (status === 502 || status === 503) return predictionErrors.unavailable;
  return predictionErrors.server_error;
}

async function gradioOutput(response) {
  verify(response.body && response.headers.get("Content-Type")?.includes("text/event-stream"), predictionErrors.unavailable);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let remainder = "";
  let received = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.byteLength;
      verify(received <= maxEventStreamBytes, predictionErrors.server_error);
      remainder += decoder.decode(value, { stream: true });
      let separator;
      while ((separator = remainder.match(/\r?\n\r?\n/))) {
        const lines = remainder.slice(0, separator.index).split(/\r?\n/);
        remainder = remainder.slice(separator.index + separator[0].length);
        const event = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
        if (event === "error" || event === "unexpected_error") throw new Error(t(predictionErrors.server_error));
        if (event !== "complete") continue;
        const payload = lines.filter((line) => line.startsWith("data:")).map((line) => line.slice(5).replace(/^ /, "")).join("\n");
        const outputs = JSON.parse(payload);
        verify(Array.isArray(outputs) && outputs.length === 1, predictionErrors.server_error);
        return outputs[0];
      }
    }
    throw new Error(t(predictionErrors.unavailable));
  } finally {
    await reader.cancel().catch(() => {});
  }
}

async function gradioCall(base, endpoint, inputs, signal) {
  const url = new URL(`gradio_api/call/${endpoint}`, base);
  const posted = await fetch(url, { ...uploadRequest, method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: inputs }), signal });
  const result = await posted.json().catch(() => null);
  verify(posted.ok, predictionError(result, posted.status));
  verify(typeof result?.event_id === "string" && /^[a-zA-Z0-9_-]{1,128}$/.test(result.event_id), predictionErrors.server_error);
  const completed = await fetch(`${url.href}/${result.event_id}`, { ...uploadRequest, signal });
  verify(completed.ok, predictionError(null, completed.status));
  return gradioOutput(completed);
}

function base64Image(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error(t(predictionErrors.invalid_image)));
    reader.readAsDataURL(file);
  });
}

async function requestPrediction(api, file, type, fpr, signal) {
  if (api.gradio) {
    const encoded = await base64Image(file);
    signal.throwIfAborted();
    return gradioCall(api.base, "predict", [encoded, type, fpr], signal);
  }
  const url = new URL("api/predict", api.base);
  url.searchParams.set("fpr", fpr);
  const response = await fetch(url, { ...uploadRequest, method: "POST", headers: { "Content-Type": type }, body: file, signal });
  const result = await response.json().catch(() => null);
  verify(response.ok, predictionError(result, response.status));
  return result;
}

async function imageType(file) {
  const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const png = [137, 80, 78, 71, 13, 10, 26, 10];
  if (png.every((byte, i) => bytes[i] === byte)) return "image/png";
  if (bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) return "image/jpeg";
  return "";
}

async function submitImage(api, status) {
  const [file] = uploadFile.files;
  if (!file || pendingUpload) return;
  const controller = new AbortController();
  pendingUpload = controller;
  updateUploadForm();
  uploadStatus("Measuring the image…");
  try {
    verify(file.size <= Math.min(status.max_bytes, maxUploadBytes), predictionErrors.too_large);
    const type = await imageType(file);
    if (pendingUpload !== controller) return;
    verify(status.supported_types.includes(type), predictionErrors.unsupported_type);
    const currentFpr = trace && currentCut()?.fpr;
    const fpr = status.fprs.find((value) => value === currentFpr) ?? status.fprs[0];
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(240000)]);
    const data = await requestPrediction(api, file, type, fpr, signal);
    if (pendingUpload !== controller) return;
    verify(!data?.error, predictionError(data));
    verify(data?.dataset === "custom" && data.layout === status.layout &&
      data.training_identity === status.training_identity && data.examples?.length === 1 &&
      Array.isArray(data.examples[0].weights), "The server did not return a compatible prediction.");
    const prediction = validate(data);
    verify(prediction.thresholds.some((cut) => cut.fpr === fpr && Number.isFinite(cut.threshold)),
      "The server did not return a compatible prediction.");
    useTrace({ ...prediction, selected_fpr: fpr }, true, URL.createObjectURL(file.slice(0, file.size, type)));
    uploadFile.value = "";
    uploadStatus("Detection complete.");
    byId("demo-title").focus();
  } catch (error) {
    if (pendingUpload === controller) {
      const messages = { TypeError: "Could not reach the detection server.", TimeoutError: "The detector took too long to respond.",
        SyntaxError: predictionErrors.server_error };
      uploadStatus(Object.hasOwn(messages, error.name) ? messages[error.name] : error.message, true);
    }
  } finally {
    if (pendingUpload === controller) {
      pendingUpload = undefined;
      updateUploadForm();
    }
  }
}

async function enableUpload() {
  const api = predictionApi();
  if (!api) return;
  const retry = byId("upload-retry");
  const unavailable = byId("upload-unavailable");
  retry.hidden = true;
  try {
    let status;
    if (api.gradio) {
      unavailable.hidden = true;
      uploadStatus("Connecting to the Hugging Face detector…");
      status = await gradioCall(api.base, "status", [], AbortSignal.timeout(45000));
    } else {
      const response = await fetch(new URL("api/status", api.base), { ...uploadRequest, cache: "no-store", signal: AbortSignal.timeout(5000) });
      if (!response.ok) return;
      status = await response.json();
    }
    const types = status?.supported_types;
    const specimen = builtIn.get("specimen");
    verify(specimen && typeof specimen.training_identity === "string" &&
      status?.training_identity === specimen.training_identity && status.layout === specimen.layout &&
      typeof status.layout === "string" && Number.isInteger(status.max_bytes) && status.max_bytes > 0 &&
      Array.isArray(types) && types.length && types.every((type) => Object.hasOwn(uploadTypes, type)) &&
      Array.isArray(status.fprs) && status.fprs.length && status.fprs.every((fpr) => Number.isFinite(fpr) && fpr > 0 && fpr < 1), predictionErrors.unavailable);
    uploadFile.accept = types.join(",");
    const size = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }).format(Math.min(status.max_bytes, maxUploadBytes) / (1024 * 1024));
    byId("upload-size").textContent = t("{formats} · up to {limit} MiB").replace("{formats}", types.map((type) => uploadTypes[type]).join(" / ")).replace("{limit}", size);
    if (!slovakLayouts.has(status.layout)) byId("upload-layout").textContent = t("Registered layout {layout}").replace("{layout}", status.layout);
    const disclosure = byId("upload-remote");
    disclosure.hidden = isLoopback(api.base.hostname);
    if (api.gradio) disclosure.textContent = t("Your image is sent to Hugging Face for processing when you run detection.");
    unavailable.hidden = true;
    uploadForm.hidden = false;
    uploadStatus("");
    uploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      submitImage(api, status);
    });
  } catch {
    if (api.gradio) {
      unavailable.hidden = false;
      retry.hidden = false;
      uploadStatus(predictionErrors.unavailable, true);
    }
  }
}

byId("upload-retry").addEventListener("click", enableUpload);

traceFile.addEventListener("change", async () => {
  const [file] = traceFile.files;
  if (!file) return;
  try {
    verify(file.size <= 10 * 1024 * 1024, "Open a prediction file no larger than 10 MB.");
    useTrace(validateImportedPrediction(JSON.parse(await file.text())), true);
  } catch (error) {
    const message = error instanceof SyntaxError ? "The file is not valid JSON." : error.message;
    showStatus(message, true);
  } finally {
    traceFile.value = "";
  }
});
restoreButton.addEventListener("click", () => useTrace(builtIn.get(defaultSource)));
randomSampleButton.addEventListener("click", () => showRandomSample());
randomGenuineButton.addEventListener("click", () => showRandomSample("genuine"));
randomForgedButton.addEventListener("click", () => showRandomSample("forged"));
randomMatchingButton.addEventListener("click", () => showRandomSample("forged", matchingAlteredSamples()));
sampleField.addEventListener("change", updateSampleMatches);
sampleTechnique.addEventListener("change", updateSampleMatches);
sourceSelect.addEventListener("change", () => useTrace(builtIn.get(sourceSelect.value)));
documentSelect.addEventListener("change", showDocument);
thresholdSelect.addEventListener("change", showDecision);
scoreRuleSelect.addEventListener("change", () => {
  const previousTarget = trace.thresholds[Number(thresholdSelect.value)]?.fpr;
  showThresholds(previousTarget);
  const specimen = builtIn.get("specimen");
  if (specimen) renderEvaluation(activeScores(specimen));
  showDecision();
});
byId("download").addEventListener("click", downloadPrediction);

function loadExamples() {
  const data = window.NRSW_SPECIMENS;
  if (data?.model_schema === completeModelSchema && hasTrainingIdentity(data) && slovakLayouts.has(data.layout)) {
    try {
      const valid = validate(data);
      builtIn.set(valid.dataset, valid);
    } catch {
      showStatus("Could not load examples. Open a prediction file to inspect its results.", true);
    }
  }
  defaultSource = builtIn.has("specimen") ? "specimen" : undefined;
  if (!defaultSource) {
    showStatus("Could not load examples. Open a prediction file to inspect its results.", true);
    return;
  }
  const specimen = builtIn.get("specimen");
  if (specimen) {
    const genuine = specimen.examples.filter((sample) => sample.label === "genuine").length;
    const forged = specimen.examples.length - genuine;
    byId("sample-count").textContent = t("{genuine} unaltered · {forged} altered")
      .replace("{genuine}", integerFormat.format(genuine)).replace("{forged}", integerFormat.format(forged));
    randomGenuineButton.hidden = genuine === 0;
    randomForgedButton.hidden = forged === 0;
    byId("sample-picker").hidden = false;
    setupAlteredSampleFilters(specimen);
  }
  sourceSelect.replaceChildren(...Array.from(builtIn.keys(), (source) => option(source, t(sourceNames[source]))));
  useTrace(builtIn.get(defaultSource));
}

loadExamples();
enableUpload();
