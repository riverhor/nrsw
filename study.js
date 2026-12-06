"use strict";

(() => {
  const settings = window.NRSW_STUDY.settings;
  const settingSelect = document.getElementById("study-setting");
  const receiverSelect = document.getElementById("study-detector");
  const targetSelect = document.getElementById("study-target");
  const figure = document.getElementById("study-roc");
  const rows = document.getElementById("study-rows");
  const format = new Intl.NumberFormat(locale, {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const names = {receiver: "Detector alone", nrsw: "NRSW score alone", plus_peak: "Detector + spectral peak", plus_nrsw: "Detector + NRSW score"};
  const styles = {receiver: ["#526273", "6 4"], nrsw: ["#735687", "9 3 2 3"], plus_peak: ["#337b87", "2 2"], plus_nrsw: ["#9a482d", "none"]};
  const arms = Object.keys(names);

  function appendSvg(tag, attrs, label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, val);
    if (label !== undefined) el.textContent = label;
    figure.append(el);
    return el;
  }

  function chart(detector, target) {
    figure.replaceChildren();
    appendSvg("title", {id: "study-roc-title"}, detector.label + " — " + t("Receiver operating characteristic"));
    const left = 45, right = 363, top = 12, bottom = 203;
    const x = n => left + (right - left) * n / 100;
    const y = n => bottom - (bottom - top) * n / 100;
    const axisText = {"font-size": 11, fill: "#354a59"};
    for (const tick of [0, 25, 50, 75, 100]) {
      appendSvg("line", {x1: left, x2: right, y1: y(tick), y2: y(tick), stroke: "#d5dfe1"});
      appendSvg("text", {...axisText, x: left - 6, y: y(tick) + 4, "text-anchor": "end"}, tick);
      appendSvg("text", {...axisText, x: x(tick), y: bottom + 16, "text-anchor": "middle"}, tick);
    }
    appendSvg("line", {x1: left, x2: right, y1: bottom, y2: top, stroke: "#abb9be", "stroke-dasharray": "2 4"});
    appendSvg("line", {x1: x(target), x2: x(target), y1: bottom, y2: top, stroke: "#9caaa9"});
    const keys = ["receiver_fnr_pct", "nrsw_alone_fnr_pct", "receiver_peak_fnr_pct", "receiver_full_fnr_pct"];
    arms.forEach((arm, index) => {
      const vertices = detector.roc[arm].vertices;
      const path = vertices.map(([xp, yp], i) => (i ? "L" : "M") + x(xp).toFixed(2) + " " + y(yp).toFixed(2)).join(" ");
      const [stroke, dash] = styles[arm];
      appendSvg("path", {d: path, stroke, fill: "none", "stroke-width": 2.1, "stroke-dasharray": dash});
      const tpr = 100 - detector.rates[target][keys[index]];
      appendSvg("circle", {cx: x(target), cy: y(tpr), r: 3.2, stroke, fill: "white", "stroke-width": 1.7});
    });
    appendSvg("text", {...axisText, x: (left + right) / 2, y: 238, "text-anchor": "middle"}, t("False-positive rate (%)"));
    appendSvg("text", {...axisText, transform: "translate(12 110) rotate(-90)", "text-anchor": "middle"}, t("True-positive rate (%)"));
  }

  function render() {
    const setting = settings[Number(settingSelect.value)];
    const detector = setting.detectors[receiverSelect.value];
    const target = targetSelect.value;
    const current = detector.rates[target];
    const keys = ["receiver_fnr_pct", "nrsw_alone_fnr_pct", "receiver_peak_fnr_pct", "receiver_full_fnr_pct"];
    rows.replaceChildren();
    arms.forEach((arm, index) => {
      const tr = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      const swatch = document.createElement("i");
      swatch.style.borderColor = styles[arm][0];
      swatch.style.borderTopStyle = ["dashed", "dashed", "dotted", "solid"][index];
      name.append(swatch, t(names[arm]));
      tr.append(name);
      const prefix = arm === "plus_peak" ? "peak" : "nrsw";
      const delta = index < 2 ? "—" : format.format(current[prefix + "_reduction_pp"]) + " [" +
        format.format(current[prefix + "_low95_pp"]) + ", " + format.format(current[prefix + "_high95_pp"]) + "]";
      for (const val of [format.format(current[keys[index]]) + "%", delta, format.format(detector.roc[arm].auroc)]) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.append(td);
      }
      rows.append(tr);
    });
    document.getElementById("study-better").textContent = t("Reduction versus the better of the two single scores (R or S): {delta} pp [95% simultaneous interval {low}, {high}].")
      .replace("{delta}", format.format(current.better_reduction_pp))
      .replace("{low}", format.format(current.better_low95_pp))
      .replace("{high}", format.format(current.better_high95_pp));
    chart(detector, Number(target));
    const all = settings.flatMap(s => Object.values(s.detectors).map(d => d.rates[target]));
    const counts = ["peak_reduction_pp", "nrsw_reduction_pp"].map(k => all.filter(r => r[k] > 0).length);
    const condition = t("{images} held-out views · {fits} fits · 15 tagged forgeries per fit")
      .replace("{images}", setting.test_images.toLocaleString(locale)).replace("{fits}", setting.fits);
    document.getElementById("study-condition").textContent = condition;
    document.getElementById("study-summary").textContent = t("At {fpr}% ROC FPR, estimated miss rates fell in {peak} of {total} pairs with the peak and {score} of {total} with the NRSW score.")
      .replace("{fpr}", target).replace("{peak}", counts[0]).replace("{score}", counts[1]).replaceAll("{total}", all.length);
    document.getElementById("study-resolution").hidden = target !== "1" || !setting.id.startsWith("crossverify");
  }

  function receivers() {
    const setting = settings[Number(settingSelect.value)];
    const old = receiverSelect.value || "DINOv2";
    receiverSelect.replaceChildren();
    for (const [id, data] of Object.entries(setting.detectors)) {
      receiverSelect.add(new Option(t(data.label), id));
    }
    receiverSelect.value = Object.hasOwn(setting.detectors, old) ? old : Object.keys(setting.detectors)[0];
    render();
  }
  settings.forEach((s, i) => settingSelect.add(new Option(t(s.label), String(i))));
  settingSelect.addEventListener("change", receivers);
  receiverSelect.addEventListener("change", render);
  targetSelect.addEventListener("change", render);
  receivers();
})();
