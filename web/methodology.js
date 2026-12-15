"use strict";

// The format table and the embedding note come from the same API the calculator uses.
(async () => {
  try {
    const formats = await fetch("/api/formats").then((r) => r.json());
    const label = { exact: "exact", approximate: "approximate", upper_bound: "upper bound", lower_estimate: "lower estimate" };
    const rows = formats.formats.map((f) => {
      const tr = document.createElement("tr");
      for (const text of [f.label, String(Math.round(f.bpw * 10000) / 10000), label[f.exactness] || f.exactness]) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.append(td);
      }
      return tr;
    });
    document.getElementById("format-table").replaceChildren(...rows);
    document.getElementById("embedding-note").textContent = formats.embedding_note;
  } catch (error) { /* the table stays empty; the rest of the page is static */ }
})();
