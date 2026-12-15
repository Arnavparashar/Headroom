// The format table and the embedding note come from the engine the calculator uses.
import { formatsInfo } from "/engine/index.js";

(async () => {
  try {
    const formats = formatsInfo();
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
