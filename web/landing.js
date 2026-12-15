"use strict";

// Old shared links (/?model=...) belong to the calculator.
if (/[?&]model=/.test(location.search)) location.replace(`/calculator/${location.search}${location.hash}`);

// "What's inside": counted from the data files the calculator reads, not written here.
(async () => {
  try {
    const [models, gpus] = await Promise.all([
      fetch("/data/index.json").then((r) => r.json()),
      fetch("/data/gpus.json").then((r) => r.json()),
    ]);
    const orgs = new Set(models.models.map((m) => m.repo_id.split("/")[0]));
    const show = (id, n) => { document.getElementById(id).textContent = n.toLocaleString("en-US"); };
    show("stat-models", models.models.length);
    show("stat-orgs", orgs.size);
    show("stat-gpus", gpus.gpus.length);
    document.getElementById("hero-count").textContent = `${(Math.floor(models.models.length / 100) * 100).toLocaleString("en-US")}+`;
  } catch (error) {
    for (const id of ["stat-models", "stat-orgs", "stat-gpus"]) document.getElementById(id).textContent = "–";
  }
})();

document.getElementById("how-link").addEventListener("click", (event) => {
  event.preventDefault();
  const target = document.getElementById("how");
  target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  history.replaceState(null, "", "#how");
  target.focus({ preventScroll: true });
});
