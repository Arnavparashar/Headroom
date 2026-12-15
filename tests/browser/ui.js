// Headless checks of the Headroom site (landing page, calculator, Methodology, About) against a local
// server started by run.py. Needs playwright-core (NODE_PATH) and a Chromium build (CHROMIUM).
const { chromium } = require("playwright-core");
const exe = process.env.CHROMIUM || (process.env.LOCALAPPDATA + "/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-win64/chrome-headless-shell.exe");
const BASE = (process.env.SITE_URL || "http://127.0.0.1:8766").replace(/\/$/, "");   // SITE_URL: check a deployed site instead of the local one
const shots = process.argv[2];
let failures = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failures++; };

(async () => {
  const browser = await chromium.launch({ executablePath: exe });
  const problems = [], outside = [], apiCalls = [], failedFiles = [];
  async function open(query = "", viewport = { width: 1200, height: 900 }, extra = {}, path = "/calculator/") {
    const page = await browser.newPage({ viewport, ...extra });
    page.on("console", (m) => { if (["error", "warning"].includes(m.type())) problems.push(m.text()); });
    page.on("pageerror", (e) => problems.push(String(e)));
    page.on("request", (r) => { if (!r.url().startsWith(BASE) && !r.url().startsWith("data:")) outside.push(r.url()); });
    page.on("request", (r) => { if (new URL(r.url()).pathname.startsWith("/api/")) apiCalls.push(r.url()); });
    page.on("response", (r) => { if (r.status() >= 400 && new URL(r.url()).pathname !== "/favicon.ico") failedFiles.push(`${r.status()} ${r.url()}`); });
    await page.goto(BASE + path + query);
    await settle(page);
    return page;
  }
  async function settle(page) { await page.waitForLoadState("networkidle"); await page.waitForTimeout(450); }
  const text = (page, sel) => page.locator(sel).evaluate((n) => (n.innerText || n.textContent || "").trim() || n.textContent.trim());
  // Every caller expects results, so wait for the three cards: over a real network a model's file can arrive after the page looks idle.
  const totals = async (page) => {
    await page.locator("#totals .total").nth(2).waitFor({ timeout: 15000 }).catch(() => {});
    return (await page.locator("#totals .total").allInnerTexts()).map((t) => t.replace(/\n+/g, " | "));
  };
  const row = (page, name) => page.locator("#fit > tbody > tr").filter({ has: page.locator(`b:text-is("${name}")`) });
  const H100 = "NVIDIA H100 80GB SXM";
  const adv = async (page) => { if (!(await page.locator("#advanced").evaluate((d) => d.open))) await page.click("#advanced > summary"); };
  const pick = async (page, query, repo) => {
    await page.fill("#model-search", query);
    await page.click(`.row[data-repo="${repo}"]`);
    await settle(page);
  };
  const noJunk = async (page, what) => {
    const body = await page.locator("main").innerText();
    const junk = body.match(/\b(NaN|undefined|null|Infinity)\b/);
    check(!junk, `${what}: no NaN/undefined/null text ${junk ? junk[0] : ""}`);
    const blanks = await page.locator("#fit > tbody > tr > td").evaluateAll((cells) => cells.filter((c) => !c.innerText.trim()).length);
    check(blanks === 0, `${what}: no blank table cells (${blanks})`);
  };

  console.log("--- landing page");
  let land = await open("", { width: 1280, height: 800 }, {}, "/");
  check((await land.title()).startsWith("Headroom"), "landing title names the site");
  check((await text(land, "h1")).replace(/\s+/g, " ").trim() === "Will it fit?", "headline: Will it fit?");
  check((await text(land, ".hero-sub")).includes("1,000+ open models") && (await text(land, ".hero-sub")).includes("get the answer"), "subline");
  check(await land.locator("a.btn.primary", { hasText: "Start calculating" }).getAttribute("href") === "/calculator/", "primary button targets the calculator");
  check(await land.locator("#hero-canvas").count() === 1 && (await land.locator("#hero-canvas").boundingBox()).width > 300, "hero canvas is shown");
  const lit = async () => land.locator("#hero-canvas").evaluate((c) => {
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let n = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 0 && d[i] > 200) n++;
    return n;
  });
  check(await lit() > 200, "the scene draws pixels");
  const hudStates = new Set();
  for (let i = 0; i < 20; i++) { hudStates.add(await text(land, "#hud-state")); await land.waitForTimeout(450); }
  check(hudStates.size >= 3, `the scene moves through states (${[...hudStates].join(" / ")})`);
  const stats = await land.evaluate(async () => {
    const m = (await (await fetch("/data/index.json")).json()).models, g = (await (await fetch("/data/gpus.json")).json()).gpus;
    return { models: m.length, orgs: new Set(m.map((x) => x.repo_id.split("/")[0])).size, gpus: g.length };
  });
  check((await text(land, "#stat-models")).replace(/,/g, "") === String(stats.models), `models count is read from the data files (${stats.models})`);
  check((await text(land, "#stat-orgs")).replace(/,/g, "") === String(stats.orgs), `organisations count is read from the data (${stats.orgs})`);
  check((await text(land, "#stat-gpus")) === String(stats.gpus), `GPU count is read from the data (${stats.gpus})`);
  check((await text(land, "#how")).includes("Pick a model") && (await text(land, "#how")).includes("See what fits"), "how it works has the three steps");
  const trust = await text(land, ".labels-list");
  check(["exact", "approximate", "upper bound", "lower estimate", "unavailable"].every((l) => trust.includes(l)), "five trust labels on the landing page");
  check(await land.locator('a[href="/methodology/"]').count() >= 2, "links to the methodology");
  const foot = await text(land, "footer");
  check(["GitHub", "Methodology", "About", "Report a wrong number", "Licence"].every((w) => foot.includes(w)) && !/inspired|credit/i.test(foot), "footer: GitHub, Methodology, About, report link, licence, no credit line");
  check(await land.locator('head meta[property="og:image"]').count() === 1 && await land.locator('head meta[property="og:title"]').count() === 1 && await land.locator('head meta[name="description"]').count() === 1 && await land.locator('head link[rel="icon"]').count() === 1, "link-preview tags and favicon");
  check((await land.request.get(BASE + "/favicon.svg")).ok() && (await land.request.get(BASE + "/og-image.png")).ok(), "favicon and preview image are served");
  await land.click("#how-link");
  await land.waitForTimeout(900);
  check(await land.evaluate(() => document.getElementById("how").getBoundingClientRect().top < 200), "How it works scrolls to the section");
  await land.screenshot({ path: `${shots}/landing_how.png` });
  check(await land.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "landing: no sideways scroll");
  land = await open("", { width: 1280, height: 800 }, {}, "/");
  await Promise.all([land.waitForURL("**/calculator/"), land.click("text=Start calculating")]);
  check(land.url().endsWith("/calculator/"), "Start calculating opens the calculator");
  await settle(land);
  check(await land.evaluate(() => document.activeElement.id) === "model-search", "the search box is focused on arrival");
  const old = await open("?model=Qwen%2FQwen3-8B&ctx=8192", { width: 1200, height: 900 }, {}, "/");
  check(old.url().includes("/calculator/?model=Qwen%2FQwen3-8B&ctx=8192") && await old.inputValue("#model") === "Qwen/Qwen3-8B", "an old shared link (/?model=...) lands in the calculator with its settings");
  const still = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
  await still.goto(BASE + "/"); await settle(still);
  const a = await still.locator("#hero-canvas").evaluate((c) => c.toDataURL());
  await still.waitForTimeout(1500);
  check(a === await still.locator("#hero-canvas").evaluate((c) => c.toDataURL()) && (await text(still, "#hud-state")).includes("Fits on 2 GPUs"), "reduced motion: the scene is one still frame");
  await still.close();
  const heroSize = (await land.request.get(BASE + "/hero.js")).headers()["content-length"] || "0";
  check(Number(heroSize) < 50000, `scene script is small (${heroSize} bytes)`);

  console.log("--- site frame: nav and other pages");
  for (const [path, title, key] of [["/calculator/", "Calculator", "Calculator"], ["/methodology/", "Methodology", "Methodology"], ["/about/", "About", "About"]]) {
    const p = await open("", { width: 1200, height: 900 }, {}, path);
    check((await p.title()).includes(title) && (await p.title()).includes("Headroom"), `${path}: title`);
    const nav = await p.locator(".site-nav a").allInnerTexts();
    check(nav.join(",") === "Calculator,Methodology,About", `${path}: nav has Calculator, Methodology, About`);
    check((await p.locator('.site-nav a[aria-current="page"]').innerText()) === key, `${path}: current page marked`);
    check(await p.locator("a.brand").getAttribute("href") === "/", `${path}: logo links to the landing page`);
    check(await p.locator('head meta[property="og:image"]').count() === 1, `${path}: link-preview tags`);
    check(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${path}: no sideways scroll`);
    if (path === "/methodology/") {
      const t = await text(p, "main");
      check(["Weights", "KV cache", "decode", "exact", "lower estimate"].every((w) => t.toLowerCase().includes(w.toLowerCase())), "methodology: formulas and the five labels");
      check(await p.locator("#format-table tr").count() >= 10, "methodology: format table is filled from the API");
    }
    if (path === "/about/") check((await text(p, "main")).includes("Licence") && !/credit|inspired/i.test(await text(p, "main")), "about: licence, and no credit section");
    await p.close();
  }
  const nav = await open("", { width: 1200, height: 900 }, {}, "/");
  await nav.click('.site-nav a:has-text("Methodology")');
  check(nav.url().endsWith("/methodology/"), "nav link opens Methodology");
  await nav.click("a.brand");
  check(new URL(nav.url()).pathname === "/", "logo goes home");

  console.log("--- default load");
  let page = await open();
  check(await page.inputValue("#model") === "", "no model selected on a first visit");
  check(await page.evaluate(() => document.activeElement.id) === "model-search", "search focused on load");
  check((await text(page, "#answer")).includes("Pick a model"), "answer prompt");
  check((await text(page, "main")).includes("Choose a model to see results."), "results prompt");
  check((await text(page, "main")).includes("Choose a model to see which GPUs fit it."), "table prompt");
  check(await page.locator("#fit > tbody > tr").count() === 1 && await page.locator("#totals .total").count() === 0, "only the prompt row, no totals");
  check(!(await page.locator("#results-error").isVisible()), "no error when nothing is chosen");
  check(await page.isDisabled("#uf"), "usable fraction disabled without a GPU");
  check(await page.getAttribute("#uf", "placeholder") === "pick a GPU first", "says to pick a GPU");
  check(await page.isDisabled('#presets button:has-text("max")'), "max preset disabled");
  check((await text(page, "#results-status")).includes("1,0") || (await text(page, "#results-status")).includes("models"), "model count shown before typing");
  check(await page.locator("#popular .chip").count() >= 6, "Popular chips");
  check(!(await page.locator("#recent-row").isVisible()), "no Recently used before any choice");
  check(await page.locator(".filter-group").count() === 4, "four filter groups");
  await noJunk(page, "default");
  check(await page.locator("#advanced").evaluate((d) => !d.open), "Advanced is collapsed");
  check(await page.locator("#precision button").count() === 3 && await page.locator("#presets button").count() === 5, "three precisions, five context presets");
  check(await page.locator("#summary-bar").evaluate((n) => getComputedStyle(n).position) === "sticky", "summary bar is sticky");

  console.log("--- search");
  await page.fill("#model-search", "qwn3 8b");
  await settle(page);
  const names = await page.locator("#results .row .name").evaluateAll((els) => els.map((e) => e.firstChild ? e.innerText.split("\n")[0] : ""));
  check(names.length > 3 && names[0].includes("Qwen3") && names.slice(0, 4).some((n) => n.startsWith("Qwen3-8B")), `fuzzy search: "qwn3 8b" finds Qwen3-8B near the top (${names.slice(0, 3)})`);
  check(await page.locator("#results .row mark").count() > 2, "matching letters are highlighted");
  check(/\d+ models in \d+ famil/.test(await text(page, "#results-status")), `result count shown: ${await text(page, "#results-status")}`);
  check(await page.locator("#results .row").first().evaluate((r) => ["name", "paramc", "ctxc", "fmtc"].every((c) => r.querySelector("." + c))) , "rows show name, params, context window and format");
  await page.waitForTimeout(500);
  check((await page.locator("#results .row .paramc").first().innerText()).includes("active"), "active parameters are filled in");
  const variants = page.locator("#results .expander").first();
  check((await variants.innerText()).includes("variants") && await variants.getAttribute("aria-expanded") === "false", "variants are grouped under one row");
  await variants.click();
  check(await page.locator("#results .variants .row").count() >= 2, "expanding shows the variants");
  await page.fill("#model-search", "qwen3-8b-fp8");
  check(await page.locator('#results .row[data-repo="Qwen/Qwen3-8B-FP8"]').count() === 1, "a variant is found by its own name");
  await page.fill("#model-search", "gpt-oss");
  check((await page.locator("#results .row").first().innerText()).includes("gpt-oss"), "plain substring search");
  await page.fill("#model-search", "zzzzqx");
  await settle(page);
  check(await page.locator("#empty").isVisible() && (await text(page, "#empty")).includes("No models match") && await page.locator("#empty-clear").isVisible(), "empty state says so and offers Clear filters");
  await page.click("#empty-clear");
  check(await page.inputValue("#model-search") === "" && !(await page.locator("#empty").isVisible()), "Clear filters resets the search");

  console.log("--- filters");
  await page.fill("#model-search", "");
  await page.click("#browse");
  const total = async () => Number((await text(page, "#results-status")).match(/^([\d,]+) models?/)[1].replace(/,/g, ""));
  const all = await total();
  check(all === 1036 || all > 900, `browse lists every model (${all})`);
  await page.click('.filter-group[aria-label="Size"] .chip:has-text("70B+")');
  const big = await total();
  check(big > 0 && big < all, `size filter narrows (${big})`);
  const sizes = await page.evaluate(async () => {
    const rows = [...document.querySelectorAll("#results .row")].map((r) => r.dataset.repo);
    const m = (await (await fetch("/data/index.json")).json()).models;
    return rows.every((r) => m.find((x) => x.repo_id === r).param_count >= 70e9);
  });
  check(sizes, "every listed model is 70B or more");
  await page.click('.filter-group[aria-label="Organisation"] .chip >> nth=0');
  const org = await page.locator('.filter-group[aria-label="Organisation"] .chip[aria-pressed="true"]').evaluate((c) => c.childNodes[0].textContent.trim());
  check((await total()) <= big && (await page.locator("#results .row").evaluateAll((rows, o) => rows.every((r) => r.dataset.repo.startsWith(o + "/")), org)), `organisation filter: only ${org}`);
  await page.click("#clear-filters");
  check(await total() === all, "Clear filters restores the whole list");
  await page.click('.filter-group[aria-label="Format"] .chip:has-text("FP8")');
  check(await page.locator("#results .row").evaluateAll((rows) => rows.length > 0 && rows.every((r) => /FP8|fp8/i.test(r.innerText + r.dataset.repo))), "format filter FP8");
  await page.click("#clear-filters");
  await page.click('.filter-group[aria-label="Architecture"] .chip:has-text("MoE")');
  await page.waitForFunction(() => /^\d[\d,]* models? in/.test(document.getElementById("results-status").textContent) && !/Reading/.test(document.getElementById("results-status").textContent), null, { timeout: 60000 });
  const moe = await total();
  check(moe > 20 && moe < all, `architecture filter MoE (${moe}) after reading the records`);
  check(await page.locator("#results .row").evaluateAll((rows) => rows.slice(0, 8).every((r) => r.innerText.includes("MoE"))), "MoE rows are tagged");
  await page.click("#clear-filters");
  await page.click('.filter-group[aria-label="Architecture"] .chip:has-text("Hybrid")');
  await settle(page);
  check(await total() > 0 && await total() < all, `architecture filter Hybrid (${await total()})`);
  await page.click("#clear-filters");
  await page.click('.filter-group[aria-label="Format"] .chip:has-text("GGUF")');
  await settle(page);
  check(await total() > 0 && await total() < all, `format filter GGUF (${await total()}): models with a real GGUF file`);
  await page.click('.filter-group[aria-label="Size"] .chip:has-text("<3B")');
  await page.click('.filter-group[aria-label="Size"] .chip:has-text("70B+")');
  await page.click('.filter-group[aria-label="Architecture"] .chip:has-text("MoE")');
  await page.click('.filter-group[aria-label="Format"] .chip:has-text("FP8")');
  await settle(page);
  check(await total() >= 0 && (await page.locator("#empty").isVisible() || await total() > 0), "combined filters give a list or the empty state");
  await page.click("#clear-filters");
  await page.screenshot({ path: `${shots}/search_desktop.png` });

  console.log("--- keyboard");
  await page.fill("#model-search", "qwen3-8b");
  await page.focus("#model-search");
  await page.keyboard.press("ArrowDown");
  check(await page.locator("#results .row.active").count() === 1 && await page.getAttribute("#model-search", "aria-activedescendant") === "opt-0", "ArrowDown highlights the first row");
  await page.keyboard.press("ArrowDown");
  check(await page.getAttribute("#model-search", "aria-activedescendant") === "opt-1", "ArrowDown moves on");
  await page.keyboard.press("ArrowUp");
  check(await page.getAttribute("#model-search", "aria-activedescendant") === "opt-0", "ArrowUp moves back");
  await page.keyboard.press("ArrowRight");
  check(await page.locator("#results .variants .row").count() > 0, "ArrowRight expands a variants row");
  await page.keyboard.press("ArrowLeft");
  check(await page.locator("#results .variants .row").count() === 0, "ArrowLeft collapses it");
  await page.keyboard.press("Escape");
  check(await page.inputValue("#model-search") === "" && await page.locator("#results").isHidden(), "Escape closes the results");
  await page.fill("#model-search", "qwen3-8b");
  await page.keyboard.press("ArrowDown");
  const first = await page.locator("#results .row.active").getAttribute("data-repo");
  await page.keyboard.press("Enter");
  await settle(page);
  check(await page.inputValue("#model") === first && first.includes("Qwen3-8B"), `Enter selects the highlighted model (${first})`);
  check(await page.locator("#selected").isVisible() && (await text(page, "#selected")).includes(first), "the selection is shown with a Change model button");
  check(page.url().includes("model=" + encodeURIComponent(first)), "selection is in the URL");
  check(await page.evaluate(() => JSON.parse(localStorage.getItem("headroom.recent"))[0]) === first, "kept in Recently used");
  await page.keyboard.press("Control+k");
  check(await page.evaluate(() => document.activeElement.id) === "model-search" && await page.locator("#search-panel").isVisible(), "Ctrl+K opens the search from anywhere");
  await page.keyboard.press("Escape");
  await page.mouse.wheel(0, 1500);
  await page.keyboard.press("Control+k");
  await page.waitForTimeout(200);
  check(await page.evaluate(() => document.activeElement.id) === "model-search" && await page.evaluate(() => document.getElementById("step1").getBoundingClientRect().top < 400), "Ctrl+K works after scrolling away");
  await page.keyboard.press("Escape");
  const rec = page;
  await rec.goto(BASE + "/calculator/"); await settle(rec);
  check(await rec.locator("#recent-row").isVisible() && (await text(rec, "#recent")).includes("Qwen3-8B"), "Recently used chip is shown on the next visit");
  await rec.click('#recent .chip[data-repo="' + first + '"]');
  await settle(rec);
  check(await rec.inputValue("#model") === first, "a Recently used chip selects the model");
  const pop = await open();
  await pop.click("#popular .chip >> nth=0");
  await settle(pop);
  await pop.locator("#totals .total").nth(2).waitFor({ timeout: 15000 }).catch(() => {});
  check(await pop.inputValue("#model") !== "" && await pop.locator("#totals .total").count() === 3, "a Popular chip selects a model and shows results");
  await pop.close();
  page = await open();
  await page.keyboard.press("Tab");
  check(await page.evaluate(() => document.activeElement !== document.body), "Tab moves focus on");
  const ring = await page.evaluate(() => { document.getElementById("copy-link").focus(); const s = getComputedStyle(document.activeElement); return s.outlineStyle !== "none" && parseFloat(s.outlineWidth) >= 2; });
  check(ring, "keyboard focus is visible");

  console.log("--- Qwen3 8B");
  page = await open();
  await pick(page, "Qwen3-8B", "Qwen/Qwen3-8B");
  await page.click('#presets button:has-text("32K")');
  await settle(page);
  console.log((await totals(page)).join("\n"));
  check((await totals(page))[1].includes("15.26 GiB"), "weights 15.26 GiB");
  check((await totals(page))[0].includes("exact") && (await totals(page))[1].includes("exact") && (await totals(page))[2].includes("exact"), "total, weights and KV cards carry labels");
  check(await page.locator("#fit > tbody > tr").count() === 24, "24 GPU rows");
  check(await page.locator('#fmt option[value="MXFP4"]').evaluate((o) => o.disabled), "MXFP4 not offered for Qwen");
  check((await totals(page))[2].includes("4.50 GiB"), "KV 4.50 GiB");
  check((await text(page, "#presets")).includes("max (40,960)"), "max preset is the default limit");
  check((await text(page, "#presets")).includes("⚠ 128K"), "128K preset marked above the default limit");
  check(!(await page.locator("#context-warning").isVisible()), "no YaRN warning at 32K");
  check((await text(page, "#model-panel")).includes("36 × full"), "attention summary");
  check(await page.locator("#model-panel a:has-text('source')").count() === 3, "three limit source links");
  check(!(await page.locator("#mtp-field").isVisible()), "no MTP toggle for Qwen");
  check((await text(page, "#answer")).startsWith("Fits on 1×") && (await text(page, "#answer")).includes("to spare"), `the answer is one plain sentence: ${await text(page, "#answer")}`);
  check((await text(page, "#sum-model-v")) === "Qwen/Qwen3-8B" && (await text(page, "#sum-ctx")).includes("32K") && (await text(page, "#sum-prec")) === "BF16" && (await text(page, "#sum-batch")) === "1", "summary bar shows model, precision, context, batch");
  check(await page.locator('#precision [data-prec="full"]').getAttribute("aria-pressed") === "true", "precision Full is pressed for a BF16 model");
  let h100 = (await row(page, H100).innerText()).replace(/\n+/g, " | ");
  console.log(h100);
  check(h100.includes("80.00 GiB") && h100.includes("20.76 of 73.60 GiB"), "H100 row in GiB");
  check(h100.includes("40,960") && h100.includes("memory allows 131,072") && h100.includes("beyond the default limit of 40,960"), "usable max context headline with memory allows below");
  const ctxCell = await row(page, H100).locator("td[data-label='Max context'] .number").innerText();
  check(ctxCell.trim() === "40,960", "the headline number is the usable context");
  check(await row(page, H100).locator("td[data-label='GPUs needed'] .badge").count() === 0, "no pill on GPUs needed");
  check(await row(page, H100).locator(".badge").count() === 1, "one exactness pill per row");
  check((await text(page, "#settings-summary")).includes("Qwen/Qwen3-8B") && (await text(page, "#settings-summary")).includes("32,768 tokens"), "settings summary above the results");
  check(!(await page.locator("#fmt-help").isVisible()), "weight-format help is hidden at first");
  await adv(page);
  await page.click("#fmt-info");
  check(await page.locator("#fmt-help").isVisible() && (await text(page, "#fmt-help")).includes("embeddings"), "info icon opens the weight-format help");
  await page.click("#fmt-info");
  check(!(await page.locator("#fmt-help").isVisible()), "info icon closes it again");
  check(await page.locator("#assumptions-box").isVisible() && !(await text(page, "#warnings")).includes("Runtime overhead"), "assumptions are apart from warnings");
  check(await page.locator("#assumptions-box").evaluate((n) => !n.open && n.textContent.includes("Runtime overhead")), "assumptions are collapsed");

  console.log("--- setup controls");
  await page.click('#precision [data-prec="8"]');
  await settle(page);
  check(await page.inputValue("#fmt") === "FP8" && (await text(page, "#sum-prec")) === "FP8" && page.url().includes("fmt=FP8"), "8-bit sets FP8, the summary and the URL");
  check((await totals(page))[1].includes("7.63 GiB") || (await totals(page))[1].includes("7.6"), `8-bit weights halve (${(await totals(page))[1]})`);
  await page.click('#precision [data-prec="4"]');
  await settle(page);
  check(await page.inputValue("#fmt") === "Q4_K_M", "4-bit picks Q4_K_M, shown under Advanced");
  await page.click('#precision [data-prec="full"]');
  await settle(page);
  check(await page.inputValue("#fmt") === "BF16", "Full goes back to the published BF16");
  await page.fill("#ctx-range", "0");
  check(await page.inputValue("#ctx") === "512", "slider at the left is 512 tokens");
  await page.fill("#ctx-range", "1000");
  check(Number(await page.inputValue("#ctx")) >= 131072, "slider at the right reaches the largest limit");
  await page.fill("#ctx", "8192");
  check(await page.locator('#presets button[aria-pressed="true"]').innerText() === "8K", "typing a context presses the matching preset");
  await page.click('#presets button:has-text("32K")');
  await settle(page);

  console.log("--- real GGUF file and lower estimate");
  const real = await open("?model=Qwen%2FQwen3-8B&ctx=4096&fmt=Q4_K_M&gpu=h100-80gb-sxm");
  const realTotals = await text(real, "#totals");
  console.log(realTotals.replace(/\n+/g, " | "));
  check(realTotals.includes("4.68 GiB") && realTotals.includes("Real file") && realTotals.includes("Qwen3-8B-Q4_K_M.gguf") && realTotals.includes("Qwen/Qwen3-8B-GGUF"), "weights cite the real file (5,027,783,488 bytes)");
  check(await real.locator("#totals a[href='https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf']").count() === 1, "the file is a link to its Hugging Face page");
  check((await text(real, "#fmt option[value='Q4_K_M']")).includes("real file"), "format list says a real file exists");
  check(!(await text(real, "#fmt option[value='FP16']")).includes("real file"), "only GGUF formats with a file say so");
  check((await real.locator("#assumptions").evaluate((n) => n.textContent)).includes("Real size of Qwen3-8B-Q4_K_M.gguf"), "file note listed among the assumptions");
  check((await real.locator("#totals .total:nth-child(2) .badge").innerText()).trim() === "approximate", "a real file is labelled approximate");
  const bare = await open("?model=Qwen%2FQwen3-4B-FP8&ctx=4096&fmt=Q8_0");
  check((await bare.locator("#totals .total:nth-child(2) .badge").innerText()).trim() === "lower estimate", "no file: the table figure is a lower estimate");
  check((await bare.locator("#totals .total:nth-child(1) .badge").innerText()).trim() === "lower estimate", "total built from a lower estimate and exact figures stays a lower estimate");
  check((await text(bare, "#warnings")).includes("No GGUF Q8_0 file of this model was found"), "the fallback is explained as a warning");
  check(await bare.locator("#warnings-title").isVisible(), "warnings stay visible (not collapsed)");
  await bare.close(); await real.close();

  console.log("--- Tier B families");
  const vl = await open("?model=Qwen%2FQwen2.5-VL-7B-Instruct&ctx=4096&fmt=BF16");
  const vlTotals = await text(vl, "#totals");
  check(vlTotals.includes("KV cache") && vlTotals.includes("0.2"), "Qwen2.5-VL: KV cache from the text decoder (0.219 GiB)");
  check((await text(vl, "#model-panel")).includes("28 × full"), "Qwen2.5-VL attention summary: 28 full layers");
  const nas = await open("?model=nvidia%2FLlama-3_3-Nemotron-Super-49B-v1&ctx=4096&fmt=BF16");
  check((await text(nas, "#model-panel")).includes("49 × full") && (await text(nas, "#model-panel")).includes("31 × no cache"), "Nemotron-NAS: 49 attention layers, 31 without a cache");
  const gr = await open("?model=ibm-granite%2Fgranite-4.0-h-small&ctx=4096&fmt=BF16");
  check((await text(gr, "#warnings")).toLowerCase().includes("fixed-size state"), "Granite 4.0-H: the Mamba state is not counted, and says so");
  check((await gr.locator("#totals .total:nth-child(3) .badge").innerText()).trim() === "approximate", "Granite 4.0-H KV cache is approximate");
  await vl.close(); await nas.close(); await gr.close();
  const fh = await open("?model=tiiuae%2FFalcon-H1-7B-Instruct&ctx=4096&fmt=BF16");
  check((await text(fh, "#model-panel")).includes("44 × full + recurrent state"), "Falcon-H1: attention summary shows 44 hybrid layers");
  check((await text(fh, "#warnings")).toLowerCase().includes("fixed-size state"), "Falcon-H1: fixed state warning, same as Granite");
  await fh.close();
  const act = await open("?model=Qwen%2FQwen2-VL-7B-Instruct&ctx=4096&fmt=BF16");
  const panel = await text(act, "#model-panel");
  check(panel.includes("7,070,619,136") && panel.includes("without the vision encoder (675,759,104)"), "Qwen2-VL: active parameters exclude the vision encoder, and say so");
  check(panel.includes("8,291,375,616"), "Qwen2-VL: total parameters still include it");
  await act.close();
  const emb = await open("?model=Qwen%2FQwen3-8B&ctx=4096&fmt=BF16");
  const embPanel = await text(emb, "#model-panel");
  check(embPanel.includes("7,568,405,504") && embPanel.includes("without the input embedding (622,329,856)"), "Qwen3-8B: active parameters leave out the untied input embedding, and say so");
  check(embPanel.includes("8,190,735,360"), "Qwen3-8B: total parameters keep it");
  await emb.close();
  const nx = await open("?model=Qwen%2FQwen3-Next-80B-A3B-Instruct&ctx=4096&fmt=BF16");
  const nxPanel = await text(nx, "#model-panel");
  check(nxPanel.includes("3,563,764,480") && nxPanel.includes("the model card states 3B"), "Qwen3-Next: active parameters 3.56B, with the card's 3B shown beside them");
  await nx.close();

  console.log("--- GB mode");
  await page.click('[data-unit="gb"]');
  check((await totals(page))[1].includes("16.38 GB"), "weights 16.38 GB");
  check((await totals(page))[2].includes("4.83 GB"), "KV 4.83 GB");
  h100 = (await row(page, H100).innerText()).replace(/\n+/g, " | ");
  check(h100.includes("85.90 GB") && h100.includes("22.29 of 79.03 GB"), `H100 per-GPU converted: ${h100.match(/[\d.]+ of [\d.]+ GB/)}`);
  await row(page, H100).locator("summary").click();
  check((await row(page, H100).innerText()).includes("Per GPU, in GB"), "details table follows the unit");

  console.log("--- context warning");
  await page.click('#presets button:has-text("128K")');
  await settle(page);
  const warning = await text(page, "#context-warning");
  check(warning.includes("YaRN must be enabled") && warning.includes("factor 4.0"), "YaRN warning inline");
  check((await text(page, "#warnings")).includes(warning), "same warning listed verbatim in results");
  check(await page.evaluate(async () => {
    const E = await import("/engine/index.js");
    const record = await (await fetch("/data/models/Qwen/Qwen3-8B.json")).json();
    const gpus = (await (await fetch("/data/gpus.json")).json()).gpus;
    const r = E.estimateRequest(record, gpus, { model_id: "Qwen/Qwen3-8B", context_tokens: 4096, weight_format: "BF16", gpu_id: "h100-80gb-sxm" });
    return r.fit[0].warnings.some((w) => w.kind === "assumption" && w.text.startsWith("Runtime overhead"));
  }), "the engine tags the overhead note as an assumption");

  console.log("--- GPU table: My GPU, filters, URL round trip");
  await page.click('#presets button:has-text("32K")');
  await settle(page);
  await page.selectOption("#gpu", "h100-80gb-sxm");
  await settle(page);
  check(await page.locator("#fit > tbody > tr").count() === 24 && await page.locator("#fit > tbody > tr").first().getAttribute("data-gpu") === "h100-80gb-sxm", "My GPU is pinned on top, the others follow");
  check(await page.locator("#fit tr.mine").count() === 1 && (await text(page, "#fit tr.mine")).includes("My GPU"), "the pinned row is marked My GPU");
  check((await text(page, "#answer")).startsWith("Fits on 1× NVIDIA H100 80GB SXM with") && (await text(page, "#answer")).includes("to spare"), `the answer is about My GPU: ${await text(page, "#answer")}`);
  check((await text(page, "#sum-gpu")) === "NVIDIA H100 80GB SXM", "summary bar shows the GPU");
  await page.selectOption("#sort", "memory");
  check(await page.locator("#fit > tbody > tr").first().getAttribute("data-gpu") === "h100-80gb-sxm", "My GPU stays on top under any sort");
  await page.selectOption("#sort", "");
  await page.click('#gpu-filters .chip:has-text("Apple")');
  const apple = await page.locator("#fit > tbody > tr").evaluateAll((rows) => rows.map((r) => r.querySelector("b").innerText));
  check(apple.length === 8 && apple[0].includes("H100") && apple.slice(1).every((n) => n.startsWith("Apple")), `Apple filter: My GPU plus ${apple.length - 1} Apple rows`);
  await page.click('#gpu-filters .chip:has-text("Consumer")');
  check(await page.locator("#fit > tbody > tr").count() === 6 && page.url().includes("cat=consumer"), "Consumer filter, kept in the URL");
  await page.click('#gpu-filters .chip:has-text("Datacenter")');
  const dc = await page.locator("#fit > tbody > tr").count();
  check(dc > 10, `Datacenter filter (${dc} rows)`);
  await page.click('#gpu-filters .chip:has-text("All")');
  await page.click('#gpu-filters .fits-chip');
  check(await page.locator("#fit > tbody > tr.off").count() === 0 && page.url().includes("fits=1"), "Fits only hides the rows that do not fit");
  await page.click('#gpu-filters .fits-chip');
  await adv(page);
  await page.fill("#batch", "2");
  await page.selectOption("#fmt", "Q4_K_M");
  await page.selectOption("#kv", "8");
  await page.fill("#overhead", "2.5");
  await page.fill("#uf", "0.8");
  await page.selectOption("#sort", "memory");
  await page.click("#sort-dir");
  await page.click('#gpu-filters .chip:has-text("Datacenter")');
  await settle(page);
  const url = page.url().replace(BASE + "/calculator/", "");
  console.log(url);
  const copy = await open(url);
  for (const id of ["model", "ctx", "batch", "fmt", "kv", "overhead", "gpu", "uf", "sort"]) {
    check(await copy.inputValue("#" + id) === await page.inputValue("#" + id), `restores ${id}=${await copy.inputValue("#" + id)}`);
  }
  check(await copy.getAttribute('[data-unit="gb"]', "aria-pressed") === "true", "restores unit");
  check(await copy.getAttribute('#gpu-filters .chip:has-text("Datacenter")', "aria-pressed") === "true", "restores the GPU filter");
  check(await copy.locator("#advanced").evaluate((d) => d.open), "Advanced opens when the link sets an advanced option");
  check(JSON.stringify(await totals(copy)) === JSON.stringify(await totals(page)), "same results after restore");
  check(JSON.stringify(await copy.locator("#fit > tbody > tr").evaluateAll((r) => r.map((x) => x.dataset.gpu))) === JSON.stringify(await page.locator("#fit > tbody > tr").evaluateAll((r) => r.map((x) => x.dataset.gpu))), "same table order after restore");
  check((await text(copy, "#uf-note")).includes("Default for this GPU: 0.92"), "shows the GPU's default fraction");
  check((await text(copy, "#answer")) === (await text(page, "#answer")), "same answer after restore");
  await noJunk(copy, "restored");

  console.log("--- DeepSeek V3.2");
  page = await open("?model=deepseek-ai%2FDeepSeek-V3.2&ctx=4096");
  check(await page.inputValue("#fmt") === "FP8" && await page.locator('#precision [data-prec="8"]').getAttribute("aria-pressed") === "true", "defaults to the published FP8 (8-bit pressed)");
  await adv(page);
  check(await page.locator("#mtp-field").isVisible() && await page.isChecked("#mtp"), "MTP toggle shown, on");
  check((await page.locator("#assumptions").evaluate((n) => n.textContent)).includes("min(T, 2,048)"), "sparse-attention note listed among the assumptions");
  const withMtp = (await totals(page))[1];
  await page.uncheck("#mtp");
  await settle(page);
  check((await totals(page))[1] !== withMtp && page.url().includes("mtp=0"), "toggle changes weights and the URL");
  await page.check("#mtp");
  await settle(page);
  h100 = (await row(page, H100).innerText()).replace(/\n+/g, " | ");
  check(await row(page, H100).getAttribute("class") === "off" && h100.includes("does not fit on one node of 8"), "greyed with the reason");
  await noJunk(page, "V3.2");

  console.log("--- sorting");
  for (const key of ["speed", "needed", "context", "usage", "memory", "name"]) {
    await page.selectOption("#sort", key);
    const classes = await page.locator("#fit > tbody > tr").evaluateAll((rows) => rows.map((r) => r.className === "off"));
    const firstOff = classes.indexOf(true);
    if (!["memory", "name"].includes(key)) {
      check(firstOff === -1 || classes.slice(firstOff).every(Boolean), `sort by ${key}: rows without a value last`);
    }
  }
  await page.selectOption("#sort", "speed");
  const speeds = async () => (await page.locator("#fit > tbody > tr:not(.off) td[data-label='Decode ceiling'] .number").allInnerTexts()).map((t) => Number(t.replace(/[≤,\s]/g, "")));
  let values = await speeds();
  check(values.length > 1 && values.every((v, i) => !i || v >= values[i - 1]), `ascending speed (${values.length} rows)`);
  await page.click("#fit th button:has-text('Decode ceiling')");
  values = await speeds();
  check(values.every((v, i) => !i || v <= values[i - 1]), "header click reverses");

  console.log("--- dropped models are gone");
  page = await open("?model=ornith-ai%2FOrnith-1.5-9B-GGUF");
  check((await text(page, "#link-problems")).includes("not available"), "a link to a dropped model says it is not available");
  check(await page.locator("#search-panel").isVisible() && await page.inputValue("#model") === "", "and the search is open to choose another");
  await page.fill("#model-search", "ornith");
  await settle(page);
  check(await page.locator("#empty").isVisible(), "dropped models are not in the search");
  await page.fill("#model-search", "gguf");
  const listed = await page.locator("#results .row").evaluateAll((rows) => rows.map((r) => r.dataset.repo));
  check(!listed.some((o) => /unsupported/i.test(o)), "no unsupported entries in the list");
  check(!(await text(page, "#model-panel")).match(/unsupported|supported/i), "no status row about support");

  console.log("--- new families in the page");
  for (const [id, expect] of [
    ["zai-org/GLM-5.2", ["MLA", "no indexer"]],
    ["nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", ["no cache", "linear or recurrent", "full"]],
  ]) {
    page = await open("?model=" + encodeURIComponent(id) + "&fmt=BF16&ctx=32768");
    const t = await text(page, "#model-panel");
    check(expect.every((e) => t.includes(e)), `${id}: attention summary shows ${expect.join(", ")}`);
    await noJunk(page, id);
  }

  console.log("--- bad input and bad link");
  page = await open("?model=Qwen%2FQwen3-8B&batch=0");
  check((await text(page, "#results-error")).includes("Batch size"), "batch 0 explained");
  check(await page.locator("#totals .total").count() === 0, "no stale numbers");
  check((await text(page, "#answer")).includes("No answer"), "no answer sentence either");
  page = await open("?model=nobody%2Fnothing&fmt=XYZ");
  const notice = await text(page, "#link-problems");
  check(notice.includes("nobody/nothing") && notice.includes("XYZ"), "unknown link values reported");
  check(await page.inputValue("#model") === "" && await page.inputValue("#fmt") === "", "not silently replaced");
  page = await open("?model=Qwen%2FQwen3-8B&gpu=h100-80gb-sxm&uf=2");
  check((await text(page, "#results-error")).includes("Usable fraction"), "usable fraction 2 explained");
  page = await open("?model=Qwen%2FQwen3-8B&fmt=BF16&uf=0.5");
  check((await text(page, "#link-problems")).includes("no GPU"), "fraction without a GPU reported");
  check(await page.inputValue("#uf") === "" && await page.locator("#totals .total").count() > 0, "and not applied");
  await page.selectOption("#gpu", "h100-80gb-sxm");
  await settle(page);
  check(!(await page.isDisabled("#uf")), "enabled once a GPU is picked");
  await adv(page);
  await page.fill("#uf", "0.5");
  await settle(page);
  await page.selectOption("#gpu", "");
  await settle(page);
  check(await page.isDisabled("#uf") && await page.inputValue("#uf") === "" && !page.url().includes("uf="), "cleared when the GPU is deselected");

  console.log("--- gpt-oss native MXFP4");
  page = await open("?model=openai%2Fgpt-oss-20b");
  check(await page.inputValue("#fmt") === "MXFP4", "defaults to MXFP4");
  check((await totals(page))[1].includes("12.82 GiB") && /approximate/i.test((await totals(page))[1]), "12.82 GiB, approximate");
  check(await page.locator("#fit > tbody > tr:not(.off)").count() > 0, "rows have figures");
  check(/pre-yarn length/i.test(await text(page, "#model-panel")), "pre-YaRN length label");
  check(!/native limit/i.test(await text(page, "#model-panel")), "not called a native limit");
  await noJunk(page, "gpt-oss");

  console.log("--- copy link and toast");
  page = await open("?model=Qwen%2FQwen3-8B&ctx=8192", { width: 1200, height: 900 }, { permissions: ["clipboard-read", "clipboard-write"] });
  await page.mouse.wheel(0, 1800);
  await page.waitForTimeout(250);
  check(await page.locator("#copy-link").isVisible() && (await page.locator("#copy-link").boundingBox()).y < 100, "Copy link stays in view while scrolling");
  check((await page.locator("#summary-bar").boundingBox()).y === 0, "the summary bar stays at the top while scrolling");
  await page.click("#copy-link");
  await page.waitForTimeout(250);
  check((await text(page, "#toast")) === "Link copied", "toast confirms the copy");
  check((await page.evaluate(() => navigator.clipboard.readText())).includes("model=Qwen%2FQwen3-8B"), "the clipboard holds the link with the model");
  await page.waitForTimeout(3800);
  check(!(await page.locator("#toast").isVisible()), "the toast goes away by itself");

  console.log("--- no layout shift on load");
  const shift = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  await shift.addInitScript(() => {
    window.__cls = 0;
    new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) window.__cls += e.value; }).observe({ type: "layout-shift", buffered: true });
  });
  await shift.goto(BASE + "/calculator/?model=Qwen%2FQwen3-8B&ctx=8192"); await settle(shift);
  const cls = await shift.evaluate(() => window.__cls);
  check(cls < 0.1, `calculator layout shift ${cls.toFixed(3)} (below 0.1)`);
  await shift.goto(BASE + "/calculator/"); await settle(shift);
  check(await shift.evaluate(() => window.__cls) < 0.1, `empty calculator layout shift ${(await shift.evaluate(() => window.__cls)).toFixed(3)}`);
  await shift.close();

  console.log("--- phone");
  for (const [name, query] of [["qwen", "?model=Qwen%2FQwen3-8B&ctx=131072"], ["v32", "?model=deepseek-ai%2FDeepSeek-V3.2&ctx=131072"], ["glm5", "?model=zai-org%2FGLM-5.2&fmt=BF16"]]) {
    const phone = await open(query, { width: 360, height: 780 }, { isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
    const overflow = () => phone.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    check(await overflow() <= 0, `${name}: no sideways scroll at 360px (${await overflow()})`);
    await phone.locator("#fit details summary").first().click();
    await phone.click("#advanced > summary");
    check(await overflow() <= 0, `${name}: still none with sections open (${await overflow()})`);
    if (name === "qwen") {
      check(await phone.locator("#copy-link").isVisible() && (await phone.locator("#copy-link").boundingBox()).x + 40 < 360, "phone: Copy link is on screen");
      await phone.evaluate(() => window.scrollTo(0, 0));
      await phone.screenshot({ path: `${shots}/phone_top.png` });
      await phone.locator("#totals").scrollIntoViewIfNeeded();
      await phone.screenshot({ path: `${shots}/phone_results.png` });
      await phone.locator("#fit > tbody > tr").nth(1).scrollIntoViewIfNeeded();
      await phone.screenshot({ path: `${shots}/phone_table.png` });
    }
  }
  const ps = await open("", { width: 360, height: 740 }, { isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
  await ps.tap("#model-search");
  await ps.keyboard.type("llama");
  await settle(ps);
  const box = await ps.locator("#search-panel").boundingBox();
  check(await ps.locator("#search-panel").evaluate((n) => n.classList.contains("open")) && box.x === 0 && box.y === 0 && box.width === 360 && box.height >= 740, "phone: the search opens full screen");
  check(await ps.locator("#results .row").count() > 0 && await ps.locator("#search-close").isVisible(), "phone: results and a Close button");
  await ps.screenshot({ path: `${shots}/phone_search.png` });
  await ps.tap("#results .row >> nth=0");
  await settle(ps);
  check(!(await ps.locator("#search-panel").evaluate((n) => n.classList.contains("open"))) && await ps.locator("#selected").isVisible() && await ps.inputValue("#model") !== "", "phone: choosing a model closes the full-screen search");
  check(await ps.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "phone: no sideways scroll after choosing");
  const pl = await open("", { width: 360, height: 740 }, { isMobile: true, hasTouch: true }, "/");
  check(await pl.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "phone: landing has no sideways scroll");
  check(await pl.locator("a.btn.primary").isVisible() && (await pl.locator("a.btn.primary").boundingBox()).y < 740, "phone: Start calculating is on the first screen");
  await pl.screenshot({ path: `${shots}/phone_landing.png` });

  console.log("--- desktop screenshots");
  page = await open("?model=Qwen%2FQwen3-8B&ctx=32768&gpu=rtx-4090", { width: 1280, height: 900 });
  await page.screenshot({ path: `${shots}/desktop_calc_top.png` });
  await page.screenshot({ path: `${shots}/desktop_calc_full.png`, fullPage: true });
  page = await open("", { width: 1280, height: 800 }, {}, "/");
  await page.screenshot({ path: `${shots}/desktop_landing.png` });

  console.log("---");
  check(problems.length === 0, `no console errors ${problems.slice(0, 5).join(" / ")}`);
  check(outside.length === 0, `no requests to other hosts ${outside.slice(0, 3).join(" ")}`);
  check(apiCalls.length === 0, `no page calls /api: the site needs no server ${apiCalls.slice(0, 3).join(" ")}`);
  check(failedFiles.length === 0, `every file the pages ask for is found ${failedFiles.slice(0, 3).join(" ")}`);
  console.log(`${failures} failure(s)`);
  await browser.close();
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
