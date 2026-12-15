// Runs before the calculator's first paint (a small blocking script in <head>): when the link
// names a model, the page starts with the "selected model" card in place of the search box, so
// nothing moves when the real script, which loads after the first paint, fills it in.
if (/[?&]model=/.test(location.search)) document.documentElement.classList.add("has-model");
