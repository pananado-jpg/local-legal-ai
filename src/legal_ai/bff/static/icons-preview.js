const ICONS = [
  "brand", "flash", "agent", "draft", "review", "template",
  "law", "fsa", "hanrei", "guideline", "docx", "pdf",
  "shield", "check", "warn", "info", "think", "link",
  "pin", "plus", "close", "settings", "theme", "send",
  "sort", "up", "history", "chat", "doc", "refresh",
  "search", "database", "copy", "stop",
];

document.getElementById("grid").innerHTML = ICONS.map(
  (name) => `
    <div class="tile">
      <svg class="ico" aria-hidden="true"><use href="/static/icons.svg#ico-${name}"></use></svg>
      <code>ico-${name}</code>
    </div>
  `
).join("");

document.getElementById("toggle").addEventListener("click", () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
});
