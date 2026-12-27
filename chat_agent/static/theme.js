(function () {
  "use strict";

  var STORAGE_KEY = "claude-agent-loops-theme";
  /* "dark" is the Slate theme. The name is kept so earlier saved choices still work. */
  var THEMES = ["light", "dark", "dark-charcoal", "dark-warm"];

  var media = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;

  function systemTheme() {
    return media && media.matches ? "dark" : "light";
  }

  function readStored() {
    try {
      var value = window.localStorage.getItem(STORAGE_KEY);
      if (THEMES.indexOf(value) !== -1) return value;
    } catch (e) {
      /* Private mode can block storage; fall back to the system theme. */
    }
    return null;
  }

  function persist(theme) {
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch (e) {
      /* The choice still applies for this page view. */
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    var select = document.getElementById("theme-select");
    if (select) select.value = theme;
  }

  /* Runs in the head, before the first paint, so the page does not flash. */
  applyTheme(readStored() || systemTheme());

  document.addEventListener("DOMContentLoaded", function () {
    var select = document.getElementById("theme-select");
    applyTheme(readStored() || systemTheme());
    select.addEventListener("change", function () {
      persist(select.value);
      applyTheme(select.value);
    });
  });

  if (media && media.addEventListener) {
    media.addEventListener("change", function () {
      if (!readStored()) applyTheme(systemTheme());
    });
  }
})();
