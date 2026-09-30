/**
 * Semantic Retrieval Engine - Frontend Interactivity
 * Minimalist, accessible, framework-free interactions.
 */

(function () {
  "use strict";

  // Initialize on DOMContentLoaded
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initSearchForm();
    initDirectSearchForm();
    initUploadExperience();
    initSearchInputControls();
    initKeyboardShortcuts();
  });

  /* ==========================================================================
     1. Theme Management (Light / Dark Mode with Persistence)
     ========================================================================== */

  const THEME_STORAGE_KEY = "sre_theme";

  function getSystemPreference() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function getActiveTheme() {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "dark" || stored === "light") {
      return stored;
    }
    return getSystemPreference();
  }

  function applyTheme(theme, persist = false) {
    document.documentElement.setAttribute("data-theme", theme);
    if (persist) {
      try {
        localStorage.setItem(THEME_STORAGE_KEY, theme);
      } catch (e) {
        console.warn("Could not save theme preference to localStorage", e);
      }
    }

    const toggleBtn = document.getElementById("theme-toggle-btn");
    if (toggleBtn) {
      const nextTheme = theme === "dark" ? "light" : "dark";
      toggleBtn.setAttribute("aria-label", `Switch to ${nextTheme} theme`);
      toggleBtn.setAttribute("title", `Switch to ${nextTheme} theme`);
    }
  }

  function initTheme() {
    const currentTheme = getActiveTheme();
    applyTheme(currentTheme, false);

    const toggleBtn = document.getElementById("theme-toggle-btn");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "light";
        const newTheme = current === "dark" ? "light" : "dark";
        applyTheme(newTheme, true);
      });
    }

    // Listen to OS system color-scheme changes if no explicit preference is saved
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
        if (!localStorage.getItem(THEME_STORAGE_KEY)) {
          applyTheme(e.matches ? "dark" : "light", false);
        }
      });
    }
  }

  /* ==========================================================================
     2. Mode Switching (Document Search vs Direct Text Mode)
     ========================================================================== */

  window.switchMode = function (mode) {
    const docSection = document.getElementById("section-doc-mode");
    const directSection = document.getElementById("section-direct-mode");
    const tabDoc = document.getElementById("tab-doc-search");
    const tabDirect = document.getElementById("tab-direct-search");

    if (!docSection || !directSection || !tabDoc || !tabDirect) return;

    if (mode === "direct") {
      docSection.style.display = "none";
      directSection.style.display = "block";
      tabDoc.classList.remove("active");
      tabDoc.setAttribute("aria-selected", "false");
      tabDirect.classList.add("active");
      tabDirect.setAttribute("aria-selected", "true");
    } else {
      docSection.style.display = "block";
      directSection.style.display = "none";
      tabDoc.classList.add("active");
      tabDoc.setAttribute("aria-selected", "true");
      tabDirect.classList.remove("active");
      tabDirect.setAttribute("aria-selected", "false");
    }
  };

  /* ==========================================================================
     3. Search Method Segmented Control
     ========================================================================== */

  const METHOD_EXPLANATIONS = {
    semantic: "Finds conceptually similar content using dense vector embeddings (MiniLM-L6-v2) and cosine similarity.",
    keyword: "Matches exact token occurrences across indexed document chunks.",
    lemmatized: "Matches words by their morphological root forms using POS-aware lemmatization."
  };

  window.selectMethod = function (method) {
    const methodInput = document.getElementById("method-input");
    const descText = document.getElementById("method-desc-text");
    const segmentButtons = document.querySelectorAll(".segmented-control .segment-btn");

    if (methodInput) {
      methodInput.value = method;
    }

    segmentButtons.forEach((btn) => {
      const isMatch = btn.getAttribute("data-method") === method;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-checked", isMatch ? "true" : "false");
    });

    if (descText && METHOD_EXPLANATIONS[method]) {
      // Small fade animation
      descText.style.opacity = "0.4";
      setTimeout(() => {
        descText.textContent = METHOD_EXPLANATIONS[method];
        descText.style.opacity = "1";
      }, 120);
    }
  };

  window.selectTopK = function (k) {
    const topKInput = document.getElementById("top-k-input");
    const segmentButtons = document.querySelectorAll(".top-k-segmented .segment-btn");

    if (topKInput) {
      topKInput.value = k;
    }

    segmentButtons.forEach((btn) => {
      const isMatch = btn.getAttribute("data-topk") == k;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-checked", isMatch ? "true" : "false");
    });
  };

  /* ==========================================================================
     4. Search Input Controls & Clear Button
     ========================================================================== */

  function initSearchInputControls() {
    const queryInput = document.getElementById("query-input");
    const clearBtn = document.getElementById("search-clear-btn");

    if (!queryInput || !clearBtn) return;

    queryInput.addEventListener("input", () => {
      clearBtn.style.display = queryInput.value.trim().length > 0 ? "flex" : "none";
    });
  }

  window.clearSearchInput = function () {
    const queryInput = document.getElementById("query-input");
    const clearBtn = document.getElementById("search-clear-btn");
    if (queryInput) {
      queryInput.value = "";
      queryInput.focus();
    }
    if (clearBtn) {
      clearBtn.style.display = "none";
    }
  };

  /* ==========================================================================
     5. Upload Experience (Drag & Drop, Selection, Ingestion States)
     ========================================================================== */

  window.toggleUploadDrawer = function () {
    const drawer = document.getElementById("upload-drawer");
    const toggleBtn = document.getElementById("toggle-upload-btn");
    if (!drawer) return;

    const isOpen = drawer.classList.contains("open");
    if (isOpen) {
      drawer.classList.remove("open");
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "false");
        toggleBtn.classList.remove("active");
      }
    } else {
      drawer.classList.add("open");
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "true");
        toggleBtn.classList.add("active");
      }
      const fileInput = document.getElementById("file-input");
      if (fileInput) fileInput.focus();
    }
  };

  window.handleFileSelect = function (input) {
    const dropLabel = document.getElementById("drop-label");
    const selectedState = document.getElementById("selected-file-state");
    const nameSpan = document.getElementById("selected-file-name");
    const sizeSpan = document.getElementById("selected-file-size");
    const iconSpan = document.getElementById("selected-file-icon");

    if (input.files && input.files[0]) {
      const file = input.files[0];
      const isPdf = file.name.toLowerCase().endsWith(".pdf");

      if (nameSpan) nameSpan.textContent = file.name;
      if (sizeSpan) sizeSpan.textContent = formatBytes(file.size);
      if (iconSpan) iconSpan.textContent = isPdf ? "📄" : "📝";

      if (dropLabel) dropLabel.style.display = "none";
      if (selectedState) selectedState.style.display = "flex";

      // Ensure drawer is open if user selected via drop or direct input
      const drawer = document.getElementById("upload-drawer");
      if (drawer && !drawer.classList.contains("open")) {
        drawer.classList.add("open");
      }
    } else {
      cancelSelectedFile();
    }
  };

  window.cancelSelectedFile = function () {
    const fileInput = document.getElementById("file-input");
    const dropLabel = document.getElementById("drop-label");
    const selectedState = document.getElementById("selected-file-state");

    if (fileInput) fileInput.value = "";
    if (dropLabel) dropLabel.style.display = "flex";
    if (selectedState) selectedState.style.display = "none";
  };

  function initUploadExperience() {
    const dropZone = document.getElementById("upload-form");
    const fileInput = document.getElementById("file-input");
    const uploadBtn = document.getElementById("upload-btn");

    if (!dropZone || !fileInput) return;

    // Drag-over styling
    ["dragenter", "dragover"].forEach((eventName) => {
      dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add("dragover");
      }, false);
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("dragover");
      }, false);
    });

    dropZone.addEventListener("drop", (e) => {
      const dt = e.dataTransfer;
      if (dt && dt.files && dt.files.length) {
        fileInput.files = dt.files;
        window.handleFileSelect(fileInput);
      }
    }, false);

    // Ingestion loading feedback
    dropZone.addEventListener("submit", () => {
      if (uploadBtn) {
        uploadBtn.setAttribute("disabled", "true");
        const btnText = uploadBtn.querySelector(".btn-text");
        const spinner = uploadBtn.querySelector(".btn-spinner");
        if (btnText) btnText.textContent = "Ingesting & indexing...";
        if (spinner) spinner.style.display = "inline-block";
      }
    });
  }

  /* ==========================================================================
     6. Search Forms Submit & Loading States
     ========================================================================== */

  function initSearchForm() {
    const searchForm = document.getElementById("search-form");
    const searchBtn = document.getElementById("search-button");

    if (!searchForm || !searchBtn) return;

    searchForm.addEventListener("submit", (e) => {
      const queryInput = document.getElementById("query-input");
      if (queryInput && !queryInput.value.trim()) {
        e.preventDefault();
        queryInput.focus();
        return;
      }

      searchBtn.setAttribute("disabled", "true");
      const btnText = searchBtn.querySelector(".btn-text");
      const spinner = searchBtn.querySelector(".btn-spinner");
      if (btnText) btnText.textContent = "Searching...";
      if (spinner) spinner.style.display = "inline-block";
    });
  }

  function initDirectSearchForm() {
    const directForm = document.getElementById("direct-search-form");
    const directBtn = document.getElementById("direct-search-button");

    if (!directForm || !directBtn) return;

    directForm.addEventListener("submit", () => {
      directBtn.setAttribute("disabled", "true");
      const btnText = directBtn.querySelector(".btn-text");
      const spinner = directBtn.querySelector(".btn-spinner");
      if (btnText) btnText.textContent = "Retrieving...";
      if (spinner) spinner.style.display = "inline-block";
    });
  }

  /* ==========================================================================
     7. Keyboard Shortcuts
     ========================================================================== */

  function initKeyboardShortcuts() {
    document.addEventListener("keydown", (e) => {
      // Pressing "/" focuses search input if not in another text control
      if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
        const queryInput = document.getElementById("query-input");
        if (queryInput) {
          e.preventDefault();
          queryInput.focus();
          queryInput.select();
        }
      }

      // Escape blurs or clears search input
      if (e.key === "Escape" && document.activeElement.id === "query-input") {
        document.activeElement.blur();
      }
    });
  }

  /* ==========================================================================
     Helper Utilities
     ========================================================================== */

  function formatBytes(bytes, decimals = 1) {
    if (!bytes || bytes === 0) return "0 Bytes";
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + " " + sizes[i];
  }

})();
