/**
 * Semantic Retrieval Engine - Frontend Interactivity
 */

document.addEventListener("DOMContentLoaded", () => {
  setupDragAndDrop();
  setupSearchForm();
});

// Switch between Document Search mode and Direct Sentence mode
function switchMode(mode) {
  const docSection = document.getElementById("section-doc-mode");
  const directSection = document.getElementById("section-direct-mode");
  const tabDoc = document.getElementById("tab-doc-search");
  const tabDirect = document.getElementById("tab-direct-search");

  if (mode === "direct") {
    docSection.style.display = "none";
    directSection.style.display = "block";
    tabDoc.classList.remove("active");
    tabDirect.classList.add("active");
  } else {
    docSection.style.display = "block";
    directSection.style.display = "none";
    tabDoc.classList.add("active");
    tabDirect.classList.remove("active");
  }
}

// Handle file selection from the file input
function handleFileSelect(input) {
  const fileNameDisplay = document.getElementById("selected-filename-display");
  const uploadBtn = document.getElementById("upload-btn");

  if (input.files && input.files[0]) {
    const file = input.files[0];
    fileNameDisplay.textContent = `Selected: ${file.name} (${formatBytes(file.size)})`;
    fileNameDisplay.style.display = "inline-block";
    uploadBtn.style.display = "inline-block";
  } else {
    fileNameDisplay.style.display = "none";
    uploadBtn.style.display = "none";
  }
}

// Drag and drop event listeners
function setupDragAndDrop() {
  const dropZone = document.getElementById("upload-form");
  const fileInput = document.getElementById("file-input");

  if (!dropZone || !fileInput) return;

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
    const files = dt.files;
    if (files.length) {
      fileInput.files = files;
      handleFileSelect(fileInput);
    }
  }, false);
}

// Setup search form with loading state feedback
function setupSearchForm() {
  const searchForm = document.getElementById("search-form");
  const searchBtn = document.getElementById("search-button");

  if (!searchForm || !searchBtn) return;

  searchForm.addEventListener("submit", () => {
    searchBtn.setAttribute("disabled", "true");
    const btnText = searchBtn.querySelector(".btn-text");
    if (btnText) {
      btnText.textContent = "Retrieving...";
    }
  });
}

function formatBytes(bytes, decimals = 1) {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ["Bytes", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + " " + sizes[i];
}
