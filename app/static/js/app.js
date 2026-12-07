document.addEventListener("DOMContentLoaded", () => {
    const form = document.querySelector("[data-detection-form]");
    const fileInput = document.querySelector("#image-files");
    const fileList = document.querySelector("#file-list");
    const uploadZone = document.querySelector("#upload-zone");
    const confidence = document.querySelector("#confidence");
    const confidenceValue = document.querySelector("#confidence-value");

    if (form) {
        form.addEventListener("submit", () => {
            const button = form.querySelector("button[type='submit']");
            button.disabled = true;
            button.querySelector(".button-label").textContent = "Running detection…";
            button.querySelector(".spinner").classList.remove("hidden");
        });
    }

    if (fileInput && fileList) {
        const showFiles = (files) => {
            fileList.textContent = files.length
                ? Array.from(files, (file) => file.name).join(", ")
                : "JPG, JPEG, or PNG · select one or more images";
        };
        fileInput.addEventListener("change", () => showFiles(fileInput.files));

        ["dragenter", "dragover"].forEach((eventName) => {
            uploadZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                uploadZone.classList.add("is-dragging");
            });
        });
        ["dragleave", "drop"].forEach((eventName) => {
            uploadZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                uploadZone.classList.remove("is-dragging");
            });
        });
        uploadZone.addEventListener("drop", (event) => {
            if (event.dataTransfer.files.length) {
                fileInput.files = event.dataTransfer.files;
                showFiles(fileInput.files);
            }
        });
    }

    if (confidence && confidenceValue) {
        confidence.addEventListener("input", () => {
            confidenceValue.textContent = Number(confidence.value).toFixed(2);
        });
    }

    const dialog = document.querySelector("#image-dialog");
    if (dialog) {
        const dialogImage = dialog.querySelector("img");
        const closeButton = dialog.querySelector(".dialog-close");
        document.querySelectorAll("[data-zoom-src]").forEach((button) => {
            button.addEventListener("click", () => {
                dialogImage.src = button.dataset.zoomSrc;
                dialog.showModal();
            });
        });
        document.querySelectorAll(".zoomable").forEach((image) => {
            image.addEventListener("click", () => {
                dialogImage.src = image.src;
                dialog.showModal();
            });
        });
        closeButton.addEventListener("click", () => dialog.close());
        dialog.addEventListener("click", (event) => {
            if (event.target === dialog) dialog.close();
        });
    }
});
