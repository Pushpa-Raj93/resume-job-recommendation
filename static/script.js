document.addEventListener("DOMContentLoaded", function () {
    // Interactive drag-and-drop file upload enhancement
    const dropzone = document.getElementById("resumeDropzone");
    const fileInput = document.getElementById("resumeFileInput");
    const fileNameLabel = document.getElementById("selectedFileName");

    if (dropzone && fileInput) {
        dropzone.addEventListener("click", function () {
            fileInput.click();
        });

        dropzone.addEventListener("dragover", function (event) {
            event.preventDefault();
            dropzone.classList.add("dragover");
        });

        dropzone.addEventListener("dragleave", function () {
            dropzone.classList.remove("dragover");
        });

        dropzone.addEventListener("drop", function (event) {
            event.preventDefault();
            dropzone.classList.remove("dragover");
            if (event.dataTransfer && event.dataTransfer.files.length > 0) {
                fileInput.files = event.dataTransfer.files;
                updateFileLabel(event.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files.length > 0) {
                updateFileLabel(fileInput.files[0]);
            }
        });
    }

    function updateFileLabel(file) {
        if (!fileNameLabel) return;
        const sizeKB = (file.size / 1024).toFixed(1);
        fileNameLabel.textContent = `Selected: ${file.name} (${sizeKB} KB)`;
        fileNameLabel.classList.remove("text-muted");
        fileNameLabel.classList.add("text-primary", "fw-semibold");
    }

    // Bootstrap client-side form validation feedback
    const forms = document.querySelectorAll(".needs-validation");
    Array.from(forms).forEach(function (form) {
        form.addEventListener(
            "submit",
            function (event) {
                if (!form.checkValidity()) {
                    event.preventDefault();
                    event.stopPropagation();
                }
                form.classList.add("was-validated");
            },
            false
        );
    });
});
