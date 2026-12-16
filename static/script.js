document.addEventListener("DOMContentLoaded", function () {
    // 1. Auto-show Bootstrap Toast notifications
    const toastElements = document.querySelectorAll(".app-toast");
    toastElements.forEach(function (toastEl) {
        if (typeof bootstrap !== "undefined" && bootstrap.Toast) {
            const toast = new bootstrap.Toast(toastEl, { delay: 4500 });
            toast.show();
        }
    });

    // 2. Animated stat counters on Home & Dashboards
    const counterElements = document.querySelectorAll("[data-count-target]");
    counterElements.forEach(function (el) {
        const target = parseFloat(el.getAttribute("data-count-target"));
        if (isNaN(target) || target <= 0) return;
        const suffix = el.getAttribute("data-count-suffix") || "";
        const isDecimal = String(target).includes(".");
        const duration = 700;
        const start = performance.now();

        function step(now) {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = target * eased;
            el.textContent = (isDecimal ? current.toFixed(1) : Math.round(current)) + suffix;
            if (progress < 1) {
                requestAnimationFrame(step);
            } else {
                el.textContent = target + suffix;
            }
        }
        requestAnimationFrame(step);
    });

    // 3. Animate SVG circular rings on load
    const ringFills = document.querySelectorAll(".circular-ring-fill[data-percent]");
    ringFills.forEach(function (circle) {
        const radius = parseFloat(circle.getAttribute("r")) || 54;
        const circumference = 2 * Math.PI * radius;
        const pct = Math.max(0, Math.min(100, parseFloat(circle.getAttribute("data-percent")) || 0));
        circle.style.strokeDasharray = `${circumference}`;
        circle.style.strokeDashoffset = `${circumference}`;
        requestAnimationFrame(function () {
            const offset = circumference - (pct / 100) * circumference;
            circle.style.strokeDashoffset = `${offset}`;
        });
    });

    // 4. Interactive drag-and-drop file upload + preview + upload progress state
    const dropzone = document.getElementById("resumeDropzone");
    const fileInput = document.getElementById("resumeFileInput");
    const fileNameLabel = document.getElementById("selectedFileName");
    const filePreviewBox = document.getElementById("filePreviewBox");
    const previewFileExt = document.getElementById("previewFileExt");
    const previewFileSize = document.getElementById("previewFileSize");
    const uploadForm = document.getElementById("resumeUploadForm");
    const uploadProgressWrap = document.getElementById("uploadProgressWrap");
    const uploadProgressBar = document.getElementById("uploadProgressBar");
    const uploadSubmitBtn = document.getElementById("uploadSubmitBtn");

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
                updateFilePreview(event.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files.length > 0) {
                updateFilePreview(fileInput.files[0]);
            }
        });
    }

    function updateFilePreview(file) {
        const sizeKB = (file.size / 1024).toFixed(1);
        const ext = file.name.split(".").pop().toUpperCase();
        if (fileNameLabel) {
            fileNameLabel.textContent = file.name;
            fileNameLabel.classList.remove("text-muted");
            fileNameLabel.classList.add("text-primary", "fw-semibold");
        }
        if (filePreviewBox) {
            filePreviewBox.classList.remove("d-none");
        }
        if (previewFileExt) {
            previewFileExt.textContent = ext;
        }
        if (previewFileSize) {
            previewFileSize.textContent = `${sizeKB} KB`;
        }
    }

    if (uploadForm && fileInput) {
        uploadForm.addEventListener("submit", function () {
            if (!fileInput.files || fileInput.files.length === 0) return;
            if (uploadProgressWrap) uploadProgressWrap.classList.remove("d-none");
            if (uploadSubmitBtn) {
                uploadSubmitBtn.disabled = true;
                uploadSubmitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing Resume with AI...';
            }
            if (uploadProgressBar) {
                let width = 20;
                const timer = setInterval(function () {
                    width = Math.min(92, width + 12);
                    uploadProgressBar.style.width = width + "%";
                    if (width >= 92) clearInterval(timer);
                }, 220);
            }
        });
    }

    // 5. Bootstrap client-side form validation feedback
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
