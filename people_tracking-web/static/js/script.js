// static/js/script.js

document.addEventListener("DOMContentLoaded", function () {
    const stopBtn = document.getElementById("stop-btn");
    const videoStream = document.getElementById("video-stream");

    // When "Stop" button is clicked, send request to stop webcam
    if (stopBtn) {
        stopBtn.addEventListener("click", function () {
            fetch("/stop", { method: "POST" })
                .then(response => response.json())
                .then(data => {
                    console.log(data.message);
                    // Optionally hide the video when stopped
                    videoStream.style.display = "none";
                    stopBtn.disabled = true;
                })
                .catch(err => console.error("Error stopping stream:", err));
        });
    }
});
