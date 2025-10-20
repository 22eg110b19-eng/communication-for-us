let videoStream;
let predictionInterval;

async function startASL() {
    document.getElementById("asl-section").style.display = "block";

    const video = document.getElementById("webcam");
    videoStream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = videoStream;

    // Send frames every 500ms to backend
    predictionInterval = setInterval(async () => {
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(video, 0, 0);

        const dataUrl = canvas.toDataURL("image/jpeg");

        let response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: dataUrl })
        });

        let result = await response.json();
        document.getElementById("asl-output").innerText = "Prediction: " + result.prediction;
    }, 500);
}

function stopASL() {
    clearInterval(predictionInterval);
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
    }
    document.getElementById("asl-section").style.display = "none";
}
