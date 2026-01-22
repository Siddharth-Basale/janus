import { useEffect, useRef } from "react";
import config from "../config/config";

interface CameraAnalyzerProps {
    localStream: MediaStream | null;
    sessionId: string;
    onGazeData?: (data: any) => void;
}

const CameraAnalyzer = ({ localStream, sessionId, onGazeData }: CameraAnalyzerProps) => {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const frameIntervalRef = useRef<number | null>(null);
    const isProcessingRef = useRef(false);

    // Frame processing configuration (8 FPS = ~125ms per frame)
    const FRAME_INTERVAL_MS = 125;
    const MAX_FRAME_WIDTH = 640;
    const MAX_FRAME_HEIGHT = 480;
    const JPEG_QUALITY = 0.7;

    const captureAndSendFrame = async () => {
        if (!videoRef.current || !canvasRef.current || !localStream || isProcessingRef.current) {
            return;
        }

        const video = videoRef.current;
        const canvas = canvasRef.current;

        // Check if video is ready
        if (video.readyState !== video.HAVE_ENOUGH_DATA) {
            return;
        }

        isProcessingRef.current = true;

        try {
            // Set canvas dimensions (resize if needed)
            const videoWidth = video.videoWidth;
            const videoHeight = video.videoHeight;

            if (videoWidth === 0 || videoHeight === 0) {
                isProcessingRef.current = false;
                return;
            }

            // Calculate scaling to fit max dimensions
            let canvasWidth = videoWidth;
            let canvasHeight = videoHeight;

            if (canvasWidth > MAX_FRAME_WIDTH || canvasHeight > MAX_FRAME_HEIGHT) {
                const scale = Math.min(MAX_FRAME_WIDTH / canvasWidth, MAX_FRAME_HEIGHT / canvasHeight);
                canvasWidth = Math.floor(canvasWidth * scale);
                canvasHeight = Math.floor(canvasHeight * scale);
            }

            canvas.width = canvasWidth;
            canvas.height = canvasHeight;

            // Draw video frame to canvas
            const ctx = canvas.getContext("2d");
            if (!ctx) {
                isProcessingRef.current = false;
                return;
            }

            ctx.drawImage(video, 0, 0, canvasWidth, canvasHeight);

            // Convert to base64 JPEG
            const base64Image = canvas.toDataURL("image/jpeg", JPEG_QUALITY);
            // Remove data URL prefix
            const base64Data = base64Image.split(",")[1];

            // Send to Python backend
            try {
                const response = await fetch(`${config.pythonApiUrl}/process-frame`, {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({
                        session_id: sessionId,
                        frame_data: base64Data,
                        timestamp: Date.now() / 1000,
                    }),
                });

                if (response.ok) {
                    const data = await response.json();
                    // Pass gaze data to parent component
                    if (onGazeData) {
                        onGazeData(data);
                    }
                } else {
                    console.error("[CameraAnalyzer] Error processing frame:", response.statusText);
                }
            } catch (error) {
                console.error("[CameraAnalyzer] Error sending frame:", error);
            }
        } catch (error) {
            console.error("[CameraAnalyzer] Error capturing frame:", error);
        } finally {
            isProcessingRef.current = false;
        }
    };

    useEffect(() => {
        if (!localStream) return;

        // Get video track from stream
        const videoTrack = localStream.getVideoTracks()[0];
        if (!videoTrack) {
            console.error("[CameraAnalyzer] No video track found in stream");
            return;
        }

        // Create a hidden video element to capture frames
        const video = document.createElement("video");
        video.autoplay = true;
        video.playsInline = true;
        video.srcObject = localStream;
        videoRef.current = video;

        // Create a hidden canvas for frame capture
        const canvas = document.createElement("canvas");
        canvasRef.current = canvas;

        // Wait for video to be ready
        video.onloadedmetadata = () => {
            video.play().catch((err) => {
                console.error("[CameraAnalyzer] Error playing video:", err);
            });
        };

        // Start frame capture interval
        frameIntervalRef.current = window.setInterval(() => {
            captureAndSendFrame();
        }, FRAME_INTERVAL_MS);

        console.log("[CameraAnalyzer] Started frame capture for session:", sessionId);

        return () => {
            // Cleanup
            if (frameIntervalRef.current !== null) {
                clearInterval(frameIntervalRef.current);
                frameIntervalRef.current = null;
            }

            if (video.srcObject) {
                const tracks = (video.srcObject as MediaStream).getTracks();
                tracks.forEach((track) => track.stop());
                video.srcObject = null;
            }

            console.log("[CameraAnalyzer] Stopped frame capture");
        };
    }, [localStream, sessionId, onGazeData]);

    // This component doesn't render anything visible
    return null;
};

export default CameraAnalyzer;
