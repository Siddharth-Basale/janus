import { useState, useEffect, useRef } from "react";
import config from "../config/config";

interface GazeData {
    gaze_on_screen_percentage: number;
    status: string;
    gaze_direction: string;
    calibrated: boolean;
    smooth_score: number;
    reading_detected: boolean;
    reading_confidence: number;
}

interface GazeTrackingDisplayProps {
    gazeData: GazeData | null;
    candidateSessionId?: string;
}

const GazeTrackingDisplay = ({ gazeData, candidateSessionId }: GazeTrackingDisplayProps) => {
    const [displayData, setDisplayData] = useState<GazeData | null>(gazeData);
    const pollingIntervalRef = useRef<number | null>(null);

    // Poll for gaze data from Python backend if candidateSessionId is provided
    useEffect(() => {
        if (candidateSessionId) {
            const fetchGazeData = async () => {
                try {
                    const response = await fetch(`${config.pythonApiUrl}/gaze-data/${candidateSessionId}`);
                    if (response.ok) {
                        const data = await response.json();
                        setDisplayData(data);
                    } else if (response.status !== 404) {
                        // 404 is expected if candidate hasn't started sending frames yet
                        console.error("[GazeTrackingDisplay] Error fetching gaze data:", response.statusText);
                    }
                } catch (error) {
                    // Silently fail if backend is not available
                    console.debug("[GazeTrackingDisplay] Could not fetch gaze data:", error);
                }
            };

            // Poll every 500ms for real-time updates
            fetchGazeData(); // Initial fetch
            pollingIntervalRef.current = window.setInterval(fetchGazeData, 500);

            return () => {
                if (pollingIntervalRef.current !== null) {
                    clearInterval(pollingIntervalRef.current);
                }
            };
        }
    }, [candidateSessionId]);

    useEffect(() => {
        if (gazeData) {
            setDisplayData(gazeData);
        }
    }, [gazeData]);

    if (!displayData) {
        return (
            <div className="gaze-tracking-display">
                <div className="gaze-header">
                    <h3>Gaze Tracking</h3>
                    <span className="status-badge waiting">Waiting for data...</span>
                </div>
            </div>
        );
    }

    const getStatusColor = (status: string) => {
        switch (status) {
            case "FOCUSED":
                return "emerald";
            case "PARTIAL":
                return "amber";
            case "DISTRACTED":
                return "orange";
            case "OFF_SCREEN":
                return "red";
            case "NO_FACE":
                return "gray";
            default:
                return "gray";
        }
    };

    const getStatusLabel = (status: string) => {
        switch (status) {
            case "FOCUSED":
                return "Focused";
            case "PARTIAL":
                return "Partially Focused";
            case "DISTRACTED":
                return "Distracted";
            case "OFF_SCREEN":
                return "Off Screen";
            case "NO_FACE":
                return "No Face Detected";
            default:
                return status;
        }
    };

    const statusColor = getStatusColor(displayData.status);
    const statusLabel = getStatusLabel(displayData.status);

    return (
        <div className="gaze-tracking-display">
            <div className="gaze-header">
                <h3>Gaze Tracking</h3>
                <span className={`status-badge ${statusColor}`}>{statusLabel}</span>
            </div>

            <div className="gaze-metrics">
                {/* Gaze on Screen Percentage */}
                <div className="metric-item">
                    <div className="metric-label">
                        <span>Focus Level</span>
                        <span className="metric-value">{displayData.gaze_on_screen_percentage}%</span>
                    </div>
                    <div className="progress-bar-container">
                        <div
                            className={`progress-bar ${statusColor}`}
                            style={{ width: `${displayData.gaze_on_screen_percentage}%` }}
                        />
                    </div>
                </div>

                {/* Gaze Direction */}
                <div className="metric-item">
                    <div className="metric-label">
                        <span>Gaze Direction</span>
                        <span className="metric-value direction">{displayData.gaze_direction}</span>
                    </div>
                </div>

                {/* Reading Detection */}
                {displayData.reading_detected && (
                    <div className="metric-item reading-alert">
                        <div className="metric-label">
                            <span>⚠️ Reading Detected</span>
                            <span className="metric-value">
                                {(displayData.reading_confidence * 100).toFixed(0)}% confidence
                            </span>
                        </div>
                    </div>
                )}

                {/* Calibration Status */}
                {!displayData.calibrated && (
                    <div className="metric-item calibration-info">
                        <span className="calibration-text">Calibrating... (3 seconds)</span>
                    </div>
                )}
            </div>

            <style>{`
                .gaze-tracking-display {
                    background: rgba(255, 255, 255, 0.05);
                    border: 1px solid rgba(255, 255, 255, 0.1);
                    border-radius: 8px;
                    padding: 16px;
                    margin: 16px 0;
                }

                .gaze-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 16px;
                }

                .gaze-header h3 {
                    margin: 0;
                    font-size: 16px;
                    font-weight: 600;
                    color: #fff;
                }

                .status-badge {
                    padding: 4px 12px;
                    border-radius: 12px;
                    font-size: 12px;
                    font-weight: 500;
                    text-transform: uppercase;
                }

                .status-badge.emerald {
                    background: #10b981;
                    color: #fff;
                }

                .status-badge.amber {
                    background: #f59e0b;
                    color: #fff;
                }

                .status-badge.orange {
                    background: #f97316;
                    color: #fff;
                }

                .status-badge.red {
                    background: #ef4444;
                    color: #fff;
                }

                .status-badge.gray {
                    background: #6b7280;
                    color: #fff;
                }

                .status-badge.waiting {
                    background: #374151;
                    color: #9ca3af;
                }

                .gaze-metrics {
                    display: flex;
                    flex-direction: column;
                    gap: 12px;
                }

                .metric-item {
                    display: flex;
                    flex-direction: column;
                    gap: 8px;
                }

                .metric-label {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    font-size: 14px;
                    color: #d1d5db;
                }

                .metric-value {
                    font-weight: 600;
                    color: #fff;
                }

                .metric-value.direction {
                    text-transform: capitalize;
                    font-size: 12px;
                    color: #9ca3af;
                }

                .progress-bar-container {
                    width: 100%;
                    height: 8px;
                    background: rgba(255, 255, 255, 0.1);
                    border-radius: 4px;
                    overflow: hidden;
                }

                .progress-bar {
                    height: 100%;
                    transition: width 0.3s ease;
                    border-radius: 4px;
                }

                .progress-bar.emerald {
                    background: #10b981;
                }

                .progress-bar.amber {
                    background: #f59e0b;
                }

                .progress-bar.orange {
                    background: #f97316;
                }

                .progress-bar.red {
                    background: #ef4444;
                }

                .reading-alert {
                    background: rgba(239, 68, 68, 0.1);
                    border: 1px solid rgba(239, 68, 68, 0.3);
                    border-radius: 6px;
                    padding: 12px;
                }

                .calibration-info {
                    text-align: center;
                    padding: 8px;
                    background: rgba(59, 130, 246, 0.1);
                    border-radius: 6px;
                }

                .calibration-text {
                    font-size: 12px;
                    color: #60a5fa;
                }
            `}</style>
        </div>
    );
};

export default GazeTrackingDisplay;
