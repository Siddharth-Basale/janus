import { useEffect, useState, useRef } from "react";
import ReactMarkdown from "react-markdown";
import config from "../config/config";

interface InterviewAssistantProps {
    localStream: MediaStream | null;
    userName: string;
    socketId?: string | null;
}

interface Transcription {
    id: number;
    transcript: string;
    sender: string;
    senderName: string;
    timestamp: string;
    socketId: string | null;
}

const InterviewAssistant = ({ localStream, userName, socketId }: InterviewAssistantProps) => {
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [currentQuestion, setCurrentQuestion] = useState("");
    const [evaluationScore, setEvaluationScore] = useState("");
    const [previousAnalysis, setPreviousAnalysis] = useState("");
    const [nextQuestion, setNextQuestion] = useState("");
    const [expectedAnswer, setExpectedAnswer] = useState("");
    const [allTranscriptions, setAllTranscriptions] = useState<Transcription[]>([]);
    const pollingIntervalRef = useRef<number | null>(null);

    // Function to fetch transcriptions
    const fetchTranscriptions = async () => {
        try {
            const response = await fetch(`${config.nodeApiUrl}/api/transcriptions/all`);
            const data = await response.json();
            setAllTranscriptions(data);
        } catch (error) {
            console.error("[InterviewAssistant] Error fetching transcriptions:", error);
        }
    };

    // Extract sections from markdown text
    const extractSections = (markdownText: string) => {
        const sections: Record<string, string> = {};

        const currentQuestionMatch = markdownText.match(/## Current Question\s+([\s\S]*?)(?=## |$)/i);
        const evaluationScoreMatch = markdownText.match(/## Evaluation Score\s+([\s\S]*?)(?=## |$)/i);
        const expectedAnswerMatch = markdownText.match(/## Expected Answer\s+([\s\S]*?)(?=## |$)/i);
        const evaluationSummaryMatch = markdownText.match(/## Evaluation Summary\s+([\s\S]*?)(?=## |$)/i);
        const followUpMatch = markdownText.match(/## Follow-up Questions\s+([\s\S]*?)(?=## |$)/i);

        if (currentQuestionMatch) sections.currentQuestion = currentQuestionMatch[1].trim();
        if (evaluationScoreMatch) sections.evaluationScore = evaluationScoreMatch[1].trim();
        if (expectedAnswerMatch) sections.expectedAnswer = expectedAnswerMatch[1].trim();
        if (evaluationSummaryMatch) sections.evaluationSummary = evaluationSummaryMatch[1].trim();
        if (followUpMatch) sections.followUpQuestions = followUpMatch[1].trim();

        return sections;
    };

    const analyzeResponse = async () => {
        if (allTranscriptions.length === 0) {
            console.warn("[InterviewAssistant] No transcriptions to analyze");
            return;
        }

        const sessionId = socketId || userName || "interviewer";
        const conversationPayload = allTranscriptions.map((item) => ({
            role: item.sender || "unknown",
            speaker: item.senderName || item.sender || "Participant",
            content: item.transcript,
            timestamp: item.timestamp,
        }));

        setIsAnalyzing(true);

        try {
            const response = await fetch(`${config.pythonApiUrl}/analyze`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({
                    session_id: sessionId,
                    conversation: conversationPayload,
                }),
            });

            const data = await response.json();

            if (data.error) {
                console.error("[InterviewAssistant] Analysis error:", data.error);
                return;
            }

            const analysisText = data.analysis || "";
            const sections = extractSections(analysisText);

            // Update state with extracted content
            if (sections.currentQuestion) {
                setCurrentQuestion(sections.currentQuestion);
            }
            if (sections.evaluationScore) {
                setEvaluationScore(sections.evaluationScore);
            }
            if (sections.expectedAnswer) {
                setExpectedAnswer(sections.expectedAnswer);
            }
            if (sections.evaluationSummary) {
                setPreviousAnalysis(sections.evaluationSummary);
            }
            if (sections.followUpQuestions) {
                setNextQuestion(sections.followUpQuestions);
            }
        } catch (error) {
            console.error("[InterviewAssistant] Error analyzing response:", error);
        } finally {
            setIsAnalyzing(false);
        }
    };

    const resetInterview = async () => {
        try {
            const sessionId = socketId || userName || "interviewer";

            // Clear local state
            setCurrentQuestion("");
            setEvaluationScore("");
            setExpectedAnswer("");
            setPreviousAnalysis("");
            setNextQuestion("");
            setAllTranscriptions([]);

            // Clear backend transcripts
            await fetch(`${config.nodeApiUrl}/api/transcriptions/clear`, {
                method: "POST",
            });

            // Reset Python backend
            await fetch(`${config.pythonApiUrl}/reset`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ session_id: sessionId }),
            });
        } catch (error) {
            console.error("[InterviewAssistant] Error resetting interview:", error);
        }
    };

    // Set up polling interval for fetching transcriptions
    useEffect(() => {
        fetchTranscriptions();
        pollingIntervalRef.current = window.setInterval(fetchTranscriptions, 3000); // every 3 seconds

        return () => {
            if (pollingIntervalRef.current !== null) {
                clearInterval(pollingIntervalRef.current);
            }
        };
    }, []);

    return (
        <div className="interview-assistant">
            <div className="assistant-header">
                <h3>Interview Assistant</h3>
                <div className="assistant-actions">
                    <button onClick={analyzeResponse} disabled={isAnalyzing || allTranscriptions.length === 0}>
                        {isAnalyzing ? "Analyzing..." : "Analyze Response"}
                    </button>
                    <button onClick={resetInterview} className="reset-button">
                        Reset
                    </button>
                </div>
            </div>

            <div className="assistant-content">
                {/* Current Question */}
                {currentQuestion && (
                    <div className="section-card">
                        <h4>Current Question</h4>
                        <div className="section-content">
                            <ReactMarkdown>{currentQuestion}</ReactMarkdown>
                        </div>
                    </div>
                )}

                {/* Evaluation Score */}
                {evaluationScore && (
                    <div className="section-card score-card">
                        <h4>Evaluation Score</h4>
                        <div className="section-content">
                            <div className="score-display">{evaluationScore}</div>
                        </div>
                    </div>
                )}

                {/* Expected Answer */}
                {expectedAnswer && (
                    <div className="section-card">
                        <h4>Expected Answer</h4>
                        <div className="section-content">
                            <ReactMarkdown>{expectedAnswer}</ReactMarkdown>
                        </div>
                    </div>
                )}

                {/* Analysis */}
                {previousAnalysis && (
                    <div className="section-card">
                        <h4>Analysis</h4>
                        <div className="section-content">
                            <ReactMarkdown>{previousAnalysis}</ReactMarkdown>
                        </div>
                    </div>
                )}

                {/* Follow-up Questions */}
                {nextQuestion && (
                    <div className="section-card">
                        <h4>Follow-up Questions</h4>
                        <div className="section-content">
                            <ReactMarkdown>{nextQuestion}</ReactMarkdown>
                        </div>
                    </div>
                )}

                {/* Transcriptions List */}
                {allTranscriptions.length > 0 && (
                    <div className="section-card transcriptions-card">
                        <div className="transcriptions-header">
                            <h4>Live Transcriptions ({allTranscriptions.length})</h4>
                            <span className="transcription-badge">{allTranscriptions.length} messages</span>
                        </div>
                        <div className="transcriptions-list">
                            {allTranscriptions.map((item) => {
                                const isInterviewer = item.sender?.toLowerCase() === 'interviewer';
                                const isCandidate = item.sender?.toLowerCase() === 'candidate';
                                return (
                                    <div 
                                        key={item.id} 
                                        className={`transcription-item ${isInterviewer ? 'interviewer' : isCandidate ? 'candidate' : ''}`}
                                    >
                                        <div className="transcription-header">
                                            <span className="transcription-sender">
                                                {isInterviewer ? '👔' : isCandidate ? '👤' : '💬'} {item.senderName}
                                            </span>
                                            <span className="transcription-time">
                                                {new Date(item.timestamp).toLocaleTimeString([], { 
                                                    hour: '2-digit', 
                                                    minute: '2-digit',
                                                    second: '2-digit'
                                                })}
                                            </span>
                                        </div>
                                        <div className="transcription-text">{item.transcript}</div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                )}
            </div>

            <style>{`
                .interview-assistant {
                    background: rgba(30, 41, 59, 0.95);
                    border: 1px solid rgba(255, 255, 255, 0.1);
                    border-radius: 12px;
                    padding: 20px;
                    margin: 16px;
                    max-height: 80vh;
                    overflow-y: auto;
                    color: #fff;
                }

                .assistant-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 20px;
                    padding-bottom: 16px;
                    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
                }

                .assistant-header h3 {
                    margin: 0;
                    font-size: 20px;
                    font-weight: 600;
                }

                .assistant-actions {
                    display: flex;
                    gap: 8px;
                }

                .assistant-actions button {
                    padding: 8px 16px;
                    border: none;
                    border-radius: 6px;
                    background: #3b82f6;
                    color: #fff;
                    font-weight: 500;
                    cursor: pointer;
                    transition: background 0.2s;
                }

                .assistant-actions button:hover:not(:disabled) {
                    background: #2563eb;
                }

                .assistant-actions button:disabled {
                    background: #6b7280;
                    cursor: not-allowed;
                }

                .assistant-actions .reset-button {
                    background: #ef4444;
                }

                .assistant-actions .reset-button:hover {
                    background: #dc2626;
                }

                .assistant-content {
                    display: flex;
                    flex-direction: column;
                    gap: 16px;
                }

                .section-card {
                    background: rgba(255, 255, 255, 0.05);
                    border: 1px solid rgba(255, 255, 255, 0.1);
                    border-radius: 8px;
                    padding: 16px;
                }

                .section-card h4 {
                    margin: 0 0 12px 0;
                    font-size: 16px;
                    font-weight: 600;
                    color: #e2e8f0;
                }

                .section-content {
                    color: #cbd5e1;
                    line-height: 1.6;
                }

                .score-card {
                    background: rgba(16, 185, 129, 0.1);
                    border-color: rgba(16, 185, 129, 0.3);
                }

                .score-display {
                    font-size: 24px;
                    font-weight: 700;
                    color: #10b981;
                }

                .transcriptions-card {
                    max-height: 400px;
                    overflow-y: auto;
                }

                .transcriptions-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 12px;
                }

                .transcription-badge {
                    font-size: 12px;
                    padding: 4px 10px;
                    background: rgba(59, 130, 246, 0.2);
                    border-radius: 12px;
                    color: #93c5fd;
                }

                .transcriptions-list {
                    display: flex;
                    flex-direction: column;
                    gap: 12px;
                }

                .transcription-item {
                    padding: 12px;
                    background: rgba(255, 255, 255, 0.05);
                    border-radius: 8px;
                    border-left: 3px solid rgba(255, 255, 255, 0.2);
                    transition: all 0.2s;
                }

                .transcription-item:hover {
                    background: rgba(255, 255, 255, 0.08);
                    border-left-color: rgba(255, 255, 255, 0.4);
                }

                .transcription-item.interviewer {
                    border-left-color: #3b82f6;
                    background: rgba(59, 130, 246, 0.08);
                }

                .transcription-item.candidate {
                    border-left-color: #f59e0b;
                    background: rgba(245, 158, 11, 0.08);
                }

                .transcription-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 6px;
                }

                .transcription-sender {
                    font-weight: 600;
                    color: #e2e8f0;
                    font-size: 13px;
                }

                .transcription-time {
                    font-size: 11px;
                    color: #9ca3af;
                }

                .transcription-text {
                    color: #d1d5db;
                    line-height: 1.5;
                    font-size: 14px;
                }

                /* Markdown styling */
                .section-content h1,
                .section-content h2,
                .section-content h3 {
                    color: #e2e8f0;
                    margin-top: 16px;
                    margin-bottom: 8px;
                }

                .section-content p {
                    margin: 8px 0;
                }

                .section-content ul,
                .section-content ol {
                    margin: 8px 0;
                    padding-left: 24px;
                }

                .section-content li {
                    margin: 4px 0;
                }

                .section-content code {
                    background: rgba(0, 0, 0, 0.3);
                    padding: 2px 6px;
                    border-radius: 4px;
                    font-family: monospace;
                    font-size: 0.9em;
                }
            `}</style>
        </div>
    );
};

export default InterviewAssistant;
