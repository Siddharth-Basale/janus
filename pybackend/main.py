"""
FastAPI service for AI-powered interview analysis with gaze tracking
Combines LangGraph-powered GPT-4 analysis and MediaPipe gaze tracking
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List, Any
import os
from dotenv import load_dotenv
import time
import re
import logging
import datetime
import sys
import base64
import cv2
import mediapipe as mp
import numpy as np
from collections import deque, Counter
import threading
from typing import Literal
from typing import Annotated, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# Configure logging
class SafeStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            super().emit(record)
        except UnicodeEncodeError:
            try:
                msg = self.format(record)
                safe_msg = msg.encode('ascii', 'replace').decode('ascii')
                stream = self.stream
                stream.write(safe_msg + self.terminator)
                self.flush()
            except Exception:
                self.handleError(record)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler = logging.FileHandler('python_backend.log', encoding='utf-8')
file_handler.setFormatter(formatter)
stream_handler = SafeStreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, stream_handler]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Interview Analysis Service", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client via LangChain
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    logger.error("OPENAI_API_KEY environment variable is not set")
    raise ValueError("OPENAI_API_KEY environment variable is not set")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
logger.info(f"LangChain OpenAI client configured with model '{OPENAI_MODEL}'")

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    temperature=0.3,
    timeout=30,
)

SYSTEM_PROMPT = """You are an AI-powered technical interview evaluator. 
Your task is to analyze candidate responses during technical interviews.

For each response, provide STRICTLY in this format:

## Current Question
[Identify and extract the most recent technical question asked]

## Evaluation Score
[Provide overall score as percentage, e.g., "75%" - be specific with the number]

## Expected Answer
[Bullet points of ideal response content - keep concise]

## Evaluation Summary
- **Accuracy**: [Percentage, e.g., "80%"] - How correct was the answer
- **Completeness**: [Percentage, e.g., "60%"] - How complete was the answer
- **Technical Depth**: [Percentage, e.g., "70%"] - Level of technical understanding shown
- **Key Strengths**: [Brief bullet points]
- **Areas for Improvement**: [Brief bullet points]

## Follow-up Questions
- 2-3 technical questions to probe deeper
- Focus on weak areas or expansion points

Format in markdown. Be professional and constructive. Keep evaluations concise for interviewer's quick review."""

summary_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert meeting summarizer for technical interviews. "
            "Maintain key facts about interviewer questions, candidate answers, and previous AI feedback. "
            "Update the rolling summary with the new events that follow.",
        ),
        (
            "human",
            "Current summary (can be empty):\n{existing_summary}\n\n"
            "New events to incorporate:\n{new_events}\n\n"
            "Return an updated, concise but detailed summary no longer than 250 words.",
        ),
    ]
)
summary_chain = summary_prompt | llm | StrOutputParser()

analysis_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            SYSTEM_PROMPT
            + "\nYou will receive a rolling summary and the latest live transcript. "
            "Use both to ground your analysis. If the summary is empty, rely entirely on the transcript.",
        ),
        (
            "human",
            "Rolling Summary:\n{summary}\n\nLatest Transcript Window:\n{latest_context}\n",
        ),
    ]
)
analysis_chain = analysis_prompt | llm | StrOutputParser()

# ========== ML Gaze Tracking Configuration ==========
# Frame Processing Configuration
FRAME_PROCESSING_FPS = 8
MAX_FRAME_WIDTH = 640
MAX_FRAME_HEIGHT = 480
JPEG_QUALITY = 70

# ML Model Configuration
EAR_BLINK_THRESHOLD = 0.18
BLINK_CONSEC_FRAMES = 2
FACE_DET_CONF = 0.45
EYE_VARIANCE_THRESHOLD = 200.0
EYE_MEAN_DARK = 45.0
GAZE_X_DELTA = 0.04
GAZE_Y_DELTA = 0.003
GAZE_SMOOTH_WINDOW = 3
EYEBALL_RELATIVE_THRESHOLD_X = 0.07
EYEBALL_RELATIVE_THRESHOLD_Y = 0.008
AXIS_EPSILON = 1e-6
VERTICAL_DISTANCE_MULTIPLIER = 1.95
SCORE_SMOOTH = 6
NOISE_SENSITIVITY = 2.0
EYES_CLOSED_SECONDS = 3.0
NO_FACE_SECONDS = 10.0
BLINK_MIN_SEP = 0.35

# Calibration Configuration
CALIB_SECONDS = 3.0

# Reading Detection Configuration
READING_X_THRESHOLD = 0.005  # Minimum x-axis movement to consider (balanced sensitivity)
READING_Y_TOLERANCE = 0.02  # Maximum y-axis movement allowed (error handling)
READING_PATTERN_WINDOW = 20  # Number of recent movements to analyze
READING_MIN_OSCILLATIONS = 3  # Minimum back-and-forth movements to detect reading
READING_MIN_MOVEMENTS = 8  # Minimum total movements in window
READING_MAX_MOVEMENT = 0.06  # Maximum movement to consider (avoid large saccades)
READING_MIN_CONFIDENCE = 0.7  # Minimum confidence score (0-1) to consider as reading
READING_CONSISTENCY_THRESHOLD = 0.6  # Movement consistency threshold

# MediaPipe initialization
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection

face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    max_num_faces=1,
    static_image_mode=False
)
face_detection = mp_face_detection.FaceDetection(
    min_detection_confidence=FACE_DET_CONF
)

# Landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = 468
RIGHT_IRIS = 473
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_OUTER = 362
RIGHT_EYE_INNER = 263

# Per-session state for gaze tracking
session_states: Dict[str, Dict] = {}
state_lock = threading.Lock()

# ========== Pydantic Models ==========
class RoleMessage(BaseModel):
    role: Literal["candidate", "interviewer", "recruiter", "ai", "system", "unknown"] = "unknown"
    speaker: Optional[str] = None
    content: str
    timestamp: Optional[str] = None


class AnalyzeRequest(BaseModel):
    text: Optional[str] = None
    session_id: Optional[str] = "default"
    conversation: Optional[List[RoleMessage]] = None


class AnalyzeResponse(BaseModel):
    analysis: str
    processing_time: float
    previous_analysis: Optional[Dict] = None


class FrameRequest(BaseModel):
    session_id: str
    frame_data: str  # Base64 encoded JPEG
    timestamp: Optional[float] = None


class FrameResponse(BaseModel):
    gaze_on_screen_percentage: int  # 0-100%
    status: str  # FOCUSED, PARTIAL, DISTRACTED, OFF_SCREEN, NO_FACE
    gaze_direction: str  # CENTER, LEFT, RIGHT, UP, DOWN, UNKNOWN, NO_FACE
    calibrated: bool
    smooth_score: int
    reading_detected: bool  # Whether person is reading text
    reading_confidence: float  # Reading confidence score (0.0-1.0)


class ResetRequest(BaseModel):
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    openai_api_key_set: bool
    conversation_history_length: int
    active_sessions: int


# ========== LangGraph Conversation Management ==========
def replace_state(_: Any, new_value: Any):
    """Utility reducer that simply replaces the previous value with the new one."""
    return new_value if new_value is not None else _


class InterviewGraphState(TypedDict, total=False):
    messages: Annotated[List[Dict[str, Any]], replace_state]
    summary: Annotated[str, replace_state]
    analysis: Annotated[str, replace_state]


MAX_MESSAGE_HISTORY = 35
RECENT_MESSAGE_WINDOW = 12

conversation_sessions: Dict[str, Dict[str, Any]] = {}
conversation_lock = threading.Lock()


def default_conversation_state() -> Dict[str, Any]:
    return {
        "messages": [],
        "summary": "",
        "previous_analysis": None,
    }


def format_role_message(message: Dict[str, Any]) -> str:
    """Render a message with explicit speaker role for prompts."""
    role = message.get("role", "unknown").capitalize()
    speaker = message.get("speaker") or role
    timestamp = message.get("timestamp") or "unknown-time"
    content = message.get("content", "")
    return f"[{timestamp}] {speaker} ({role}): {content}"


def build_latest_context(messages: List[Dict[str, Any]]) -> str:
    window = messages[-RECENT_MESSAGE_WINDOW:]
    return "\n".join(format_role_message(msg) for msg in window)


def summarize_state(state: InterviewGraphState) -> InterviewGraphState:
    messages = state.get("messages", [])
    summary = state.get("summary", "")

    if len(messages) <= MAX_MESSAGE_HISTORY:
        return {
            "messages": messages,
            "summary": summary,
        }

    preserved = messages[-RECENT_MESSAGE_WINDOW:]
    to_summarize = messages[:-RECENT_MESSAGE_WINDOW]
    new_events_text = "\n".join(format_role_message(msg) for msg in to_summarize)

    updated_summary = summary_chain.invoke(
        {
            "existing_summary": summary or "No summary yet.",
            "new_events": new_events_text,
        }
    )

    return {
        "messages": preserved,
        "summary": updated_summary,
    }


def analysis_node(state: InterviewGraphState) -> InterviewGraphState:
    summary = state.get("summary", "")
    latest_context = build_latest_context(state.get("messages", []))
    analysis_text = analysis_chain.invoke({"summary": summary, "latest_context": latest_context})
    return {"analysis": analysis_text}


graph = StateGraph(InterviewGraphState)
graph.add_node("summarize", summarize_state)
graph.add_node("analyze", analysis_node)
graph.set_entry_point("summarize")
graph.add_edge("summarize", "analyze")
graph.add_edge("analyze", END)
conversation_graph = graph.compile()


def extract_conversation_messages(payload: AnalyzeRequest) -> List[Dict[str, Any]]:
    """Normalize incoming messages into dictionaries with consistent fields."""
    messages: List[Dict[str, Any]] = []
    iso_now = datetime.datetime.utcnow().isoformat()

    if payload.conversation:
        for item in payload.conversation:
            messages.append(
                {
                    "role": (item.role or "unknown").lower(),
                    "speaker": item.speaker,
                    "content": item.content.strip(),
                    "timestamp": item.timestamp or iso_now,
                }
            )
    elif payload.text:
        messages.append(
            {
                "role": "candidate",
                "speaker": "Candidate",
                "content": payload.text.strip(),
                "timestamp": iso_now,
            }
        )

    return [msg for msg in messages if msg.get("content")]


def get_or_create_session(session_id: Optional[str]) -> Dict[str, Any]:
    key = session_id or "default"
    with conversation_lock:
        if key not in conversation_sessions:
            conversation_sessions[key] = default_conversation_state()
        return conversation_sessions[key]


def update_session_state(session_id: Optional[str], new_state: Dict[str, Any]):
    key = session_id or "default"
    with conversation_lock:
        conversation_sessions[key] = new_state


def parse_analysis_sections(analysis_text: str) -> Dict[str, Optional[str]]:
    sections = {
        "current_question": None,
        "evaluation_score": None,
        "expected_answer": None,
        "evaluation_summary": None,
        "follow_up_questions": None,
    }

    if not analysis_text:
        return sections

    patterns = {
        "current_question": r'## Current Question\s+([\s\S]*?)(?=## |$)',
        "evaluation_score": r'## Evaluation Score\s+([\s\S]*?)(?=## |$)',
        "expected_answer": r'## Expected Answer\s+([\s\S]*?)(?=## |$)',
        "evaluation_summary": r'## Evaluation Summary\s+([\s\S]*?)(?=## |$)',
        "follow_up_questions": r'## Follow-up Questions\s+([\s\S]*?)(?=## |$)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, analysis_text, re.IGNORECASE)
        if match:
            sections[key] = match.group(1).strip()

    return sections

# ========== Gaze Tracking Functions ==========
def get_session_state(session_id: str) -> Dict:
    """Get or create session state"""
    with state_lock:
        if session_id not in session_states:
            session_states[session_id] = {
                'baseline_x': None,
                'baseline_y': None,
                'baseline_rel_x': None,
                'baseline_rel_y': None,
                'calib_x': [],
                'calib_y': [],
                'calib_rel_x': [],
                'calib_rel_y': [],
                'calib_start': None,
                'calibrated': False,
                'score_buf': deque(maxlen=SCORE_SMOOTH),
                'blink_frames': 0,
                'last_blink_time': 0.0,
                'eyes_closed_start': None,
                'no_face_start': None,
                'frame_count': 0,
                'gaze_dir_buf': deque(maxlen=GAZE_SMOOTH_WINDOW),
                # Reading detection buffers
                'x_movement_history': deque(maxlen=READING_PATTERN_WINDOW),  # Store recent x-axis movements
                'last_gaze_x': None,  # Last x position for movement calculation
                'reading_detected': False,  # Current reading status
                'reading_confidence': 0.0,  # Reading confidence score (0.0-1.0)
            }
        return session_states[session_id]

def get_iris_avg(landmarks):
    """Get average iris position"""
    try:
        return (landmarks[LEFT_IRIS].x + landmarks[RIGHT_IRIS].x) / 2.0, \
               (landmarks[LEFT_IRIS].y + landmarks[RIGHT_IRIS].y) / 2.0
    except Exception:
        return None, None

def get_iris_relative_position(landmarks):
    """Calculate iris position relative to eye corners"""
    try:
        left_outer_x = landmarks[LEFT_EYE_OUTER].x
        left_inner_x = landmarks[LEFT_EYE_INNER].x
        left_iris_x = landmarks[LEFT_IRIS].x
        
        right_outer_x = landmarks[RIGHT_EYE_OUTER].x
        right_inner_x = landmarks[RIGHT_EYE_INNER].x
        right_iris_x = landmarks[RIGHT_IRIS].x
        
        left_eye_width = abs(left_inner_x - left_outer_x)
        if left_eye_width > 1e-6:
            left_rel_x = (left_iris_x - left_outer_x) / left_eye_width
        else:
            left_rel_x = 0.5
        
        right_eye_width = abs(right_outer_x - right_inner_x)
        if right_eye_width > 1e-6:
            right_rel_x = (right_outer_x - right_iris_x) / right_eye_width
        else:
            right_rel_x = 0.5
        
        # Mirror the right eye value so both eyes share the same left/right polarity
        mirrored_right_rel_x = 1.0 - right_rel_x
        avg_rel_x = (left_rel_x + mirrored_right_rel_x) / 2.0
        
        try:
            left_top_y = landmarks[159].y
            left_bottom_y = landmarks[145].y
            left_iris_y = landmarks[LEFT_IRIS].y
            left_eye_height = abs(left_bottom_y - left_top_y)
            if left_eye_height > 1e-6:
                left_rel_y = (left_iris_y - left_top_y) / left_eye_height
            else:
                left_rel_y = 0.5
        except:
            left_rel_y = 0.5
        
        try:
            right_top_y = landmarks[386].y
            right_bottom_y = landmarks[374].y
            right_iris_y = landmarks[RIGHT_IRIS].y
            right_eye_height = abs(right_bottom_y - right_top_y)
            if right_eye_height > 1e-6:
                right_rel_y = (right_iris_y - right_top_y) / right_eye_height
            else:
                right_rel_y = 0.5
        except:
            right_rel_y = 0.5
        
        avg_rel_y = (left_rel_y + right_rel_y) / 2.0
        
        return avg_rel_x, avg_rel_y
    except Exception:
        return None, None

def compute_gaze_on_screen_percentage(gaze_distance, max_deviation=0.2):
    """Compute percentage of how much the gaze is on-screen (0-100%)"""
    if gaze_distance is None or gaze_distance < 0:
        return 0
    
    normalized_dist = min(gaze_distance / max_deviation, 1.0)
    percentage = 100.0 * (1.0 - normalized_dist)
    return int(np.clip(percentage, 0, 100))

def detect_reading_pattern(x_movements: deque, y_movement: float) -> float:
    """
    Detect if person is reading by analyzing recursive horizontal movements.
    Uses confidence scoring for more accurate detection.
    
    Args:
        x_movements: Deque of recent x-axis movements (positive = right, negative = left)
        y_movement: Current y-axis movement magnitude (for error handling)
    
    Returns:
        Confidence score (0.0 to 1.0) indicating likelihood of reading
    """
    if len(x_movements) < READING_MIN_MOVEMENTS:
        return 0.0
    
    # Error handling: penalize if y-axis movement is too large
    y_penalty = 1.0
    if abs(y_movement) > READING_Y_TOLERANCE:
        y_penalty = max(0.0, 1.0 - (abs(y_movement) - READING_Y_TOLERANCE) / READING_Y_TOLERANCE)
    
    # Convert deque to list for analysis
    movements = list(x_movements)
    
    # Filter out movements that are too small (noise) or too large (not reading)
    significant_movements = [
        m for m in movements 
        if abs(m) >= READING_X_THRESHOLD and abs(m) <= READING_MAX_MOVEMENT
    ]
    
    if len(significant_movements) < READING_MIN_MOVEMENTS:
        return 0.0
    
    # Calculate movement statistics
    movement_magnitudes = [abs(m) for m in significant_movements]
    avg_magnitude = np.mean(movement_magnitudes)
    std_magnitude = np.std(movement_magnitudes) if len(movement_magnitudes) > 1 else 0.0
    
    # Count direction changes (oscillations)
    oscillations = 0
    last_direction = None
    direction_sequence = []
    
    for movement in significant_movements:
        current_direction = 1 if movement > 0 else -1  # 1 = right, -1 = left
        direction_sequence.append(current_direction)
        
        if last_direction is not None and current_direction != last_direction:
            oscillations += 1
        
        last_direction = current_direction
    
    # Calculate confidence score based on multiple factors
    confidence = 0.0
    
    # Factor 1: Oscillation count (back-and-forth pattern)
    if oscillations >= READING_MIN_OSCILLATIONS:
        oscillation_score = min(1.0, oscillations / (READING_MIN_OSCILLATIONS + 2))
        confidence += oscillation_score * 0.4  # 40% weight
    
    # Factor 2: Movement consistency (reading has relatively consistent movement sizes)
    if avg_magnitude > 0:
        consistency = 1.0 - min(1.0, std_magnitude / (avg_magnitude + AXIS_EPSILON))
        if consistency >= READING_CONSISTENCY_THRESHOLD:
            confidence += consistency * 0.3  # 30% weight
    
    # Factor 3: Movement magnitude (should be in reading range)
    if READING_X_THRESHOLD <= avg_magnitude <= READING_MAX_MOVEMENT:
        magnitude_score = 1.0 - abs(avg_magnitude - (READING_X_THRESHOLD + READING_MAX_MOVEMENT) / 2) / READING_MAX_MOVEMENT
        confidence += magnitude_score * 0.2  # 20% weight
    
    # Factor 4: Direction variation (should have both left and right movements)
    unique_directions = len(set(direction_sequence))
    if unique_directions >= 2:
        direction_score = min(1.0, unique_directions / 2.0)
        confidence += direction_score * 0.1  # 10% weight
    
    # Apply Y-axis penalty
    confidence *= y_penalty
    
    # Require minimum number of significant movements
    if len(significant_movements) < READING_MIN_MOVEMENTS:
        confidence *= 0.5  # Penalize if not enough movements
    
    # Additional check: if we have very few oscillations, heavily penalize
    if oscillations < READING_MIN_OSCILLATIONS - 1:
        confidence *= 0.3
    
    return min(1.0, max(0.0, confidence))

def process_frame(frame_data: bytes, session_id: str) -> Dict:
    """Process a single frame and return gaze tracking results"""
    state = get_session_state(session_id)
    
    # Decode frame
    try:
        nparr = np.frombuffer(frame_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode frame")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid frame data: {str(e)}")
    
    # Resize if needed
    h, w = frame.shape[:2]
    if w > MAX_FRAME_WIDTH or h > MAX_FRAME_HEIGHT:
        scale = min(MAX_FRAME_WIDTH / w, MAX_FRAME_HEIGHT / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        h, w = new_h, new_w
    
    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process with MediaPipe
    det = face_detection.process(rgb)
    mesh = face_mesh.process(rgb)
    
    face_conf = 0.0
    if det.detections:
        face_conf = max([d.score[0] for d in det.detections])
    
    gaze_on_screen_percentage = 0
    gaze_dir = "UNKNOWN"
    gaze_distance = None
    
    state['frame_count'] += 1
    now = time.time()
    vertical_intensity = 0.0
    
    if mesh.multi_face_landmarks and face_conf >= FACE_DET_CONF:
        state['no_face_start'] = None
        
        lm = mesh.multi_face_landmarks[0].landmark
        
        avgx, avgy = get_iris_avg(lm)
        if avgx is not None:
            rel_x, rel_y = get_iris_relative_position(lm)
            
            if not state['calibrated']:
                state['calib_x'].append(avgx)
                state['calib_y'].append(avgy)
                if rel_x is not None and rel_y is not None:
                    state['calib_rel_x'].append(rel_x)
                    state['calib_rel_y'].append(rel_y)
                if state['calib_start'] is None:
                    state['calib_start'] = now
                
                if now - state['calib_start'] >= CALIB_SECONDS and len(state['calib_x']) > 0:
                    state['baseline_x'] = float(np.mean(state['calib_x']))
                    state['baseline_y'] = float(np.mean(state['calib_y']))
                    if len(state['calib_rel_x']) > 0:
                        state['baseline_rel_x'] = float(np.mean(state['calib_rel_x']))
                        state['baseline_rel_y'] = float(np.mean(state['calib_rel_y']))
                    else:
                        state['baseline_rel_x'] = 0.5
                        state['baseline_rel_y'] = 0.5
                    state['calibrated'] = True
                    logger.info(f"Session {session_id} calibrated")
            else:
                if rel_x is None or rel_y is None or state['baseline_rel_x'] is None or state['baseline_rel_y'] is None:
                    dx = avgx - state['baseline_x']
                    dy = avgy - state['baseline_y']
                    vertical_intensity = abs(dy) / (GAZE_Y_DELTA + AXIS_EPSILON)
                    gaze_distance = float(np.sqrt(dx**2 + dy**2))
                    if abs(dx) <= GAZE_X_DELTA and abs(dy) <= GAZE_Y_DELTA:
                        gaze_dir = "CENTER"
                    elif abs(dx) > abs(dy):
                        gaze_dir = "LEFT" if dx < 0 else "RIGHT"
                    else:
                        gaze_dir = "UP" if dy < 0 else "DOWN"
                    
                    # Reading detection for fallback case (when rel_x/rel_y not available)
                    current_x = dx
                    y_movement = abs(dy)
                    
                    if state['last_gaze_x'] is not None:
                        # Calculate the CHANGE in x position (delta between frames)
                        x_delta = current_x - state['last_gaze_x']
                        state['x_movement_history'].append(x_delta)
                        # Detect reading pattern (returns confidence score 0.0-1.0)
                        reading_confidence = detect_reading_pattern(
                            state['x_movement_history'], 
                            y_movement
                        )
                        state['reading_confidence'] = reading_confidence
                        # Only consider it reading if confidence is above threshold
                        state['reading_detected'] = reading_confidence >= READING_MIN_CONFIDENCE
                    state['last_gaze_x'] = current_x
                else:
                    rel_dx = rel_x - state['baseline_rel_x']
                    rel_dy = rel_y - state['baseline_rel_y']
                    
                    abs_dx = avgx - state['baseline_x']
                    abs_dy = avgy - state['baseline_y']
                    
                    combined_dx = 0.7 * rel_dx + 0.3 * abs_dx
                    combined_dy = 0.7 * rel_dy + 0.3 * abs_dy
                    
                    gaze_distance = float(np.sqrt(combined_dx**2 + combined_dy**2))
                    
                    rel_threshold_x = EYEBALL_RELATIVE_THRESHOLD_X
                    rel_threshold_y = EYEBALL_RELATIVE_THRESHOLD_Y
                    vertical_rel_ratio = abs(rel_dy) / (rel_threshold_y + AXIS_EPSILON)
                    combined_y_ratio = abs(combined_dy) / (GAZE_Y_DELTA + AXIS_EPSILON)
                    vertical_intensity = max(vertical_intensity, vertical_rel_ratio, combined_y_ratio)
                    
                    if abs(rel_dx) <= rel_threshold_x and abs(rel_dy) <= rel_threshold_y:
                        if abs(combined_dx) <= GAZE_X_DELTA and abs(combined_dy) <= GAZE_Y_DELTA:
                            gaze_dir = "CENTER"
                        else:
                            x_ratio = abs(combined_dx) / (GAZE_X_DELTA + AXIS_EPSILON)
                            y_ratio = abs(combined_dy) / (GAZE_Y_DELTA + AXIS_EPSILON)
                            if x_ratio > y_ratio:
                                gaze_dir = "LEFT" if combined_dx < 0 else "RIGHT"
                            else:
                                gaze_dir = "UP" if combined_dy < 0 else "DOWN"
                    else:
                        rel_x_ratio = abs(rel_dx) / (rel_threshold_x + AXIS_EPSILON)
                        rel_y_ratio = abs(rel_dy) / (rel_threshold_y + AXIS_EPSILON)
                        if rel_x_ratio > rel_y_ratio:
                            gaze_dir = "LEFT" if rel_dx < 0 else "RIGHT"
                        else:
                            gaze_dir = "UP" if rel_dy < 0 else "DOWN"
                    
                    state['gaze_dir_buf'].append(gaze_dir)
                    
                    if len(state['gaze_dir_buf']) >= 2:
                        most_common = Counter(state['gaze_dir_buf']).most_common(1)[0][0]
                        count = Counter(state['gaze_dir_buf']).most_common(1)[0][1]
                        if count >= 2:
                            gaze_dir = most_common
                    
                    # Reading detection: track x-axis movements for recursive pattern detection
                    # Calculate x-axis movement (relative to baseline)
                    current_x = combined_dx  # Current x position relative to baseline
                    y_movement = abs(combined_dy)  # For error handling
                    
                    if state['last_gaze_x'] is not None:
                        # Calculate the CHANGE in x position (delta between frames)
                        x_delta = current_x - state['last_gaze_x']
                        
                        # Store x movement delta in history (this is the actual movement)
                        state['x_movement_history'].append(x_delta)
                        
                        # Detect reading pattern (returns confidence score 0.0-1.0)
                        reading_confidence = detect_reading_pattern(
                            state['x_movement_history'], 
                            y_movement
                        )
                        state['reading_confidence'] = reading_confidence
                        # Only consider it reading if confidence is above threshold
                        state['reading_detected'] = reading_confidence >= READING_MIN_CONFIDENCE
                    
                    # Update last gaze x position
                    state['last_gaze_x'] = current_x
        
        if gaze_distance is not None:
            if gaze_dir in ("UP", "DOWN"):
                scaled_bias = np.clip(vertical_intensity, 0.0, 2.0)
                multiplier = 1.0 + (VERTICAL_DISTANCE_MULTIPLIER - 1.0) * (scaled_bias / 2.0)
                gaze_distance *= multiplier
            gaze_on_screen_percentage = compute_gaze_on_screen_percentage(gaze_distance)
        else:
            gaze_on_screen_percentage = 0
    else:
        gaze_on_screen_percentage = 0
        gaze_dir = "NO_FACE"
        state['reading_detected'] = False  # Reset reading when no face
        state['reading_confidence'] = 0.0  # Reset confidence when no face
        if state['no_face_start'] is None:
            state['no_face_start'] = now
    
    state['score_buf'].append(gaze_on_screen_percentage)
    smooth_percentage = int(np.mean(state['score_buf'])) if len(state['score_buf']) > 0 else gaze_on_screen_percentage
    
    if not mesh.multi_face_landmarks or face_conf < FACE_DET_CONF:
        status = "NO_FACE"
    elif smooth_percentage >= 80:
        status = "FOCUSED"
    elif smooth_percentage >= 50:
        status = "PARTIAL"
    elif smooth_percentage >= 20:
        status = "DISTRACTED"
    else:
        status = "OFF_SCREEN"
    
    # Store latest status and gaze direction in state for retrieval
    state['latest_status'] = status
    state['latest_gaze_direction'] = gaze_dir
    
    return {
        'gaze_on_screen_percentage': smooth_percentage,
        'status': status,
        'gaze_direction': gaze_dir,
        'calibrated': state['calibrated'],
        'smooth_score': smooth_percentage,
        'reading_detected': state.get('reading_detected', False),
        'reading_confidence': state.get('reading_confidence', 0.0),
    }

# ========== API Endpoints ==========
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    """Analyze the structured conversation using LangGraph + GPT-4."""
    logger.info("=" * 80)
    logger.info("🔍 NEW ANALYSIS REQUEST RECEIVED")
    logger.info(f"📅 Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if not request.conversation and not request.text:
        raise HTTPException(status_code=400, detail="No conversation payload provided")

    session_id = request.session_id or "default"
    incoming_messages = extract_conversation_messages(request)

    if not incoming_messages:
        raise HTTPException(status_code=400, detail="Conversation payload is empty")

    logger.info(f"🗣️ Session ID: {session_id}")
    logger.info(f"📝 Incoming messages: {len(incoming_messages)}")
    logger.info("📝 Preview:\n%s", "\n".join(format_role_message(msg) for msg in incoming_messages[:3]))

    try:
        start_time = time.time()

        session_snapshot = get_or_create_session(session_id)
        combined_messages = session_snapshot["messages"] + incoming_messages

        graph_state = conversation_graph.invoke(
            {
                "messages": combined_messages,
                "summary": session_snapshot.get("summary", ""),
                "analysis": "",
            }
        )

        analysis_text = graph_state.get("analysis", "").strip()
        if not analysis_text:
            raise HTTPException(status_code=500, detail="Analysis service returned empty response")

        parsed_sections = parse_analysis_sections(analysis_text)

        ai_message = {
            "role": "ai",
            "speaker": "Interview AI",
            "content": analysis_text,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }

        trimmed_messages = graph_state.get("messages", combined_messages)
        updated_messages = trimmed_messages + [ai_message]
        updated_summary = graph_state.get("summary", session_snapshot.get("summary", ""))

        update_session_state(
            session_id,
            {
                "messages": updated_messages,
                "summary": updated_summary,
                "previous_analysis": parsed_sections,
            },
        )

        processing_time = time.time() - start_time
        logger.info(f"✅ Analysis completed in {processing_time:.2f}s, context messages stored: {len(updated_messages)}")
        logger.info("=" * 80)

        return AnalyzeResponse(
            analysis=analysis_text,
            processing_time=processing_time,
            previous_analysis=parsed_sections,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("❌ Unexpected error during analysis: %s", str(e))
        raise HTTPException(status_code=500, detail="Unexpected analysis error") from e

@app.post("/reset")
async def reset_conversation(request: ResetRequest):
    """Reset the stored LangGraph session state."""
    logger.info("🔄 RESET REQUEST RECEIVED")
    logger.info(f"📅 Reset timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if request.session_id:
        with conversation_lock:
            conversation_sessions.pop(request.session_id, None)
        logger.info("✅ Cleared session %s", request.session_id)
        return {"status": f"Session {request.session_id} reset"}

    with conversation_lock:
        conversation_sessions.clear()
    logger.info("✅ Cleared all conversation sessions")
    return {"status": "All sessions reset"}

@app.post("/process-frame", response_model=FrameResponse)
async def process_frame_endpoint(request: FrameRequest):
    """Process a single frame and return gaze tracking metrics"""
    try:
        frame_data = base64.b64decode(request.frame_data)
        result = process_frame(frame_data, request.session_id)
        return FrameResponse(**result)
    except Exception as e:
        logger.error(f"Error processing frame: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/gaze-data/{session_id}", response_model=FrameResponse)
async def get_gaze_data(session_id: str):
    """Get the latest gaze tracking data for a session"""
    with state_lock:
        if session_id not in session_states:
            raise HTTPException(status_code=404, detail="Session not found")
        
        state = session_states[session_id]
        # Get latest values from state
        score_buf = state.get('score_buf', deque([0]))
        smooth_percentage = int(np.mean(score_buf)) if len(score_buf) > 0 else 0
        
        return FrameResponse(
            gaze_on_screen_percentage=smooth_percentage,
            status=state.get('latest_status', 'NO_FACE'),
            gaze_direction=state.get('latest_gaze_direction', 'UNKNOWN'),
            calibrated=state.get('calibrated', False),
            smooth_score=smooth_percentage,
            reading_detected=state.get('reading_detected', False),
            reading_confidence=state.get('reading_confidence', 0.0),
        )

@app.post("/reset-session/{session_id}")
async def reset_session(session_id: str):
    """Reset calibration and state for a session"""
    with state_lock:
        if session_id in session_states:
            del session_states[session_id]
            logger.info(f"Session {session_id} reset")
    return {"status": "reset", "session_id": session_id}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    logger.info("🏥 Health check request received")
    with conversation_lock:
        history_len = sum(len(state.get("messages", [])) for state in conversation_sessions.values())
        active_conversation_sessions = len(conversation_sessions)
    return HealthResponse(
        status="healthy",
        timestamp=datetime.datetime.now().isoformat(),
        openai_api_key_set=bool(OPENAI_API_KEY),
        conversation_history_length=history_len,
        active_sessions=active_conversation_sessions
    )

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting FastAPI app")
    logger.info(f"🔑 OPENAI_API_KEY: {'✅ Set' if OPENAI_API_KEY else '❌ NOT SET'}")
    logger.info(f"🌐 Port: 8004")
    logger.info(f"🔧 Debug mode: True")
    uvicorn.run(app, host="0.0.0.0", port=8004, log_level="info")
