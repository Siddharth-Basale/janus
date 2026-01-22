import { Router } from 'express';

const router = Router();

// In-memory storage for transcriptions
// In production, this should be replaced with a database
const transcriptions = [];

// POST /api/transcription - Store a new transcription
router.post('/', async (req, res, next) => {
    try {
        const { transcript, sender, senderName, timestamp, socketId } = req.body;

        if (!transcript || !sender) {
            return res.status(400).json({ error: 'transcript and sender are required' });
        }

        const transcription = {
            id: transcriptions.length + 1,
            transcript: transcript.trim(),
            sender: sender.toLowerCase(),
            senderName: senderName || (sender === 'candidate' ? 'Candidate' : 'Interviewer'),
            timestamp: timestamp || new Date().toISOString(),
            socketId: socketId || null,
        };

        transcriptions.push(transcription);
        
        console.log(`[Transcription] Stored: ${transcription.sender} - ${transcription.transcript.substring(0, 50)}...`);
        
        return res.status(201).json(transcription);
    } catch (err) {
        return next(err);
    }
});

// GET /api/transcriptions/all - Get all transcriptions
router.get('/all', async (req, res, next) => {
    try {
        // Return transcriptions sorted by timestamp
        const sorted = [...transcriptions].sort((a, b) => 
            new Date(a.timestamp) - new Date(b.timestamp)
        );
        return res.json(sorted);
    } catch (err) {
        return next(err);
    }
});

// POST /api/transcriptions/clear - Clear all transcriptions
router.post('/clear', async (req, res, next) => {
    try {
        const count = transcriptions.length;
        transcriptions.length = 0; // Clear array
        console.log(`[Transcription] Cleared ${count} transcriptions`);
        return res.json({ status: 'cleared', count });
    } catch (err) {
        return next(err);
    }
});

export default router;
