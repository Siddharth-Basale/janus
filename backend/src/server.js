import express from 'express';
import cors from 'cors';
import { config } from './config/env.js';
import roomsRouter from './routes/rooms.js';
import transcriptionsRouter from './routes/transcriptions.js';

const app = express();

app.use(cors());
app.use(express.json());

app.get('/health', (req, res) => {
    res.json({ status: 'ok', janus: config.janusWsUrl });
});

app.get('/api/config', (req, res) => {
    res.json({
        janus: {
            websocket: config.janusWsUrl,
            rest: config.janusRestUrl,
        },
        iceServers: config.iceServers,
    });
});

app.use('/api/rooms', roomsRouter);
app.use('/api/transcription', transcriptionsRouter);
app.use('/api/transcriptions', transcriptionsRouter);

app.use((err, req, res, next) => {
    // eslint-disable-next-line no-console
    console.error(err);
    if (res.headersSent) {
        return next(err);
    }
    return res.status(500).json({ error: err.message ?? 'Unexpected error' });
});

app.listen(config.port, () => {
    // eslint-disable-next-line no-console
    console.log(`Backend listening on http://localhost:${config.port}`);
});

