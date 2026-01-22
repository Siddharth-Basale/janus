const config = {
    nodeApiUrl: import.meta.env.VITE_NODE_API_URL || 'http://localhost:4000',
    pythonApiUrl: import.meta.env.VITE_PYTHON_API_URL || 'http://localhost:8004',
    deepgramApiKey: import.meta.env.VITE_DEEPGRAM_API_KEY || '1f3fc83e4559e5e5db749b92a75fbd0d66813d3e',
};

export default config;
