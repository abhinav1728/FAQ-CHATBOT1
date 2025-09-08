# Advanced Multilingual FAQ Chatbot

A powerful terminal-based multilingual FAQ chatbot using Groq + LLaMA-3-70B with automatic language detection and real-time knowledge base updates.

## Features

- 🌍 **Multilingual Support**: Hindi, Tamil, Telugu, Kannada, Bengali + English
- 🤖 **Groq + LLaMA-3-70B**: Advanced AI responses with streaming
- 🔍 **FAISS Vector Search**: Fast semantic search across documents
- 📁 **Auto Data Ingestion**: Automatically processes PDFs and CSVs from `./data/`
- 👁️ **File Watching**: Real-time updates when files are added/modified
- 🎯 **Language Detection**: Automatic detection and response in user's language
- 💾 **Persistent Storage**: Vector embeddings saved to disk
- 🔧 **Modular Architecture**: Clean, scalable code structure

## Installation

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Create Data Directory** (if not exists):
```bash
mkdir data
```

3. **Add Your Documents**:
   - Place PDF files in `./data/`
   - Place CSV files in `./data/`
   - Supported formats: `.pdf`, `.csv`, `.txt`, `.md`

## Usage

### Start the Chatbot
```bash
python main.py
```

### Sample Interactions

**English:**
```
You: What is artificial intelligence?
Assistant: Artificial Intelligence (AI) is a branch of computer science...
```

**Hindi:**
```
You: कृत्रिम बुद्धिमत्ता क्या है?
Assistant: कृत्रिम बुद्धिमत्ता (AI) कंप्यूटर विज्ञान की एक शाखा है...
```

**Exit Commands:**
- Type `quit`, `exit`, `bye`, or `q` to end the chat

## Architecture

### Core Components

1. **LanguageDetector**: Auto-detects user input language
2. **DocumentProcessor**: Handles PDF/CSV/text file ingestion with encoding detection
3. **VectorStore**: FAISS-based vector storage with persistence
4. **GroqLLM**: Integration with Groq's LLaMA-3-70B model
5. **FileWatcher**: Real-time file monitoring for auto-updates
6. **MultilingualChatbot**: Main orchestrator class

### File Structure
```
├── main.py              # Complete chatbot implementation
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── data/               # Your documents (PDFs, CSVs)
│   ├── sample_faq.csv
│   └── sample_document.pdf
└── vector_store/       # Auto-generated FAISS index
    ├── index.faiss
    ├── index.pkl
    └── file_hashes.json
```

## Configuration

Edit the `Config` class in `main.py` to customize:

- **CHUNK_SIZE**: Document chunk size (default: 1000)
- **CHUNK_OVERLAP**: Overlap between chunks (default: 200)
- **MAX_TOKENS**: Max response tokens (default: 4000)
- **TEMPERATURE**: Response creativity (default: 0.7)

## Supported Languages

| Language | Code | Native Name |
|----------|------|-------------|
| English  | en   | English     |
| Hindi    | hi   | हिंदी       |
| Tamil    | ta   | தமிழ்       |
| Telugu   | te   | తెలుగు      |
| Kannada  | kn   | ಕನ್ನಡ      |
| Bengali  | bn   | বাংলা       |

## Advanced Features

### Automatic File Monitoring
The chatbot automatically detects when files are added or modified in the `./data/` directory and updates the knowledge base without requiring a restart.

### Encoding Detection
Automatically detects file encodings (UTF-8, Latin-1, etc.) for robust file processing.

### Vector Store Persistence
FAISS indices are saved to disk and reloaded on startup for fast initialization.

### Error Handling
Comprehensive error handling for file processing, API calls, and vector operations.

## API Integration

The chatbot uses:
- **Groq API** for LLaMA-3-70B inference
- **HuggingFace Embeddings** for vector generation
- **LangChain** for document processing and orchestration

## Deployment Ready

The modular architecture makes it easy to:
- Deploy as a web API using FastAPI/Flask
- Scale with multiple worker processes
- Add authentication and rate limiting
- Integrate with databases and external APIs

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
2. **API Errors**: Check Groq API key and internet connection
3. **File Processing**: Verify file formats and permissions
4. **Memory Issues**: Reduce CHUNK_SIZE for large documents

### Logs
Check console output for detailed error messages and processing status.

## Contributing

The codebase is designed for easy extension:
- Add new document loaders in `DocumentProcessor`
- Extend language support in `Config.SUPPORTED_LANGUAGES`
- Add new LLM providers in `GroqLLM` class
- Implement additional vector stores in `VectorStore`

## License

MIT License - Feel free to use and modify for your projects.
