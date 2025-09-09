# Advanced Multilingual FAQ Chatbot

A powerful multilingual FAQ chatbot powered by Groq's LLaMA-3-70B model with automatic PDF processing, OCR capabilities, and real-time file monitoring.

## Features

- **Multilingual Support**: Hindi, Tamil, Telugu, Kannada, Bengali, Punjabi, Gujarati, and English
- **Automatic Language Detection**: Detects input language and responds accordingly
- **PDF Processing with OCR**: Automatically processes both text-based and image-based PDFs
- **Real-time File Monitoring**: Automatically updates knowledge base when files are added/modified
- **FAISS Vector Search**: Fast semantic search through your documents
- **Rich Terminal Interface**: Beautiful command-line interface with progress indicators
- **Multiple File Formats**: Supports PDF, CSV, TXT, and Markdown files

## Prerequisites

### 1. Python Requirements
- Python 3.8 or higher
- pip package manager

### 2. Tesseract OCR Installation

#### Windows Installation (Recommended)

**Option 1: Direct Download**
1. Visit: https://github.com/UB-Mannheim/tesseract/wiki
2. Download the Windows installer: `tesseract-ocr-w64-setup-5.3.3.20231005.exe` (or latest version)
3. Run the installer as Administrator
4. Choose installation directory (default: `C:\Program Files\Tesseract-OCR`)
5. Select "Additional language data" if you need non-English languages
6. Complete the installation

**Option 2: Using Chocolatey**
```powershell
choco install tesseract
```

**Option 3: Using Scoop**
```powershell
scoop install tesseract
```

#### Add Tesseract to System PATH
1. Open System Properties → Environment Variables
2. Add to PATH: `C:\Program Files\Tesseract-OCR`
3. Or run this PowerShell command as Administrator:
```powershell
$env:PATH += ";C:\Program Files\Tesseract-OCR"
```

#### Verify Installation
```bash
tesseract --version
```

### 3. Poppler (for PDF to Image conversion)
The project includes Poppler binaries in the `poppler/` directory. No additional installation required.

## Installation

### 1. Clone or Download the Project
```bash
git clone <repository-url>
cd FAQ-CHATBOT-main
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Groq API Key
1. Get your API key from [Groq Console](https://console.groq.com/)
2. Open `main.py` and replace the API key in the `Config` class:
```python
GROQ_API_KEY = "your_groq_api_key_here"
```

## Usage

### 1. Prepare Your Data
Place your documents in the `data/` folder:
- **PDF files**: Both text-based and image-based PDFs (OCR will be applied automatically)
- **CSV files**: FAQ data in CSV format
- **Text files**: Plain text documents (.txt, .md)

### 2. Run the Chatbot
```bash
python main.py
```

### 3. Start Chatting
- Type your questions in any supported language
- The chatbot will automatically detect the language and respond accordingly
- Type `quit`, `exit`, or `bye` to end the session

## Project Structure

```
FAQ-CHATBOT-main/
├── data/                          # Place your documents here
│   ├── sample_document.txt
│   ├── sample_faq.csv
│   └── *.pdf files
├── vector_store/                  # Auto-generated vector database
│   ├── index.faiss
│   ├── index.pkl
│   └── file_hashes.json
├── poppler/                       # PDF processing utilities
├── main.py                        # Main application
├── requirements.txt               # Python dependencies
├── install_tesseract.md          # Tesseract installation guide
└── README.md                      # This file
```

## Configuration

Edit the `Config` class in `main.py` to customize:

```python
class Config:
    GROQ_API_KEY = "your_api_key_here"
    MODEL_NAME = "llama-3.3-70b-versatile"
    DATA_DIR = "./data"
    VECTOR_STORE_PATH = "./vector_store"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_TOKENS = 4000
    TEMPERATURE = 0.7
```

## Supported Languages

- **English** (en)
- **Hindi** (hi) - हिंदी
- **Tamil** (ta) - தமிழ்
- **Telugu** (te) - తెలుగు
- **Kannada** (kn) - ಕನ್ನಡ
- **Bengali** (bn) - বাংলা
- **Punjabi** (pa) - ਪੰਜਾਬੀ
- **Gujarati** (gu) - ગુજરાતી

## Automatic Features

### File Monitoring
The chatbot automatically monitors the `data/` folder for:
- New files added
- Existing files modified
- Automatic reprocessing and vector store updates

### OCR Processing
- Automatically detects image-based PDFs
- Applies OCR using Tesseract
- Supports multiple languages for OCR
- Fallback to standard text extraction for text-based PDFs

## Troubleshooting

### Common Issues

**1. Tesseract not found error**
```
TesseractNotFoundError: tesseract is not installed
```
**Solution**: Install Tesseract OCR and add it to your system PATH (see installation instructions above)

**2. Poppler not found error**
```
PDFInfoNotInstalledError: Unable to get page count
```
**Solution**: The project includes Poppler binaries. Ensure the `poppler/` folder exists in your project directory.

**3. Groq API errors**
```
AuthenticationError: Invalid API key
```
**Solution**: Verify your Groq API key is correct and has sufficient credits.

**4. Import errors**
```
ModuleNotFoundError: No module named 'xyz'
```
**Solution**: Install missing dependencies:
```bash
pip install -r requirements.txt
```

### Performance Tips

1. **Large PDF files**: OCR processing can be slow for large image-based PDFs
2. **Memory usage**: Adjust `CHUNK_SIZE` in config for memory optimization
3. **API limits**: Monitor your Groq API usage and rate limits

## Development

### Adding New Languages
1. Add language code to `SUPPORTED_LANGUAGES` in `Config` class
2. Add corresponding prompt in `LANGUAGE_PROMPTS`
3. Test language detection accuracy

### Extending File Support
Modify the `DocumentProcessor.process_file()` method to handle additional file formats.

## License

This project is open source. Please check the license file for details.

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Verify all prerequisites are installed correctly
3. Ensure your Groq API key is valid and has credits

## Version History

- **v1.0**: Initial release with multilingual support and OCR capabilities
- **v1.1**: Added real-time file monitoring and improved error handling
- **v1.2**: Enhanced PDF processing with automatic OCR fallback
