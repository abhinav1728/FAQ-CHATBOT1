"""
Advanced Multilingual FAQ Chatbot using Groq + LLaMA-3-70B
Features:
- Multilingual support (Hindi, Tamil, Telugu, Kannada, Bengali)
- Auto language detection
- FAISS vector search
- Automatic data ingestion from ./data folder
- File watching for real-time updates
- Terminal-based chat interface
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import threading
import hashlib

# PDF processing imports
try:
    import PyPDF2
    from pypdf import PdfReader
    import fitz  # PyMuPDF
    PDF_LIBS_AVAILABLE = True
except ImportError:
    PDF_LIBS_AVAILABLE = False

# OCR imports for image-based PDFs
try:
    import pytesseract
    from PIL import Image
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


# Core imports
import pandas as pd
import chardet
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt
from rich.live import Live
from rich.spinner import Spinner

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Try to use the new HuggingFace embeddings, fallback to old one
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

# Groq API
from groq import Groq

# Language detection
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

# File watching
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Rich console
console = Console()

class Config:
    """Configuration class for the chatbot"""
    GROQ_API_KEY = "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"
    MODEL_NAME = "llama-3.3-70b-versatile"
    DATA_DIR = "./data"
    VECTOR_STORE_PATH = "./vector_store"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_TOKENS = 4000
    TEMPERATURE = 0.7
    
    # Language mappings
    SUPPORTED_LANGUAGES = {
        'en': 'English',
        'hi': 'Hindi (हिंदी)',
        'ta': 'Tamil (தமிழ்)',
        'te': 'Telugu (తెలుగు)',
        'kn': 'Kannada (ಕನ್ನಡ)',
        'bn': 'Bengali (বাংলা)',
        'pa': 'Punjabi (ਪੰਜਾਬੀ)',
        'gu': 'Gujarati (ગુજરાતી)'
    }
    
    LANGUAGE_PROMPTS = {
        'en': "Answer in English",
        'hi': "हिंदी में उत्तर दें",
        'ta': "தமிழில் பதிலளிக்கவும்",
        'te': "తెలుగులో సమాధానం ఇవ్వండి",
        'kn': "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ",
        'bn': "বাংলায় উত্তর দিন",
        'pa': "ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ",
        'gu': "ગુજરાતીમાં જવાબ આપો"
    }

class LanguageDetector:
    """Enhanced language detection with fallback mechanisms"""
    
    @staticmethod
    def detect_language(text: str) -> str:
        """Detect language of input text"""
        try:
            # Clean text for better detection
            clean_text = text.strip().lower()
            if len(clean_text) < 3:
                return 'en'  # Default to English for very short text
            
            detected = detect(clean_text)
            
            # Map detected language to supported languages
            if detected in Config.SUPPORTED_LANGUAGES:
                return detected
            elif detected in ['ur', 'ar']:  # Similar scripts to Hindi
                return 'hi'
            elif detected in ['mr']:  # Marathi similar to Hindi
                return 'hi'
            elif detected in ['or']:  # Odia similar to Bengali
                return 'bn'
            else:
                return 'en'  # Default fallback
                
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return 'en'
    
    @staticmethod
    def get_language_name(lang_code: str) -> str:
        """Get full language name from code"""
        return Config.SUPPORTED_LANGUAGES.get(lang_code, 'English')

class DocumentProcessor:
    """Enhanced document processing with encoding detection"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
    
    def detect_encoding(self, file_path: str) -> str:
        """Detect file encoding"""
        try:
            with open(file_path, 'rb') as file:
                raw_data = file.read(10000)  # Read first 10KB
                result = chardet.detect(raw_data)
                return result['encoding'] or 'utf-8'
        except Exception:
            return 'utf-8'
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load and process PDF files"""
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            return []
    
    def load_csv(self, file_path: str) -> List[Document]:
        """Load and process CSV files"""
        try:
            encoding = self.detect_encoding(file_path)
            df = pd.read_csv(file_path, encoding=encoding)
            
            documents = []
            for _, row in df.iterrows():
                # Combine all columns into content
                content = " ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                doc = Document(
                    page_content=content,
                    metadata={"source": file_path, "row": len(documents)}
                )
                documents.append(doc)
            
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading CSV {file_path}: {e}")
            return []
    
    def load_text(self, file_path: str) -> List[Document]:
        """Load and process text files"""
        try:
            encoding = self.detect_encoding(file_path)
            loader = TextLoader(file_path, encoding=encoding)
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {e}")
            return []
    
    def process_file(self, file_path: str) -> List[Document]:
        """Process a single file based on its extension"""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return self.load_pdf_with_ocr(str(file_path))
        elif extension == '.csv':
            return self.load_csv(str(file_path))
        elif extension in ['.txt', '.md', '.rst']:
            return self.load_text(str(file_path))
        else:
            logger.warning(f"Unsupported file type: {extension}")
            return []
    
    def load_pdf_with_ocr(self, file_path: str) -> List[Document]:
        """Load PDF with OCR fallback for image-based PDFs"""
        try:
            # First try standard PDF text extraction
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Check if we got meaningful text
            total_text = " ".join([doc.page_content for doc in documents])
            if len(total_text.strip()) > 50:  # If we have substantial text
                logger.info(f"Standard PDF extraction successful for {file_path}")
                return self.text_splitter.split_documents(documents)
            
            # If standard extraction failed, try OCR
            logger.info(f"Standard PDF extraction yielded minimal text, trying OCR for {file_path}")
            ocr_text = self.extract_text_with_ocr(file_path)
            
            if ocr_text:
                # Create document from OCR text
                doc = Document(
                    page_content=ocr_text,
                    metadata={"source": file_path, "extraction_method": "OCR"}
                )
                return self.text_splitter.split_documents([doc])
            else:
                logger.warning(f"Both standard and OCR extraction failed for {file_path}")
                return []
                
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {e}")
            return []
    
    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """Extract text from image-based PDF using OCR"""
        if not OCR_AVAILABLE:
            logger.warning("OCR libraries not available")
            return ""
        
        try:
            logger.info(f"Attempting OCR extraction from: {pdf_path}")
            
            # Set Tesseract path for Windows
            import os
            tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            
            if os.path.exists(tesseract_path):
                pytesseract.pytesseract.tesseract_cmd = tesseract_path
                logger.info(f"Using Tesseract at: {tesseract_path}")
            else:
                logger.error(f"Tesseract not found at: {tesseract_path}")
                return ""
            
            # Convert PDF to images
            poppler_path = r"C:\Users\abhin\Downloads\FAQ-CHATBOT-main\poppler\poppler-23.01.0\Library\bin"
            images = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)
            logger.info(f"Converted PDF to {len(images)} images")
            
            text = ""
            for i, image in enumerate(images):
                logger.info(f"Processing page {i+1} with OCR...")
                
                # Use Tesseract to extract text
                page_text = pytesseract.image_to_string(image, lang='eng')
                text += f"\n--- Page {i+1} ---\n" + page_text + "\n"
            
            if text and len(text.strip()) > 20:
                logger.info(f"OCR extraction successful: {len(text)} characters")
                return text.strip()
            else:
                logger.warning("OCR extraction returned minimal text")
                return ""
                
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

class VectorStore:
    """FAISS vector store manager with persistence"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        self.vector_store = None
        self.doc_processor = DocumentProcessor()
        self._file_hashes = {}
        
    def _get_file_hash(self, file_path: str) -> str:
        """Get MD5 hash of file for change detection"""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ""
    
    def _load_file_hashes(self):
        """Load stored file hashes"""
        hash_file = Path(Config.VECTOR_STORE_PATH) / "file_hashes.json"
        if hash_file.exists():
            try:
                with open(hash_file, 'r') as f:
                    self._file_hashes = json.load(f)
            except Exception:
                self._file_hashes = {}
    
    def _save_file_hashes(self):
        """Save file hashes to disk"""
        hash_file = Path(Config.VECTOR_STORE_PATH) / "file_hashes.json"
        hash_file.parent.mkdir(exist_ok=True)
        try:
            with open(hash_file, 'w') as f:
                json.dump(self._file_hashes, f)
        except Exception as e:
            logger.error(f"Error saving file hashes: {e}")
    
    def load_vector_store(self) -> bool:
        """Load existing vector store from disk"""
        try:
            if Path(Config.VECTOR_STORE_PATH).exists():
                self.vector_store = FAISS.load_local(
                    Config.VECTOR_STORE_PATH, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                self._load_file_hashes()
                logger.info("Loaded existing vector store")
                return True
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
        return False
    
    def save_vector_store(self):
        """Save vector store to disk"""
        try:
            if self.vector_store:
                Path(Config.VECTOR_STORE_PATH).mkdir(exist_ok=True)
                self.vector_store.save_local(Config.VECTOR_STORE_PATH)
                self._save_file_hashes()
                logger.info("Saved vector store to disk")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
    
    def get_changed_files(self) -> List[str]:
        """Get list of files that have changed since last ingestion"""
        changed_files = []
        data_dir = Path(Config.DATA_DIR)
        
        if not data_dir.exists():
            return changed_files
        
        for file_path in data_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in ['.pdf', '.csv', '.txt', '.md']:
                file_str = str(file_path)
                current_hash = self._get_file_hash(file_str)
                
                if file_str not in self._file_hashes or self._file_hashes[file_str] != current_hash:
                    changed_files.append(file_str)
                    self._file_hashes[file_str] = current_hash
        
        return changed_files
    
    def ingest_documents(self, force_rebuild: bool = False) -> int:
        """Ingest documents from data directory"""
        if force_rebuild:
            self._file_hashes = {}
            self.vector_store = None
        
        changed_files = self.get_changed_files()
        
        if not changed_files and self.vector_store:
            logger.info("No new or changed files found")
            return 0
        
        all_documents = []
        
        with console.status("[bold green]Processing documents...") as status:
            for file_path in tqdm(changed_files, desc="Loading files"):
                status.update(f"Processing {Path(file_path).name}")
                documents = self.doc_processor.process_file(file_path)
                all_documents.extend(documents)
        
        if not all_documents:
            logger.warning("No documents were processed")
            return 0
        
        console.print(f"[green]Processed {len(all_documents)} document chunks[/green]")
        
        # Create or update vector store
        with console.status("[bold blue]Building vector embeddings..."):
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(all_documents, self.embeddings)
            else:
                # Add new documents to existing store
                new_store = FAISS.from_documents(all_documents, self.embeddings)
                self.vector_store.merge_from(new_store)
        
        self.save_vector_store()
        console.print(f"[green]Successfully ingested {len(changed_files)} files[/green]")
        return len(changed_files)
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        """Search for relevant documents"""
        if not self.vector_store:
            return []
        
        try:
            return self.vector_store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []

class GroqLLM:
    """Groq LLaMA-3-70B integration"""
    
    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.model = Config.MODEL_NAME
    
    def generate_response(self, prompt: str, context: str = "", language: str = "en") -> str:
        """Generate response using Groq LLaMA-3-70B"""
        try:
            # Build multilingual prompt
            lang_instruction = Config.LANGUAGE_PROMPTS.get(language, "Answer in English")
            
            system_prompt = f"""You are a helpful multilingual AI assistant. {lang_instruction}.
            
Use the following context to answer questions accurately and helpfully:

Context:
{context}

Guidelines:
1. Answer in the requested language ({LanguageDetector.get_language_name(language)})
2. Be concise but comprehensive
3. If the context doesn't contain relevant information, say so politely
4. Maintain a friendly and professional tone
5. Use examples when helpful"""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE,
                stream=False
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Sorry, I encountered an error while processing your request: {str(e)}"


class FileWatcher(FileSystemEventHandler):
    """File system watcher for automatic updates"""
    
    def __init__(self, vector_store: VectorStore, callback=None):
        self.vector_store = vector_store
        self.callback = callback
        self.last_update = time.time()
        self.update_delay = 2  # seconds
    
    def on_created(self, event):
        """Handle new file creation"""
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == '.pdf':
            logger.info(f"New PDF detected: {file_path.name}")
            self._process_new_pdf(file_path)
        elif file_path.suffix.lower() in ['.csv', '.txt', '.md']:
            self._handle_file_change(file_path)
    
    def on_modified(self, event):
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == '.pdf':
            logger.info(f"PDF modified: {file_path.name}")
            self._process_new_pdf(file_path)
        elif file_path.suffix.lower() in ['.csv', '.txt', '.md']:
            self._handle_file_change(file_path)
    
    def _handle_file_change(self, file_path: Path):
        """Handle changes to non-PDF files"""
        # Debounce rapid file changes
        current_time = time.time()
        if current_time - self.last_update < self.update_delay:
            return
        
        logger.info(f"Detected change in {file_path.name}")
        self.last_update = current_time
        
        # Update vector store in background
        threading.Thread(
            target=self._update_vector_store,
            args=(file_path,),
            daemon=True
        ).start()
    
    def _process_new_pdf(self, file_path: Path):
        """Process new PDF file"""
        threading.Thread(
            target=self._convert_pdf_delayed,
            args=(file_path,),
            daemon=True
        ).start()
    
    def _convert_pdf_delayed(self, file_path: Path):
        """Convert PDF with delay to ensure file write is complete"""
        try:
            time.sleep(2)  # Wait for file to be completely written
            
            # PDF processing is now handled directly by DocumentProcessor
            # Just trigger a vector store update
            self.vector_store.ingest_documents()
            
            logger.info(f"Processed PDF with OCR: {file_path.name}")
            if self.callback:
                self.callback(f"Processed PDF with OCR: {file_path.name}")
                
        except Exception as e:
            logger.error(f"Error in PDF conversion: {e}")
    
    def _update_vector_store(self, file_path: Path):
        """Update vector store with changed file"""
        try:
            time.sleep(1)  # Brief delay to ensure file write is complete
            updated_files = self.vector_store.ingest_documents()
            if updated_files > 0 and self.callback:
                self.callback(f"Updated knowledge base with changes from {file_path.name}")
        except Exception as e:
            logger.error(f"Error updating vector store: {e}")

class MultilingualChatbot:
    """Main chatbot class"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm = GroqLLM()
        self.language_detector = LanguageDetector()
        # PDF processing is now handled directly in DocumentProcessor
        self.observer = None
        self.pdf_observer = None
        self.update_messages = []
        
        # Initialize
        self._initialize()
    
    def _initialize(self):
        """Initialize the chatbot"""
        console.print(Panel.fit(
            "[bold blue]Advanced Multilingual FAQ Chatbot with Auto PDF Processing[/bold blue]\n"
            "[green]Powered by Groq + LLaMA-3-70B[/green]",
            title="Welcome"
        ))
        
        # Create directories
        Path(Config.DATA_DIR).mkdir(exist_ok=True)
        
        # Load or create vector store
        if not self.vector_store.load_vector_store():
            console.print("[yellow]No existing knowledge base found. Creating new one...[/yellow]")
        
        # Ingest documents
        self.vector_store.ingest_documents()
        
        # Start file watchers
        self._start_file_watcher()
        
        console.print(f"[green]Chatbot initialized successfully![/green]")
        # Get language names without special characters
        lang_names = []
        for code, name in Config.SUPPORTED_LANGUAGES.items():
            if code == 'en':
                lang_names.append('English')
            elif code == 'hi':
                lang_names.append('Hindi')
            elif code == 'ta':
                lang_names.append('Tamil')
            elif code == 'te':
                lang_names.append('Telugu')
            elif code == 'kn':
                lang_names.append('Kannada')
            elif code == 'bn':
                lang_names.append('Bengali')
            elif code == 'pa':
                lang_names.append('Punjabi')
            elif code == 'gu':
                lang_names.append('Gujarati')
        
        console.print(f"[blue]Supported languages: {', '.join(lang_names)}[/blue]")
        
        console.print(f"[bold green]PDF Auto-Processing with OCR is ACTIVE![/bold green]")
        console.print(f"[blue]• Simply drop PDF files into ./data/ folder[/blue]")
        console.print(f"[blue]• They will be automatically processed with OCR and added to knowledge base[/blue]")
    
    def _start_file_watcher(self):
        """Start file system watcher for data directory"""
        try:
            if Path(Config.DATA_DIR).exists():
                self.observer = Observer()
                handler = FileWatcher(
                    self.vector_store, 
                    callback=self._on_knowledge_update
                )
                self.observer.schedule(handler, Config.DATA_DIR, recursive=True)
                self.observer.start()
                logger.info("Data directory file watcher started")
        except Exception as e:
            logger.error(f"Error starting file watcher: {e}")
    
    # PDF watching is now handled by the main data folder watcher
    
    def _on_knowledge_update(self, message: str):
        """Callback for knowledge base updates"""
        self.update_messages.append(message)
    
    def _show_update_messages(self):
        """Show pending update messages"""
        if self.update_messages:
            for msg in self.update_messages:
                console.print(f"[yellow]Update: {msg}[/yellow]")
            self.update_messages.clear()
    
    def chat(self):
        """Main chat loop"""
        console.print("\n[bold green]Chat started! Type 'quit', 'exit', or 'bye' to end.[/bold green]")
        console.print("[dim]Tip: I can detect and respond in Hindi, Tamil, Telugu, Kannada, and Bengali![/dim]\n")
        
        while True:
            try:
                # Show any update messages
                self._show_update_messages()
                
                # Get user input
                user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                    break
                
                if not user_input:
                    continue
                
                # Detect language
                detected_lang = self.language_detector.detect_language(user_input)
                lang_name = self.language_detector.get_language_name(detected_lang)
                
                console.print(f"[dim]Detected language: {lang_name}[/dim]")
                
                # Search for relevant context
                with console.status("[bold yellow]Searching knowledge base..."):
                    relevant_docs = self.vector_store.search(user_input, k=5)
                
                # Prepare context
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # Generate response
                with console.status("[bold yellow]Generating response..."):
                    response = self.llm.generate_response(
                        user_input, 
                        context, 
                        detected_lang
                    )
                
                # Display response
                console.print(Panel(
                    response,
                    title=f"[bold green]Assistant ({lang_name})[/bold green]",
                    border_style="green"
                ))
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
        
        console.print("\n[bold blue]Thank you for using the multilingual chatbot![/bold blue]")
        self._cleanup()
    
    def _cleanup(self):
        """Cleanup resources"""
        if self.observer:
            self.observer.stop()
            self.observer.join()
        if self.pdf_observer:
            self.pdf_observer.stop()
            self.pdf_observer.join()

def main():
    """Main function"""
    try:
        # Create data directory if it doesn't exist
        Path(Config.DATA_DIR).mkdir(exist_ok=True)
        
        # Initialize and start chatbot
        chatbot = MultilingualChatbot()
        chatbot.chat()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Chatbot interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/red]")
        logger.exception("Fatal error occurred")

if __name__ == "__main__":
    main()