# Simple ChatBot with Document Upload

A minimalist chatbot application that allows users to upload documents (PDF, TXT, DOCX) and ask questions about their content using AI-powered responses with vector search capabilities.

## Features

- 📄 **Document Management**: Upload and manage PDF, TXT, and DOCX files
- 🔍 **Vector Search**: Uses FAISS for fast document retrieval
- 💬 **Smart Chat**: AI-powered responses with document context
- 🤖 **Multiple AI Providers**: Support for OpenAI, Groq, and HuggingFace APIs
- 📚 **Chat History**: Maintains last 5 messages per session
- 🎨 **Simple UI**: Clean, responsive web interface

## Architecture

- **Backend**: Flask (Python)
- **Vector Store**: FAISS with sentence-transformers
- **Document Processing**: PyPDF2, python-docx
- **AI Integration**: OpenAI, Groq, HuggingFace APIs
- **Frontend**: Vanilla HTML/CSS/JavaScript

## File Structure

```
gchatapp/
├── app.py                 # Main Flask application
├── vector_store.py        # FAISS vector database management
├── requirements.txt       # Python dependencies
├── .env                  # Environment configuration
├── templates/
│   ├── base.html         # Home page
│   ├── docs.html         # Document management
│   └── chat.html         # Chat interface
├── static/               # Static files (empty)
└── storage/
    ├── uploads/          # Uploaded documents
    ├── faiss_index       # FAISS vector database
    ├── documents.pkl     # Document chunks
    └── metadata.json     # Document metadata
```

## Setup Instructions

### 1. Install Dependencies

```bash
cd gchatapp
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit the `.env` file and add your API keys:

```env
# Choose your AI provider
AI_PROVIDER=openai  # options: openai, groq, huggingface

# Add your API keys (only one needed based on provider)
OPENAI_API_KEY=your_openai_api_key_here
GROQ_API_KEY=your_groq_api_key_here  
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

### 3. Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## API Endpoints

- `GET /` - Home page
- `GET /docs` - Document management page
- `GET /chat` - Chat interface
- `POST /api/upload` - Upload document
- `DELETE /api/delete/<filename>` - Delete document
- `POST /api/ask` - Ask question (with context)
- `GET /api/sessions/<session_id>` - Get chat history
- `DELETE /api/sessions/<session_id>` - Clear chat session

## Usage

### 1. Upload Documents
1. Go to `/docs` page
2. Select a PDF, TXT, or DOCX file
3. Click "Upload Document"
4. Document will be processed and added to vector database

### 2. Chat with Documents
1. Go to `/chat` page
2. Type questions about your uploaded documents
3. The AI will search through documents and provide contextual answers
4. Chat history is maintained for the session

### 3. Manage Documents
1. View all uploaded documents on `/docs` page
2. Delete documents you no longer need
3. Vector database is automatically updated

## AI Provider Configuration

### OpenAI (Recommended)
- Uses GPT-3.5-turbo model
- Requires OpenAI API key
- Best quality responses

### Groq
- Uses Mixtral-8x7b model
- Fast inference
- Requires Groq API key

### HuggingFace
- Uses configurable models
- Free tier available
- May have slower responses

## Technical Details

### Vector Store
- Uses `sentence-transformers` for embeddings (all-MiniLM-L6-v2)
- FAISS IndexFlatIP for cosine similarity search
- Documents split into 500-character chunks with 50-character overlap
- Stores document metadata and chunk mappings

### Chat History
- Maintains last 5 messages per session
- Sessions are memory-based (will reset on app restart)
- Each session has a unique ID

### File Processing
- **PDF**: Extracts text from all pages
- **TXT**: Direct text processing
- **DOCX**: Extracts text from paragraphs

## Limitations

- File size limit: 16MB
- Supported formats: PDF, TXT, DOCX only
- Chat sessions are not persistent (memory-based)
- Vector database is local (single FAISS file)
- No user authentication

## Development

To extend the application:

1. **Add new file formats**: Modify `load_document()` in `vector_store.py`
2. **Add new AI providers**: Extend the `ChatBot` class in `app.py`
3. **Improve UI**: Modify templates in `templates/` directory
4. **Add persistence**: Replace in-memory sessions with database
5. **Add authentication**: Implement user management

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure all dependencies are installed
2. **API key errors**: Check your `.env` file configuration
3. **File upload failures**: Ensure file format is supported
4. **Vector search not working**: Check if documents are properly uploaded
5. **OpenAI API errors**: This app uses OpenAI v1.12.0+ with the new client syntax. If you have an older version, update with `pip install openai>=1.12.0`

### Debug Mode

The app runs in debug mode by default. Check console output for detailed error messages.

## License

This project is open source and available under the MIT License.
