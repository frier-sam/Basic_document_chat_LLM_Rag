import os
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from openai import OpenAI
import requests
from groq import Groq
from vector_store import VectorStore

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './storage/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize vector store
vector_store = VectorStore()

# Chat sessions storage (in production, use a database)
chat_sessions = {}

class ChatBot:
    def __init__(self):
        self.provider = os.getenv('AI_PROVIDER', 'openai')
        
        if self.provider == 'openai':
            self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        elif self.provider == 'groq':
            self.groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        elif self.provider == 'huggingface':
            self.hf_api_key = os.getenv('HUGGINGFACE_API_KEY')
            self.hf_model = os.getenv('HUGGINGFACE_MODEL', 'microsoft/DialoGPT-large')
            
    def get_response(self, question, context="", history=[]):
        """Generate response using configured AI provider"""
        
        # Prepare messages with history (last 5 messages)
        messages = [{"role": "system", "content": f"You are a helpful assistant. Use the following context to answer questions. Dont answer questions out of context . Just keep it clean and to the point: {context}"}]
        
        # Add history (last 5 messages)
        for msg in history[-5:]:
            messages.append({"role": "user", "content": msg["question"]})
            messages.append({"role": "assistant", "content": msg["answer"]})
            
        messages.append({"role": "user", "content": question})
        
        try:
            if self.provider == 'openai':
                response = self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=messages,
                    max_tokens=500,
                    temperature=0.7
                )
                return response.choices[0].message.content
                
            elif self.provider == 'groq':
                response = self.groq_client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    max_tokens=500,
                    temperature=0.7
                )
                return response.choices[0].message.content
                
            elif self.provider == 'huggingface':
                # For HuggingFace, we'll use a simpler approach
                payload = {
                    "inputs": f"Context: {context}\n\nQuestion: {question}",
                    "parameters": {
                        "max_length": 500,
                        "temperature": 0.7
                    }
                }
                headers = {
                    "Authorization": f"Bearer {self.hf_api_key}",
                    "Content-Type": "application/json"
                }
                response = requests.post(
                    f"https://api-inference.huggingface.co/models/{self.hf_model}",
                    headers=headers,
                    json=payload
                )
                if response.status_code == 200:
                    result = response.json()
                    return result[0]['generated_text'] if isinstance(result, list) else result['generated_text']
                else:
                    return "Sorry, I'm having trouble connecting to the AI service."
                    
        except Exception as e:
            return f"Error: {str(e)}"

chatbot = ChatBot()

@app.route('/')
def index():
    return render_template('base.html')

@app.route('/docs')
def docs():
    documents = vector_store.list_documents()
    return render_template('docs.html', documents=documents)

@app.route('/chat')
def chat():
    return render_template('chat.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file selected'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'})
    
    if file:
        filename = secure_filename(file.filename)
        if not filename.lower().endswith(('.pdf', '.txt', '.docx')):
            return jsonify({'success': False, 'message': 'Unsupported file format. Use PDF, TXT, or DOCX.'})
            
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Add to vector store
        success, message = vector_store.add_document(file_path, filename)
        
        if success:
            return jsonify({'success': True, 'message': message})
        else:
            os.remove(file_path)  # Clean up file if vectorization failed
            return jsonify({'success': False, 'message': message})
    
    return jsonify({'success': False, 'message': 'Upload failed'})

@app.route('/api/delete/<filename>', methods=['DELETE'])
def delete_file(filename):
    success, message = vector_store.delete_document(filename)
    
    if success:
        # Also remove physical file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(file_path):
            os.remove(file_path)
            
    return jsonify({'success': success, 'message': message})

@app.route('/api/ask', methods=['POST'])
def ask_question():
    data = request.get_json()
    question = data.get('question', '')
    session_id = data.get('session_id', 'default')
    
    if not question:
        return jsonify({'success': False, 'message': 'No question provided'})
    
    # Get context from vector store
    search_results = vector_store.search(question, top_k=3)
    context = '\n'.join([result['content'] for result in search_results])
    
    # Get chat history for this session
    history = chat_sessions.get(session_id, [])
    
    # Generate response
    answer = chatbot.get_response(question, context, history)
    
    # Update chat history
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
        
    chat_sessions[session_id].append({
        'question': question,
        'answer': answer,
        'timestamp': datetime.now().isoformat()
    })
    
    # Keep only last 5 messages
    chat_sessions[session_id] = chat_sessions[session_id][-5:]
    
    return jsonify({
        'success': True,
        'answer': answer,
        'context_sources': [result['filename'] for result in search_results]
    })

@app.route('/api/sessions/<session_id>', methods=['GET'])
def get_session(session_id):
    history = chat_sessions.get(session_id, [])
    return jsonify({'success': True, 'history': history})

@app.route('/api/sessions/<session_id>', methods=['DELETE'])
def delete_session(session_id):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return jsonify({'success': True, 'message': 'Session deleted'})
    return jsonify({'success': False, 'message': 'Session not found'})

if __name__ == '__main__':
    app.run(debug=True)
