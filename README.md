# 🤖 BRD Agent: Autonomous Agentic RAG System

<div align="center">
  <a href="https://shriyash-04-brd-agent.hf.space" target="_blank">
    <img src="https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-orange?style=for-the-badge&logo=huggingface" alt="Live Demo">
  </a>
</div>

## 🚀 Live Application
**The application is live and running on Hugging Face Spaces:**
👉 **[Click here to view the live app on Hugging Face](https://shriyash-04-brd-agent.hf.space)**

*(Note: Replace the URL above with your actual Hugging Face Space URL!)*

---

## 🧠 System Architecture & AI Engineering Highlights

This project is a production-grade, multi-agent AI system designed to automate the generation of Business Requirement Documents (BRDs). It is built with a strong focus on **Agentic Workflows**, **RAG (Retrieval-Augmented Generation)**, and **Cost/Latency Optimization**, showcasing advanced AI engineering principles.

### 1. Multi-Agent Orchestration (LangGraph)
The core of the system is a deterministic state machine powered by **LangGraph**. It orchestrates a pipeline of specialized agents passing a shared state:
- **Requirement Analyzer Agent:** Extracts structured JSON data (Stakeholders, Functional/Non-Functional requirements, Risks) from unstructured text.
- **Gap Analysis Agent (Local):** A Python-native, rule-based agent that evaluates completeness and flags ambiguities *without* invoking an LLM.
- **Knowledge Retrieval Agent (RAG):** Queries the local vector database for historical project context.
- **BRD Writer Agent:** Synthesizes the final document using context from all previous agents.
- **Review Agent (Local):** Validates the final structure and assigns a completeness score.

### 2. Retrieval-Augmented Generation (RAG)
- **Vector Database:** Integrates **ChromaDB** for persistent local vector storage of past BRDs and requirements.
- **Embeddings:** Utilizes the `all-MiniLM-L6-v2` model via **Sentence Transformers**. Embeddings are generated entirely locally on CPU, keeping private data out of API payloads and eliminating embedding API costs.

### 3. API Optimization & Cost Efficiency
A major architectural focus was minimizing external API dependency. The system generates complex, multi-page BRDs using a **Maximum of 2 LLM API Calls**:
1. Initial structured data extraction.
2. Final BRD synthesis.

All intermediate validation, gap analysis, vector similarity search, and quality review are executed locally in Python. This drastically reduces token usage, prevents hallucination loops, and minimizes latency.

## 🛠️ Technical Stack

- **AI / LLM:** Google Gemini 2.5 (`google-genai` SDK)
- **Agent Framework:** LangGraph (`StateGraph`)
- **Vector Store:** ChromaDB
- **Embeddings:** Sentence Transformers (Local)
- **Backend:** FastAPI (Python 3.11)
- **Frontend:** Vanilla HTML/CSS/JS + Jinja2 (Dynamic UI with real-time pipeline status)
- **Deployment:** Docker (Optimized for Hugging Face Spaces)

## 💻 Local Development Setup

1. **Clone & Install**
```bash
git clone https://github.com/shriyashkulkarni4-oss/BRD_Agent1_Shriyash.git
cd brd-agent
pip install -r requirements.txt
```

2. **Environment Variables**
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

3. **Run the Application**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Then navigate to `http://localhost:8000`.

## 📁 Core Project Structure
```text
app/
├── agents/             # LangGraph Multi-Agent implementation
│   ├── orchestrator.py # StateGraph pipeline definition
│   ├── brd_writer_agent.py
│   └── ...             # Individual agent logic
├── services/           # RAG, Chunking, and DB interaction
├── database/           # ChromaDB persistent client
├── routes/             # FastAPI Endpoints
└── templates/          # Jinja2 Frontend templates
```
