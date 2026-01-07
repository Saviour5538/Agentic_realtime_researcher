# 🤖 Agentic Real-Time RAG Assistant
A privacy-first, local AI Agent that performs real-time web research using **Llama 3.2**, **LangChain**, and **DuckDuckGo**.



## 🌟 Why This Project Stands Out
Unlike basic RAG tutorials, this assistant implements **Agentic Workflows**:
- **Query Rewriting:** Automatically transforms ambiguous follow-up questions (e.g., "How old is he?") into standalone search queries based on chat history.
- **Reranking (FlashRank):** Uses a local Cross-Encoder to grade search results, ensuring only the most relevant "gold" data reaches the LLM.
- **Hardware Optimized:** Architected specifically for high-performance execution on limited hardware (8GB RAM) using quantized local models.

## 🏗️ Technical Stack
- **Orchestration:** LangChain (LCEL)
- **Model:** Llama 3.2 (3B) via Ollama
- **Retrieval:** DuckDuckGo Search API
- **Reranking:** FlashRank (Local)
- **UI:** Streamlit (Streaming enabled)

## 🛠️ Challenges & Engineering Solutions
### 1. Handling Conversational Context
* **Problem:** Standard RAG agents lose context when a user asks a follow-up question.
* **Solution:** Integrated a **Query Transformation** chain that uses the last 5 messages to generate a precise search query.

### 2. Eliminating Knowledge Cutoffs
* **Problem:** LLMs often default to their pre-trained knowledge (e.g., Dec 2023) instead of new search results.
* **Solution:** Engineered a **Strict Grounding Prompt** that mandates the use of retrieved context for factual queries.

## 🚀 Installation & Setup
1. **Ollama:** Download from [ollama.com](https://ollama.com) and run `ollama pull llama3.2`.
2. **Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
3. ***Run***
   ```bash 
   streamlit run app.py


