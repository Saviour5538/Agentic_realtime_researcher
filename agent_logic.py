import torch
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.documents import Document

# 1. Setup LLM (Llama 3.2 is best for 8GB RAM)
llm = ChatOllama(model="llama3.2", temperature=0, streaming=True)

# 2. Setup Search with Metadata support
search_tool = DuckDuckGoSearchResults(output_format="list")

# --- NEW: Query Re-writing Step ---
# This chain transforms follow-up questions (e.g., "How old is he?") into 
# standalone search queries (e.g., "Donald Trump age") using history.
query_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given a conversation history and a follow-up question, rephrase the follow-up question to be a STANDALONE search query. If the question is already clear, just repeat it. Do not answer the question, just rephrase it."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

rewrite_chain = query_prompt | llm

def get_reranked_context(question, session_id):
    # Fetch history for the re-writer
    history = get_session_history(session_id).messages
    
    # Transform input into a standalone search query
    standalone_query_response = rewrite_chain.invoke({
        "input": question,
        "chat_history": history
    })
    standalone_query = standalone_query_response.content
    
    # Search using the SMART query
    raw_results = search_tool.invoke(standalone_query)
    
    # Wrap in Document objects
    docs = []
    for res in raw_results:
        content = f"Title: {res['title']}\nSnippet: {res['snippet']}"
        docs.append(Document(page_content=content, metadata={"source": res['link']}))
    
    if not docs:
        return "No relevant search results found.", []

    # Reranking logic
    reranker = FlashrankRerank(top_n=3)
    compressed_docs = reranker.compress_documents(docs, standalone_query)
    
    context_str = ""
    sources = []
    for i, d in enumerate(compressed_docs):
        context_str += f"\n---\nSOURCE {i+1}:\n{d.page_content}"
        sources.append(d.metadata['source'])
        
    return context_str, sources

# 3. Final Answer Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a Real-Time Research Assistant. 
    Use the Search Results below to answer the user's question. 
    If the results contain information from 2026, YOU MUST USE IT.
    Do not mention your knowledge cutoff if the answer is in the context.
    If the user makes a personal statement (like 'My favorite color is Blue'), 
    acknowledge it politely if relevant, but stay focused on the main research task."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "Search Results:\n{context}\n\nQuestion: {input}")
])

chain = prompt | llm

# 4. Memory Store
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

agent_executor = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)