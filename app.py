import streamlit as st
import time
from agent_logic import agent_executor, get_reranked_context, store

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🤖", layout="wide")

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Control Panel")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        if "user_session_1" in store:
            del store["user_session_1"]
        st.rerun()
    st.info("Uses Llama 3.2 (Local) + DuckDuckGo + FlashRank Reranking.")

# --- MAIN CHAT ---
st.title("🤖 Agentic Real-Time Assistant")
st.markdown("---")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Chat Input
if user_input := st.chat_input("Ask me about news, tech, or anything today..."):
    # 1. Show User Message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Start Assistant Logic
    with st.chat_message("assistant"):
        # UI Status Container
        with st.status("🚀 Researching...", expanded=True) as status:
            st.write("🌐 Scraping latest web data...")
            
            # Passing "user_session_1" to enable query rewriting via history
            context, sources = get_reranked_context(user_input, "user_session_1")
            
            st.write("🧠 Re-ranking results for precision...")
            time.sleep(0.2) # Reduced sleep for faster feel
            
            st.write("✍️ Generating grounded response...")
            status.update(label="✅ Research Complete!", state="complete", expanded=False)

        # --- 3. GENERATE RESPONSE (STREAMING ENABLED) ---
        message_placeholder = st.empty()
        full_response = ""
        
        # Use .stream() instead of .invoke() for a snappy feel
        # This sends chunks of text as soon as they are ready
        for chunk in agent_executor.stream(
            {"input": user_input, "context": context},
            config={"configurable": {"session_id": "user_session_1"}}
        ):
            # LangChain 0.3+ emits chunks. We check for content to append.
            if hasattr(chunk, 'content'):
                full_response += chunk.content
                # The "▌" acts as a typing cursor
                message_placeholder.markdown(full_response + "▌")
        
        # Add clickable sources after the main stream finishes
        if sources:
            full_response += "\n\n**Sources:**\n"
            for i, url in enumerate(sources):
                full_response += f"{i+1}. [{url}]({url})\n"
        
        # Final render to remove the cursor and show sources
        message_placeholder.markdown(full_response)
    
    # Save Assistant Message to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})