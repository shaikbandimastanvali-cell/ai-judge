import os
import streamlit as st
import requests
import re
from groq import Groq

# --- AI & API CONFIGURATION ---
@st.cache_resource
def get_groq_client():
    # Explicitly reads from Streamlit's secure secrets vault
    return Groq(api_key=st.secrets["GROQ_API_KEY"])

def advanced_query_analyzer(user_message, chat_history):
    """Agent 1: Multi-Turn Multilingual Query Analyzer & Intent Filter."""
    client = get_groq_client()
    
    history_context = ""
    for msg in chat_history:
        history_context += f"{msg['role']}: {msg['text']}\n"
        
    system_instruction = """
    You are a Senior Legal Analyst. Review the user's latest message alongside the past chat history.
    
    CRITICAL INTENT FILTER RULES:
    1. If the user's message is a greeting (e.g., "hi", "hello"), casual praise ("amazing", "cool"), or random gibberish ("aa", "xyz") without any real legal query or context, you MUST output exactly the single word: CASUAL.
    2. Otherwise, extract the primary criminal offenses, civil disputes, or legal actions implied.
    3. Output ONLY 3 to 5 space-separated English legal keywords for database querying. Do not include punctuation, markdown, or full sentences.
    """
    
    prompt = f"Chat History:\n{history_context}\nLatest User Message: {user_message}"
    
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

def fetch_kanoon_document(search_query):
    """Agent 2: Live Legal API Fetcher Engine."""
    KANOON_API_KEY = st.secrets.get("KANOON_API_KEY")
    if not KANOON_API_KEY:
        return None

    headers = {"Authorization": f"Token {KANOON_API_KEY}"}
    search_url = f"https://api.indiankanoon.org/search/?formInput={search_query}"
    
    try:
        search_response = requests.post(search_url, headers=headers)
        if search_response.status_code != 200 or not search_response.json().get("docs"):
            return None
            
        top_doc = search_response.json()["docs"][0]
        doc_id = top_doc.get("tid")
        title = top_doc.get("title")
        
        doc_url = f"https://api.indiankanoon.org/doc/{doc_id}/"
        doc_response = requests.post(doc_url, headers=headers)
        if doc_response.status_code == 200:
            raw_html = doc_response.json().get("doc", "")
            clean_text = re.sub(r'<[^>]+>', ' ', raw_html)
            clean_text = re.sub(r'\s+', ' ', clean_text).strip()
            return {"title": title, "text": clean_text[:12000]}
    except Exception:
        return None
    return None

def senior_judge_reasoner(user_message, chat_history, legal_context, is_casual=False):
    """Agent 3: The Ultra-Concise Senior Judge Reasoner."""
    client = get_groq_client()
    
    history_context = ""
    for msg in chat_history:
        history_context += f"{msg['role']}: {msg['text']}\n"

    if is_casual:
        system_instruction = """
        You are a polite Senior Judge. Respond to the user's casual message or greeting warmly, 
        and invite them to describe any legal scenario or question they have in plain language. Keep it to 1-2 sentences.
        """
    else:
        system_instruction = """
        You are a wise, highly experienced Senior Judge of the Supreme Court of India. 
        Analyze the user's situation using the provided legal database context.
        
        CRITICAL STRUCTURE RULES:
        You must format your response exactly in these four clean, micro-summarized sections using Markdown bolding. 
        Keep every section extremely brief, punchy, and scannable. Avoid long-winded paragraphs.
        
        **⚖️ THE VERDICT**
        (Max 2 sentences. A simple, direct summary of the legal situation.)
        
        **🚨 BNS & IPC PUNISHMENT**
        (Bullet points only. List specific section numbers and exact penalties like jail terms or fines. Be perfectly concise.)
        
        **📖 REAL-WORLD CASE EXAMPLE**
        (Max 2 sentences. Mention a real precedent or case name from the context and the crisp outcome.)
        
        **💡 JUDICIAL ADVICE**
        (Max 2 bullet points. Direct, practical next steps for a common citizen.)
        """
    
    prompt = f"Database Context:\n{legal_context}\n\nChat History:\n{history_context}\nUser's Current Issue: {user_message}"
    
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return completion.choices[0].message.content

# --- STREAMLIT UI ARCHITECTURE ---
st.set_page_config(page_title="Nyaya AI - Groq Engine", page_icon="⚖️", layout="centered")

st.title("⚖️ Nyaya AI: Supreme Assistant Engine")
st.caption("Advanced Conversational Multi-Agent RAG Pipeline over Indian Jurisprudence")
st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])

if user_input := st.chat_input("Describe the situation or ask a follow-up question..."):
    with st.chat_message("user"):
        st.markdown(user_input)
        
    with st.status("Senior Judge is evaluating context...", expanded=False) as status:
        status.update(label="🧠 Analyzing query intent...")
        search_keywords = advanced_query_analyzer(user_input, st.session_state.messages)
        
        if "ERROR:" in search_keywords:
            status.update(label="❌ Keyword Extraction Failed", state="error")
            st.error(search_keywords)
            st.stop()
            
        # Check if the message is casual chatter
        if search_keywords.upper() == "CASUAL":
            status.update(label="💬 Handling casual conversation...", state="running")
            judge_verdict = senior_judge_reasoner(user_input, st.session_state.messages, "", is_casual=True)
        else:
            st.write(f"**Generated Search Keywords:** `{search_keywords}`")
            status.update(label=f"📡 Querying databases for: '{search_keywords}'...")
            context_data = fetch_kanoon_document(search_keywords)
            
            if context_data:
                legal_context = f"Source Case: {context_data['title']}\nText: {context_data['text']}"
            else:
                legal_context = "No direct case precedents found in database. Rely on foundational legal logic."
                
            status.update(label="⚖️ Formulating concise judicial verdict...")
            judge_verdict = senior_judge_reasoner(user_input, st.session_state.messages, legal_context, is_casual=False)
            
        status.update(label="✅ Evaluation Complete", state="complete")

    with st.chat_message("assistant"):
        st.markdown(judge_verdict)
        
    st.session_state.messages.append({"role": "user", "text": user_input})
    st.session_state.messages.append({"role": "assistant", "text": judge_verdict})
