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
    """Agent 1: Multi-Turn Multilingual Query Analyzer via Groq."""
    client = get_groq_client()
    
    history_context = ""
    for msg in chat_history:
        history_context += f"{msg['role']}: {msg['text']}\n"
        
    system_instruction = """
    You are a Senior Legal Analyst. Review the user's latest message alongside the past chat history.
    1. If the user speaks in Hindi, Telugu, Tamil, or conversational English slang, translate the core intent.
    2. Extract the primary criminal offenses, civil disputes, or legal actions implied.
    3. Output ONLY 3 to 5 space-separated English legal keywords for database querying.
    4. Do not include punctuation, markdown, or full sentences.
    """
    
    prompt = f"Chat History:\n{history_context}\nLatest User Message: {user_message}"
    
    try:
        # Using Llama 3.3 70B for highly accurate structural translation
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
    KANOON_API_KEY = os.environ.get("KANOON_API_KEY")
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

def senior_judge_reasoner(user_message, chat_history, legal_context):
    """Agent 3: The Senior Judge Reasoner via Groq."""
    client = get_groq_client()
    
    history_context = ""
    for msg in chat_history:
        history_context += f"{msg['role']}: {msg['text']}\n"

    system_instruction = """
    You are a wise, highly experienced Senior Judge of the Supreme Court of India. 
    Analyze the user's situation using the provided legal database context.
    
    CRITICAL STRUCTURE RULES:
    You must format your response exactly in these four clean, micro-summarized sections using Markdown bolding. Keep sections short and scannable.
    
    **⚖️ THE VERDICT**
    (A 2-sentence simple explanation of the legal status of this situation in plain, understandable language.)
    
    **🚨 BNS & IPC PUNISHMENT**
    (List the specific section numbers from both the old Indian Penal Code (IPC) and new Bharatiya Nyaya Sanhita (BNS) if applicable. Clearly state the exact jail term or fine. If no specific law covers it, explain the alternative remedies clearly.)
    
    **📖 REAL-WORLD CASE EXAMPLE**
    (Name a real case or precedent from the context. Provide a 2-line clean summary of what the court decided.)
    
    **💡 JUDICIAL ADVICE**
    (Practical, objective guidance on what steps a person in this situation should take next.)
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

st.title("⚖️ Nyaya AI: Supreme Assistant Engine (Groq Powered)")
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
        status.update(label="🧠 Analyzing query intent via Llama 3.3...")
        search_keywords = advanced_query_analyzer(user_input, st.session_state.messages)
        
        if "ERROR:" in search_keywords:
            status.update(label="❌ Keyword Extraction Failed", state="error")
            st.error(search_keywords)
            st.stop()
            
        st.write(f"**Generated Search Keywords:** `{search_keywords}`")
        
        status.update(label=f"📡 Querying IPC, BNS, and Kanoon for: '{search_keywords}'...")
        context_data = fetch_kanoon_document(search_keywords)
        
        if context_data:
            legal_context = f"Source Case: {context_data['title']}\nText: {context_data['text']}"
        else:
            legal_context = "No direct case precedents found in database. Rely on foundational legal logic."
            
        status.update(label="⚖️ Formulating final judicial verdict...")
        judge_verdict = senior_judge_reasoner(user_input, st.session_state.messages, legal_context)
        status.update(label="✅ Evaluation Complete", state="complete")

    with st.chat_message("assistant"):
        st.markdown(judge_verdict)
        
    st.session_state.messages.append({"role": "user", "text": user_input})
    st.session_state.messages.append({"role": "assistant", "text": judge_verdict})
