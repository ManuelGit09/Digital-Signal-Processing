
import atexit
import json
import os
import re
import shutil
import tempfile
import threading
import time
 
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
 
API_BASE = "http://localhost:1234/v1/"
API_KEY = "lm-studio"
MODEL = "qwen/qwen3-4b-2507"
db_file = "vector_store"
keyword_file = "keyword_store.json"
CLOSE_TAB_DELAY = 10  # seconds with no open tab before the saved document is deleted
 
 
def load_pdf_documents(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents
 
def split_documents_v1(documents):
    embeddings = OpenAIEmbeddings(
        openai_api_base=API_BASE,
        openai_api_key=API_KEY,
        check_embedding_ctx_length=False
    )
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile"
    )
    return splitter.split_documents(documents)
 
def create_db(docs, db_file):
    embedding = OpenAIEmbeddings(
        openai_api_base=API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False
    )
    vector_store = FAISS.from_documents(docs, embedding=embedding)
 
    # Save the vector store to a folder
    vector_store.save_local(db_file)
    return vector_store
 
def create_or_append_db(docs, db_file):
    embedding = OpenAIEmbeddings(
        openai_api_base=API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False
    )
    if os.path.exists(db_file):
        print("Appending to existing vector store...")
        vector_store = FAISS.load_local(db_file, embedding, allow_dangerous_deserialization=True)
        vector_store.add_documents(docs)
    else:
        print("Creating a new vector store...")
        vector_store = FAISS.from_documents(docs, embedding=embedding)
 
    vector_store.save_local(db_file)
    return vector_store
 
def load_db(db_file):
    # Load the vector store from a folder
    embedding = OpenAIEmbeddings(
        openai_api_base=API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False
    )
    return FAISS.load_local(db_file, embedding, allow_dangerous_deserialization=True)
 
# ----- Searches the PDF by keywords
class KeywordStore:
    def __init__(self, docs):
        self.docs = docs
 
    def as_retriever(self, search_kwargs=None):
        k = (search_kwargs or {}).get("k", 3)
        return BM25Retriever.from_documents(
            self.docs,
            k=k,
            preprocess_func=lambda text: re.findall(r"\w+", text.lower())
        )
 
def create_or_append_keyword_store(docs, file):
    all_docs = list(docs)
    if os.path.exists(file):
        all_docs = load_keyword_store(file).docs + all_docs
    with open(file, "w", encoding="utf-8") as f:
        json.dump(
            [{"page_content": d.page_content, "metadata": d.metadata} for d in all_docs],
            f, default=str
        )
    return KeywordStore(all_docs)
 
def load_keyword_store(file):
    with open(file, encoding="utf-8") as f:
        items = json.load(f)
    return KeywordStore([Document(page_content=i["page_content"], metadata=i["metadata"]) for i in items])
 
def create_chain(vector_store: FAISS = None, event: str = None):
    model = ChatOpenAI(model=MODEL, base_url=API_BASE, api_key=API_KEY, temperature=0)
 
    # No document loaded: normal chat that only uses the conversation history
    if vector_store is None:
        plain_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a good assistant."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}")
        ])
        return RunnablePassthrough.assign(answer=plain_prompt | model | StrOutputParser())
 
    prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are an good assistant that handles documents.\n"
            "Context: {context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    retriever_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation")
    ])
 
    # history aware retriever: rewrite the question using the chat history, then search
    rewrite_query = retriever_prompt | model | StrOutputParser()
 
    def history_aware_retrieve(inputs):
        if not inputs.get("chat_history"):
            return retriever.invoke(inputs["input"])
        return retriever.invoke(rewrite_query.invoke(inputs))
 
    # stuff documents chain: put the retrieved documents into the prompt
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
 
    stuff_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | model
        | StrOutputParser()
    )
 
    # retrieval chain: returns {"input", "chat_history", "context", "answer"}
    retrieval_chain = (
        RunnablePassthrough.assign(context=RunnableLambda(history_aware_retrieve))
        .assign(answer=stuff_chain)
    )
    return retrieval_chain
 
def process_chat(chain, question, chat_history):
    response = chain.invoke({
        "input": question,
        "chat_history": chat_history
    })
    return response["answer"]
 
# ----- Streamlit UI
def stream_chat(chain, question, chat_history):
    # same as process_chat, but yields the answer piece by piece
    for chunk in chain.stream({
        "input": question,
        "chat_history": chat_history
    }):
        if "answer" in chunk:
            yield chunk["answer"]
 
st.set_page_config(page_title="Eman Chatbot")
st.title("Welcome to Eman's Chatbot")
 
 
# ----- Delete the saved document files (Clear conversation, Ctrl+C, closing the tab)
def clear_saved_documents():
    shutil.rmtree(db_file, ignore_errors=True)
    try:
        os.remove(keyword_file)
    except OSError:
        pass
 
@st.cache_resource(show_spinner=False)
def start_cleanup():
    # Runs once when the server starts
    clear_saved_documents()                # leftovers from a previous run
    atexit.register(clear_saved_documents) # Ctrl+C / server stops
 
    def watch_tabs():
        # No browser tab connected for CLOSE_TAB_DELAY seconds -> delete the files.
        # The delay keeps a page refresh from deleting them.
        seen_tab = False
        empty_since = None
        while True:
            time.sleep(2)
            try:
                from streamlit.runtime import get_instance
                open_tabs = get_instance()._session_mgr.num_active_sessions()
            except Exception:
                continue
            if open_tabs > 0:
                seen_tab = True
                empty_since = None
            elif seen_tab:
                if empty_since is None:
                    empty_since = time.time()
                elif time.time() - empty_since >= CLOSE_TAB_DELAY:
                    clear_saved_documents()
                    seen_tab = False
                    empty_since = None
 
    threading.Thread(target=watch_tabs, daemon=True).start()
    return True
 
start_cleanup()
 
# Memory: chat_history keeps every question and answer of this conversation
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
 
# What is shown on the screen (includes attached files and notices, which the model does not need)
if "display" not in st.session_state:
    st.session_state.display = []
 
if "chain" not in st.session_state:
    if os.path.exists(db_file):
        st.session_state.chain = create_chain(load_db(db_file))
        st.session_state.doc_mode = "semantic"
    elif os.path.exists(keyword_file):
        st.session_state.chain = create_chain(load_keyword_store(keyword_file))
        st.session_state.doc_mode = "keyword"
    else:
        st.session_state.chain = create_chain(None)
        st.session_state.doc_mode = None
 
def process_pdf(uploaded_file):
    # your original steps: load -> split -> save to vector store -> new chain
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        file_path = tmp.name
    try:
        docs = load_pdf_documents(file_path)
    finally:
        os.remove(file_path)
    try:
        split_docs = split_documents_v1(docs)
        vector_store = create_or_append_db(split_docs, db_file)
        st.session_state.doc_mode = "semantic"
    except Exception:
        # No embedding model loaded in LM Studio: use keyword search instead
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        split_docs = splitter.split_documents(docs)
        vector_store = create_or_append_keyword_store(split_docs, keyword_file)
        st.session_state.doc_mode = "keyword"
    st.session_state.chain = create_chain(vector_store)
 
# Sidebar
with st.sidebar:
    st.header("CHATBOT")
    st.write("Made by Latayan, Manuel R")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.session_state.display = []
        # Also forget the uploaded document: go back to a normal chat
        st.session_state.chain = create_chain(None)
        st.session_state.doc_mode = None
        clear_saved_documents()
        st.rerun()
 
# Show the whole conversation
for m in st.session_state.display:
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["content"])
        elif m["content"]:
            st.markdown(m["content"])
        if m.get("file"):
            st.caption(f"Attached: {m['file']}")
 
# The attach button is inside the message box, on the left side
prompt = st.chat_input("Type your message...", accept_file=True, file_type=["pdf"])
if prompt:
    question = prompt.text
    pdf = prompt.files[0] if prompt.files else None
 
    with st.chat_message("user"):
        if question:
            st.markdown(question)
        if pdf:
            st.caption(f"Attached: {pdf.name}")
    st.session_state.display.append(
        {"role": "user", "content": question, "file": pdf.name if pdf else None}
    )
 
    # One assistant bubble: reads the PDF first (if attached), then answers the question
    with st.chat_message("assistant"):
        if pdf:
            with st.spinner("Reading the document..."):
                try:
                    process_pdf(pdf)
                except Exception as e:
                    notice = f"Could not process the document: {e}"
                    st.error(notice)
                    st.session_state.display.append(
                        {"role": "assistant", "content": notice, "error": True}
                    )
                    st.stop()
            if not question:
                notice = "Document is ready. You can ask me about it now."
                st.markdown(notice)
                st.session_state.display.append({"role": "assistant", "content": notice})
 
        if question:
            failed = False
            try:
                answer = st.write_stream(
                    stream_chat(st.session_state.chain, question, st.session_state.chat_history)
                )
            except Exception as e:
                failed = True
                answer = f"Something went wrong: {e}"
                st.error(answer)
            st.session_state.display.append({"role": "assistant", "content": answer, "error": failed})
            # Save this turn so the next question remembers it (errors are not saved)
            if not failed:
                st.session_state.chat_history.append(HumanMessage(content=question))
                st.session_state.chat_history.append(AIMessage(content=answer)) 