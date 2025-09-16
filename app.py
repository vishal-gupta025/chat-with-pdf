import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:
    pdf_path = "uploaded.pdf"
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.6)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )

    # Chat history
    if "history" not in st.session_state:
        st.session_state.history = []

    # Display previous messages
    for role, msg in st.session_state.history:
        with st.chat_message("user" if role == "You" else "assistant"):
            st.markdown(msg)

    # Input stays at the bottom
    query = st.chat_input("Ask a question about your PDF...")

    if query:
        # Show user message
        st.session_state.history.append(("You", query))
        with st.chat_message("user"):
            st.markdown(query)

        # Get response
        response = qa_chain({"query": query})
        answer = response["result"]

        # Show bot message
        st.session_state.history.append(("Bot", answer))
        with st.chat_message("assistant"):
            st.markdown(answer)

        # Show sources
        with st.expander("📚 Sources"):
            for doc in response["source_documents"]:
                st.markdown(f"- Page {doc.metadata['page']}")
