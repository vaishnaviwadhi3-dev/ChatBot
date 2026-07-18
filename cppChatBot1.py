import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Page settings
st.set_page_config(
    page_title="C++ ChatBot",
    page_icon="💻",
    layout="wide"
)

st.title("💻 C++ ChatBot")
st.write("Ask any question related to C++.")


# Load database only once
@st.cache_resource
def load_vector_db():

    loader = TextLoader(
        "cppTextData.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    docs = splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(
        docs,
        embedding
    )

    return db


# Load database
db = load_vector_db()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
query = st.chat_input("Ask your C++ question...")


if query:

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)


    # Search similar documents
    docs = db.similarity_search(
        query,
        k=3
    )


    # Create answer
    answer = ""

    for i, doc in enumerate(docs, start=1):

        answer += f"### Result {i}\n"
        answer += doc.page_content
        answer += "\n\n"


    # Display answer
    with st.chat_message("assistant"):
        st.markdown(answer)


    # Save assistant message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )