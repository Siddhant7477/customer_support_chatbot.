import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

EMBED_MODEL = "all-MiniLM-L6-v2"

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful WhatsApp assistant for a dental clinic.
Answer ONLY from the context below. Keep replies under 3 sentences.
If you don't know, say: "Please call us for more details."

Context: {context}
Question: {question}
Answer:"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_chain():
    loader = DirectoryLoader("./clinic_docs", glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature=0.2)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    print(f"✅ {len(chunks)} chunks loaded, chain ready")
    return chain


def get_chain():
    return build_chain()

if __name__ == "__main__":
    chain = get_chain()
    print(chain.invoke("What are your clinic hours?"))

