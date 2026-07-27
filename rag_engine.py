import os
from dotenv import load_dotenv

load_dotenv()
# os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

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

# rag_engine.py, replace build_chain() body
def build_chain():
    embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)

    if os.path.exists("./chroma_db") and os.listdir("./chroma_db"):
        vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        print("✅ Loaded existing chroma_db (skipped re-embedding)")
    else:
        loader = DirectoryLoader("./clinic_docs", glob="*.txt", loader_cls=TextLoader)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
        print(f"✅ {len(chunks)} chunks embedded, chroma_db built")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature= 0.1)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT | llm | StrOutputParser()
    )
    return chain


def get_chain():
    return build_chain()

# if __name__ == "__main__":
#     chain = get_chain()
#     print(chain.invoke("What are your clinic hours?"))

