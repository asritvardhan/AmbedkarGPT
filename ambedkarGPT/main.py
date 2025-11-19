"""
AmbedkarGPT - Windows Compatible (Latest LangChain API)
"""

from pathlib import Path

# Updated imports for LangChain v0.2+
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


def build_vectorstore(text_path, persist_dir="chroma_db"):
    loader = TextLoader(text_path, encoding="utf-8")
    docs = loader.load()

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=400,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    vectordb.persist()
    return vectordb


def build_rag_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    prompt = PromptTemplate.from_template("""
Use ONLY the provided context to answer.

Context:
{context}

Question:
{question}

Answer:
""")

    llm = Ollama(
        model="mistral",
        options={"temperature": 0.0, "max_tokens": 512}
    )

    rag_chain = (
        RunnableParallel({
            "context": retriever,
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
    )

    return rag_chain


def main():
    base = Path(__file__).parent
    speech = base / "speech.txt"
    chroma_dir = base / "chroma_db"

    if not speech.exists():
        print("speech.txt not found!")
        return

    if chroma_dir.exists() and any(chroma_dir.iterdir()):
        print("Loading existing ChromaDB...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vectordb = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=embeddings
        )
    else:
        print("Building vector store...")
        vectordb = build_vectorstore(str(speech), persist_dir=str(chroma_dir))

    qa_chain = build_rag_chain(vectordb)

    print("\nAmbedkarGPT — Ask anything about the speech (type 'exit' to quit)\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ["exit", "quit"]:
            break

        answer = qa_chain.invoke(question)
        print("\nANSWER:\n", answer, "\n")


if __name__ == "__main__":
    main()
