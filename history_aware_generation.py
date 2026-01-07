from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

# Load environment variables
load_dotenv()

# Connect to vector database
PERSIST_DIRECTORY = "db/chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embeddings
)

# ✅ Chat-capable open-source model
model = ChatOllama(
    model="mistral",
    temperature=0.2
)

# Conversation memory
chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")

    # 1️⃣ Rewrite question using history (history-aware retrieval)
    if chat_history:
        rewrite_messages = [
            SystemMessage(
                content="Rewrite the user's new question so it is standalone and searchable. Return ONLY the rewritten question."
            ),
            *chat_history,
            HumanMessage(content=user_question)
        ]

        rewrite_result = model.invoke(rewrite_messages)
        search_question = rewrite_result.content.strip()
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question

    # 2️⃣ Retrieve documents
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        preview = "\n".join(doc.page_content.split("\n")[:2])
        print(f"  Doc {i}: {preview}...")

    # 3️⃣ Build RAG prompt
    context = "\n".join(f"- {doc.page_content}" for doc in docs)

    rag_prompt = f"""
Answer the question using ONLY the information from the documents below.
If the answer is not present, say:
"I don't have enough information to answer that question."

Question:
{user_question}

Documents:
{context}
"""

    # 4️⃣ Generate answer
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        *chat_history,
        HumanMessage(content=rag_prompt)
    ]

    result = model.invoke(messages)
    answer = result.content

    # 5️⃣ Save conversation
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"Answer: {answer}")
    return answer

def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        ask_question(question)

if __name__ == "__main__":
    start_chat()
