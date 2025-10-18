import os
import pinecone
from langchain.vectorstores.pinecone import Pinecone
import app.chat.embeddings.openai as embeddings
from app.chat.models import ChatArgs

pinecone.Pinecone(
    api_key=os.getenv("PINECONE_API_KEY"),
    environment=os.getenv("PINECONE_ENV_NAME"),
)

vector_store = Pinecone.from_existing_index(
    index_name=os.getenv("PINECONE_INDEX_NAME"),
    embedding=embeddings.embeddings,
)

def build_retriever(chat_args: ChatArgs):
    search_kwargs = {
        "filter": {
            "pdf_id": chat_args.pdf_id,
        }
    }

    return vector_store.as_retriever(
        search_kwargs=search_kwargs,
    )