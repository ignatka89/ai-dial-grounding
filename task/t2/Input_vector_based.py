import asyncio
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `vector_based_grounding.png` to see the flow of app

# Provide System prompt. Goal is to explain LLM that in the user message will be provide rag context that is retrieved
# based on user question and user question and LLM need to answer to user based on provided context
SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about user information.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query based on semantic similarity search.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
- Be conversational and helpful in your responses.
- When presenting user information, format it clearly and include relevant details."""

# Should consist retrieved context and user question
USER_PROMPT = """## RAG CONTEXT:
{context}

## USER QUESTION: 
{query}"""


def format_user_document(user: dict[str, Any]) -> str:
    """Prepare context from user JSON in the same way as in `no_grounding.py` `join_context` method."""
    user_lines = ["User:"]
    for key, value in user.items():
        user_lines.append(f"  {key}: {value}")
    return "\n".join(user_lines)


class UserRAG:
    def __init__(self, embeddings: AzureOpenAIEmbeddings, llm_client: AzureChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        # Get all users (use UserClient)
        user_client = UserClient()
        all_users = user_client.get_all_users()
        
        # Prepare array of Documents where page_content is `format_user_document(user)` (you need to iterate through users)
        documents = [Document(page_content=format_user_document(user)) for user in all_users]
        
        # call `_create_vectorstore_with_batching` (don't forget that its async) and setup it as obj var `vectorstore`
        self.vectorstore = await self._create_vectorstore_with_batching(documents)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        # Split all `documents` on batches (100 documents in 1 batch). We need it since Embedding models have limited context window
        document_batches = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
        print(f"Creating vectorstore from {len(documents)} documents in {len(document_batches)} batches...")
        
        # Iterate through document batches and create array with tasks that will generate FAISS vector stores from documents:
        tasks = [FAISS.afrom_documents(batch, self.embeddings) for batch in document_batches]
        
        # Gather tasks with asyncio
        vectorstores = await asyncio.gather(*tasks)
        
        # Create `final_vectorstore` via merge of all vector stores:
        final_vectorstore = vectorstores[0]
        for vs in vectorstores[1:]:
            final_vectorstore.merge_from(vs)
        
        # Return `final_vectorstore`
        return final_vectorstore

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        # Make similarity search:
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
        
        # Create `context_parts` empty array (we will collect content here)
        context_parts = []
        
        # Iterate through retrieved relevant docs (pay attention that its tuple (doc, relevance_score)) and:
        for doc, relevance_score in results:
            # Filter by score threshold
            if relevance_score >= score:
                # add doc page content to `context_parts` and then print score and content
                context_parts.append(doc.page_content)
                print(f"Score: {relevance_score:.4f} - {doc.page_content[:100]}...")
        
        # Return joined context from `context_parts` with `\n\n` spliterator (to enhance readability)
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        """Make augmentation for USER_PROMPT via `format` method."""
        return USER_PROMPT.format(context=context, query=query)

    def generate_answer(self, augmented_prompt: str) -> str:
        # Create messages array with:
        # system prompt
        # user prompt
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=augmented_prompt)
        ]
        
        # Generate response
        response = self.llm_client.invoke(messages)
        
        # Return response content
        return response.content


async def main():
    # Create AzureOpenAIEmbeddings
    # embedding model 'text-embedding-3-small-1'
    # I would recommend to set up dimensions as 384
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=DIAL_URL,
        api_key=SecretStr(API_KEY),
        api_version="",
        model="text-embedding-3-small-1",
        dimensions=384
    )
    
    # Create AzureChatOpenAI
    llm_client = AzureChatOpenAI(
        azure_endpoint=DIAL_URL,
        api_key=SecretStr(API_KEY),
        api_version="",
        model="gpt-4o",
        temperature=0
    )

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            if not user_question:
                continue
            
            # Retrieve context
            print("\n🔍 Searching vectorstore...")
            context = await rag.retrieve_context(user_question, k=10, score=0.1)
            
            if not context:
                print("No relevant context found.")
                continue
            
            # Make augmentation
            augmented_prompt = rag.augment_prompt(user_question, context)
            
            # Generate answer and print it
            print("\n💬 Generating answer...")
            answer = rag.generate_answer(augmented_prompt)
            print("\n--- Answer ---")
            print(answer)
            print()


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce