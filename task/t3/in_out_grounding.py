import asyncio
import json
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr, BaseModel, Field
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# Chroma DB, async add documents: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.aadd_documents
# Chroma DB, get all records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.get
# Chroma DB, delete records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.delete
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

# Pydantic models for structured output
class HobbyUsers(BaseModel):
    """Model representing users grouped by hobby."""
    hobby: str = Field(description="The hobby name extracted from the query")
    user_ids: list[int] = Field(description="List of user IDs that have this hobby", default_factory=list)


class HobbiesResponse(BaseModel):
    """Model representing the structured response with hobbies and user IDs."""
    hobbies: dict[str, list[int]] = Field(
        description="Dictionary mapping hobby names to lists of user IDs",
        default_factory=dict
    )


# System prompt for NEE (Named Entity Extraction)
NEE_SYSTEM_PROMPT = """You are a Named Entity Extraction system specialized in identifying hobbies and interests from user queries.

Your task is to:
1. Analyze the user's query about hobbies or interests
2. Extract relevant hobby names mentioned or implied in the query
3. Match user IDs from the provided context to these hobbies based on their 'about_me' descriptions
4. Return a structured response mapping hobby names to lists of user IDs

## Instructions:
- Extract hobby names that are relevant to the user's query
- Match users whose 'about_me' section mentions or relates to these hobbies
- Be inclusive - if a user's description suggests they might have a hobby, include them
- Return only user IDs that are present in the provided context
- Group users by hobby in the response

## Response Format:
{format_instructions}"""


def format_user_document(user: dict[str, Any]) -> str:
    """Format user document with only id and about_me for embedding."""
    user_id = user.get('id', '')
    about_me = user.get('about_me', '')
    return f"User ID: {user_id}\nAbout me: {about_me}"


class HobbiesRAG:
    def __init__(self, embeddings: AzureOpenAIEmbeddings, llm_client: AzureChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore: Optional[Chroma] = None
        self.user_client = UserClient()
        self.current_user_ids: set[int] = set()

    async def __aenter__(self):
        print("🔎 Initializing vectorstore...")
        # Create Chroma vectorstore
        self.vectorstore = Chroma(
            embedding_function=self.embeddings,
            collection_name="hobbies_collection"
        )
        
        # Load all users at cold start
        await self._sync_vectorstore()
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _sync_vectorstore(self):
        """Synchronize vectorstore with current users - remove deleted and add new."""
        print("🔄 Synchronizing vectorstore...")
        
        # Get all current users
        all_users = self.user_client.get_all_users()
        current_user_ids = {user['id'] for user in all_users}
        
        # Get all IDs in vectorstore
        existing_ids = set()
        if self.vectorstore:
            try:
                # Get all documents from vectorstore
                all_docs = self.vectorstore.get()
                if all_docs and 'ids' in all_docs and all_docs['ids']:
                    # Extract user IDs from document IDs (format: "user_{id}")
                    for doc_id in all_docs['ids']:
                        if isinstance(doc_id, str) and doc_id.startswith('user_'):
                            try:
                                user_id = int(doc_id.split('_')[1])
                                existing_ids.add(user_id)
                            except (ValueError, IndexError):
                                continue
            except Exception as e:
                print(f"Warning: Could not get existing IDs (might be empty): {e}")
                # If vectorstore is empty, existing_ids will remain empty set
        
        # Find deleted users
        deleted_ids = existing_ids - current_user_ids
        if deleted_ids:
            print(f"🗑️  Removing {len(deleted_ids)} deleted users...")
            for user_id in deleted_ids:
                try:
                    self.vectorstore.delete(ids=[f"user_{user_id}"])
                except Exception as e:
                    print(f"Warning: Could not delete user {user_id}: {e}")
        
        # Find new users (or all users if vectorstore is empty)
        new_ids = current_user_ids - existing_ids
        if new_ids:
            print(f"➕ Adding {len(new_ids)} new users...")
            new_users = [user for user in all_users if user['id'] in new_ids]
            new_documents = [
                Document(
                    page_content=format_user_document(user),
                    metadata={"user_id": user['id']}
                )
                for user in new_users
            ]
            # Add documents with custom IDs
            if new_documents:
                document_ids = [f"user_{user['id']}" for user in new_users]
                await self.vectorstore.aadd_documents(new_documents, ids=document_ids)
        
        self.current_user_ids = current_user_ids
        print(f"✅ Synchronization complete. Total users: {len(current_user_ids)}")

    async def retrieve_and_extract(self, query: str, k: int = 20) -> HobbiesResponse:
        """Retrieve relevant users and extract hobbies with user IDs using NEE."""
        # Sync vectorstore first
        await self._sync_vectorstore()
        
        # Perform similarity search
        print(f"🔍 Searching for relevant users...")
        results = self.vectorstore.similarity_search(query, k=k)
        
        if not results:
            print("No relevant users found.")
            return HobbiesResponse()
        
        # Prepare context from retrieved documents
        context_parts = []
        for doc in results:
            context_parts.append(doc.page_content)
        
        context = "\n\n".join(context_parts)
        print(f"📄 Found {len(results)} relevant users")
        
        # Create PydanticOutputParser
        parser = PydanticOutputParser(pydantic_object=HobbiesResponse)
        
        # Create prompt template with format instructions
        prompt = ChatPromptTemplate.from_messages([
            ("system", NEE_SYSTEM_PROMPT),
            ("human", """## CONTEXT (Users with their IDs and about_me):
{context}

## USER QUERY:
{query}

Extract hobbies from the query and match user IDs from the context to these hobbies.""")
        ]).partial(format_instructions=parser.get_format_instructions())
        
        # Generate structured response
        print("🤖 Extracting hobbies and matching user IDs...")
        chain = prompt | self.llm_client | parser
        response = chain.invoke({"context": context, "query": query})
        
        return response

    async def ground_output(self, hobbies_response: HobbiesResponse) -> dict[str, list[dict[str, Any]]]:
        """Fetch full user information and verify user IDs (output grounding)."""
        print("🔍 Grounding output - fetching full user information...")
        
        grounded_result: dict[str, list[dict[str, Any]]] = {}
        
        for hobby, user_ids in hobbies_response.hobbies.items():
            grounded_users = []
            for user_id in user_ids:
                try:
                    # Fetch full user info
                    user_info = await self.user_client.get_user(user_id)
                    grounded_users.append(user_info)
                except Exception as e:
                    print(f"⚠️  Warning: User {user_id} not found or error: {e}")
                    # Skip invalid user IDs
            
            if grounded_users:
                grounded_result[hobby] = grounded_users
        
        return grounded_result


async def main():
    # Create AzureOpenAIEmbeddings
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

    async with HobbiesRAG(embeddings, llm_client) as rag:
        print("\n🎯 HOBBIES SEARCHING WIZARD")
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        print(" - Find users interested in hiking and camping")
        print(" - Who likes reading and writing?")
        print("\nType 'quit' or 'exit' to stop\n")
        
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            if not user_question:
                continue
            
            try:
                # Retrieve and extract hobbies with user IDs
                hobbies_response = await rag.retrieve_and_extract(user_question, k=20)
                
                # Ground output - fetch full user information
                result = await rag.ground_output(hobbies_response)
                
                # Print result as JSON
                print("\n--- Result ---")
                print(json.dumps(result, indent=2, ensure_ascii=False))
                print()
                
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
