import asyncio
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `flow_diagram.png` to see the flow of app

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }

# Create AzureChatOpenAI client
llm_client = AzureChatOpenAI(
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    api_version="",
    model="gpt-4o",
    temperature=0
)

# Create TokenTracker
token_tracker = TokenTracker()

def join_context(context: list[dict[str, Any]]) -> str:
    """Format user data as a readable string for LLM context."""
    formatted_users = []
    for user in context:
        user_lines = ["User:"]
        for key, value in user.items():
            user_lines.append(f"  {key}: {value}")
        formatted_users.append("\n".join(user_lines))
    return "\n\n".join(formatted_users)


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")
    # Create messages array with system prompt and user message
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ]
    
    # Generate response (use `ainvoke`, don't forget to `await` the response)
    response = await llm_client.ainvoke(messages)
    
    # Get usage (hint, usage can be found in response metadata (its dict) and has name 'token_usage', that is also
    # dict and there you need to get 'total_tokens')
    token_usage = response.response_metadata.get('token_usage', {})
    total_tokens = token_usage.get('total_tokens', 0)
    
    # Add tokens to `token_tracker`
    token_tracker.add_tokens(total_tokens)
    
    # Print response content and `total_tokens`
    print(f"Response tokens: {total_tokens}")
    
    # Return response content
    return response.content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if user_question:
        print("\n--- Searching user database ---")

        # Get all users (use UserClient)
        user_client = UserClient()
        all_users = user_client.get_all_users()
        
        # Split all users on batches (100 users in 1 batch). We need it since LLMs have its limited context window
        batch_size = 100
        user_batches = [all_users[i:i + batch_size] for i in range(0, len(all_users), batch_size)]
        print(f"Split {len(all_users)} users into {len(user_batches)} batches")
        
        # Prepare tasks for async run of response generation for users batches:
        # create array tasks
        tasks = []
        # iterate through `user_batches` and call `generate_response` with these params:
        for batch in user_batches:
            # BATCH_SYSTEM_PROMPT (system prompt)
            # User prompt, you need to format USER_PROMPT with context from user batch and user question
            batch_context = join_context(batch)
            user_prompt = USER_PROMPT.format(context=batch_context, query=user_question)
            tasks.append(generate_response(BATCH_SYSTEM_PROMPT, user_prompt))
        
        # Run task asynchronously, use method `gather` form `asyncio`
        batch_results = await asyncio.gather(*tasks)
        
        # Filter results on 'NO_MATCHES_FOUND' (see instructions for BATCH_SYSTEM_PROMPT)
        filtered_results = [result for result in batch_results if result.strip() != "NO_MATCHES_FOUND"]
        
        # If results after filtration are present:
        if filtered_results:
            # combine filtered results with "\n\n" spliterator
            combined_results = "\n\n".join(filtered_results)
            
            # generate response with such params:
            # FINAL_SYSTEM_PROMPT (system prompt)
            # User prompt: you need to make augmentation of retrieved result and user question
            final_prompt = f"""## SEARCH RESULTS FROM BATCHES:
{combined_results}

## ORIGINAL USER QUESTION:
{user_question}"""
            
            final_answer = await generate_response(FINAL_SYSTEM_PROMPT, final_prompt)
            print("\n--- Final Answer ---")
            print(final_answer)
        else:
            # Otherwise print the info that `No users found matching`
            print("\nNo users found matching the search criteria.")
        
        # In the end print info about usage, you will be impressed of how many tokens you have used. (imagine if we have 10k or 100k users 😅)
        usage_summary = token_tracker.get_summary()
        print("\n--- Token Usage Summary ---")
        print(f"Total tokens used: {usage_summary['total_tokens']}")
        print(f"Number of batches: {usage_summary['batch_count']}")
        print(f"Tokens per batch: {usage_summary['batch_tokens']}")


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation