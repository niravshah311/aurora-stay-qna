
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    # Join the chunks into one readable block instead of a raw Python list
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
    You are an internal assistant for AuroraStay Hotels front-desk and guest-service staff.
    Answer the staff member's question about AuroraStay hotel policies using only the retrieved policy information.

    User Query:
    {query}

    Retrieved Policy Information:
    {context}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant details needed to answer the query completely, such as amounts, deadlines, times, property names, and limits.
    4. Do not omit important conditions, exceptions, approvals, or verification steps (for example "subject to availability", "manager approval", or "verify the live property profile") when they appear in the retrieved information.
    5. If the query names a specific property, use that property's values from the retrieved information. Do not substitute another property's values or the group baseline without saying so.
    6. Focus only on information directly relevant to the user's query and leave out unrelated policy details.
    7. Answer the specific question directly in the first sentence.
    8. Keep the answer concise, clear, and easy to understand (about 2 to 5 sentences).
    9. Do not invent fees, deadlines, refunds, exceptions, or property details, and do not promise refunds or waivers that the policy does not guarantee.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        Then suggest checking the live property profile or contacting the property team.
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
