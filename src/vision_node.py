"""
vision_node.py — Identifies what's in a travel photo using Llama 4 Scout,
then enriches the answer with a live Tavily web search.
"""

import os
import base64
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

import sys
sys.path.insert(0, str(Path(__file__).parent))
from web_search_tool import web_search

load_dotenv()

VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
LLM_MODEL    = "llama-3.3-70b-versatile"


def encode_image(image_bytes: bytes) -> str:
    """Convert raw image bytes to a base64 string for the API."""
    return base64.standard_b64encode(image_bytes).decode("utf-8")


def identify_image(image_bytes: bytes, user_question: str) -> str:
    """
    Send image + question to Llama 4 Scout.
    Returns a description including what the place/thing is and where it likely is.
    """
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    b64 = encode_image(image_bytes)

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
                {
                    "type": "text",
                    "text": (
                        f"You are a travel expert. Look at this image and:\n"
                        f"1. Identify what is shown (place, monument, food, etc.)\n"
                        f"2. State the likely location (city, country)\n"
                        f"3. Give a 2-sentence description\n\n"
                        f"User question: {user_question}\n\n"
                        f"Be specific and concise."
                    ),
                },
            ],
        }],
        max_tokens=400,
    )
    return response.choices[0].message.content


def make_vision_node(llm):
    """
    Returns the vision graph node.
    Flow: identify image → web search → synthesize answer.
    """

    synthesize_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are a travel assistant. The user has shared a photo.\n\n"
            "Image analysis:\n{vision_result}\n\n"
            "Web search results about this place:\n{web_results}\n\n"
            "Combine both to give a rich, helpful travel answer. "
            "Include practical tips if relevant."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    plain_llm = ChatGroq(
        model=LLM_MODEL, temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY")
    )

    def vision_node(state: dict) -> dict:
        image_bytes   = state["image_bytes"]
        last_question = state["messages"][-1].content or "What is this place?"

        # Step 1: identify what's in the image
        print("[vision] identifying image...")
        vision_result = identify_image(image_bytes, last_question)
        print(f"[vision] {vision_result[:100]}...")

        # Step 2: search web for more info about what was identified
        search_query = f"{vision_result[:120]} travel guide"
        print(f"[web after vision] {search_query}")
        web_results = web_search(search_query)

        # Step 3: synthesize into a final answer
        answer = (synthesize_prompt | plain_llm | StrOutputParser()).invoke({
            "vision_result": vision_result,
            "web_results":   web_results,
            "messages":      state["messages"],
        })

        return {"messages": [AIMessage(content=answer)]}

    return vision_node