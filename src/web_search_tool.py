"""
web_search_tool.py — Wrap Tavily search as a callable for the chat graph.
Used when the user asks questions that need current web information
(news, recent events, live travel info not in the PDF guides).
"""

import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def web_search(query: str, max_results: int = 3) -> str:
    """
    Search the web using Tavily and return a formatted string of results.

    Args:
        query: Search query string
        max_results: Number of results to return (default 3)
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    response = client.search(
        query=query,
        max_results=max_results,
        include_answer=True,       # Tavily's own summary of the results
        search_depth="advanced",   # more thorough than "basic"
    )

    output_lines = []

    # Tavily's own synthesized answer (usually very good)
    if response.get("answer"):
        output_lines.append(f"Summary: {response['answer']}\n")

    # Individual source results
    for result in response.get("results", []):
        output_lines.append(
            f"Source: {result.get('url', 'N/A')}\n"
            f"{result.get('content', '')}\n"
        )

    return "\n---\n".join(output_lines) if output_lines else "No results found."


if __name__ == "__main__":
    result = web_search("best time to visit Beijing 2025")
    print(result)
