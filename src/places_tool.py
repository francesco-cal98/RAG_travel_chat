"""
places_tool.py — Wrap the Google Places API as a LangChain tool.
The LLM can call this tool when the user asks for real-time location data
(open hours, nearby places, ratings) that the static PDFs can't answer.
"""

import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")
PLACES_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"


def _search_places(query: str) -> list[dict]:
    """Call Places Text Search API and return raw results."""
    params = {
        "query": query,
        "key": PLACES_API_KEY,
    }
    response = requests.get(PLACES_URL, params=params, timeout=10)
    response.raise_for_status()
    return response.json().get("results", [])


def _get_details(place_id: str) -> dict:
    """Fetch opening hours and rating for a specific place."""
    params = {
        "place_id": place_id,
        "fields": "name,rating,opening_hours,formatted_address,editorial_summary",
        "key": PLACES_API_KEY,
    }
    response = requests.get(DETAILS_URL, params=params, timeout=10)
    response.raise_for_status()
    return response.json().get("result", {})


@tool
def find_places(query: str) -> str:
    """
    Search for places (restaurants, hotels, attractions, etc.) using Google Places.
    Use this tool when the user asks for real-time or location-specific information
    such as nearby places, opening hours, or ratings.

    Args:
        query: Natural language search query, e.g. 'best restaurants near Tiananmen Square Beijing'
    """
    results = _search_places(query)

    if not results:
        return "No places found for that query."

    # Take top 3 results and enrich with details
    output_lines = []
    for place in results[:3]:
        place_id = place.get("place_id")
        details = _get_details(place_id)

        name = details.get("name", place.get("name", "Unknown"))
        address = details.get("formatted_address", place.get("formatted_address", "N/A"))
        rating = details.get("rating", place.get("rating", "N/A"))
        summary = details.get("editorial_summary", {}).get("overview", "")

        hours_data = details.get("opening_hours", {})
        open_now = hours_data.get("open_now")
        if open_now is True:
            hours = "Open now"
        elif open_now is False:
            hours = "Closed now"
        else:
            hours = "Hours unknown"

        lines = [
            f"**{name}**",
            f"  Address: {address}",
            f"  Rating: {rating}/5",
            f"  Status: {hours}",
        ]
        if summary:
            lines.append(f"  About: {summary}")
        output_lines.append("\n".join(lines))

    return "\n\n".join(output_lines)


if __name__ == "__main__":
    # Quick test
    result = find_places.invoke("best restaurants near Tiananmen Square Beijing")
    print(result)
