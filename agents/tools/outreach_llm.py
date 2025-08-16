import os
from typing import List, Optional
from openai import OpenAI

SYSTEM_PROMPT = """You are a polite business development assistant.
Draft concise, respectful outreach for potential short-term rental hosts.
Constraints: do not make promises; include opt-out; reflect 1–2 amenities or location details; <=120 words."""

def llm_draft_message(name, location, amenities, listing_name,
                      tone: str = "professional", model: Optional[str] = None) -> str:
    """
    Always uses an LLM to draft an outreach message.
    Raises an error if API key or model are missing.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Cannot proceed without LLM.")

    model = model or os.environ.get("GI_LLM_MODEL", "gpt-4o-mini")
    base_url = os.environ.get("OPENAI_BASE_URL")

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    user_prompt = (
        f"Prospect: {name or 'there'}, Location: {location or 'their area'}, "
        f"Amenities: {', '.join(amenities[:3]) if amenities else 'amenities'}, "
        f"Listing: {listing_name}, Tone: {tone}"
    )

    print(f"[Outreach] Calling LLM model={model} endpoint={base_url or 'api.openai.com'}")

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
