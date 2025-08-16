from typing import List

TEMPLATE = (
    "Subject: Quick question about {listing_name}\n\n"
    "Hi {name},\n\n"
    "I came across your place in {location} and loved the {amenities_mention}. "
    "We’re exploring partnerships with standout hosts in the area and think your listing could be a great fit. "
    "If you're open to it, I’d love to share a few ways other hosts nearby are increasing bookings while keeping control. "
    "No obligation—happy to send details or keep it brief.\n\n"
    "Best,\nShefali"
)

def draft_message(name: str, location: str, amenities: List[str], listing_name: str) -> str:
    am = amenities[:2] if amenities else []
    amenities_mention = ", ".join(am) if am else "setup"
    if not name or name.lower() in ['nan', 'none', '']:
        name = "there"
    if not location:
        location = "your area"
    return TEMPLATE.format(listing_name=listing_name, name=name, location=location, amenities_mention=amenities_mention)
