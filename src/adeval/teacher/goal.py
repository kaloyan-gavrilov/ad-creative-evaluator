"""Campaign goal from outside the image.

The advertiser picks the button of the ad in Meta, so it says something about the goal that the
image cannot. A goal read from the image would be circular: the same pixels would give both the
context and the thing that is judged in that context.
"""

from typing import Literal
from urllib.parse import urlsplit

Goal = Literal["awareness", "sales", "leads"]

BUTTONS: dict[Goal, frozenset[str]] = {
    "sales": frozenset(
        {
            "BUY_NOW",
            "BUY_TICKETS",
            "GET_OFFER",
            "GET_OFFER_VIEW",
            "GET_PROMOTIONS",
            "ORDER_NOW",
            "SHOP_NOW",
            "SHOP_ON_RETAILER",
            "SUBSCRIBE",
        }
    ),
    "leads": frozenset(
        {
            "APPLY_NOW",
            "BOOK_A_CONSULTATION",
            "BOOK_NOW",
            "CALL_NOW",
            "CONTACT_US",
            "GET_IN_TOUCH",
            "GET_QUOTE",
            "INSTAGRAM_MESSAGE",
            "MESSAGE_PAGE",
            "REQUEST_TIME",
            "SIGN_UP",
            "WHATSAPP_MESSAGE",
        }
    ),
    "awareness": frozenset(
        {"LIKE_PAGE", "LISTEN_NOW", "VIEW_INSTAGRAM_PROFILE", "VISIT_PROFILE", "WATCH_MORE"}
    ),
}
LEAD_HOSTS = frozenset({"fb.me", "m.me", "wa.me", "api.whatsapp.com"})


def external_goal(cta_type: str | None, link_url: str | None) -> Goal | None:
    """None when the button does not tell, mostly LEARN_MORE and SEE_DETAILS.

    Those ads stay without a goal. Guessing one would put noise into the context feature.
    """
    for goal, buttons in BUTTONS.items():
        if cta_type in buttons:
            return goal
    try:
        host = urlsplit(link_url or "").hostname
    except ValueError:
        return None
    # Meta's own lead forms and chats use these hosts.
    return "leads" if host in LEAD_HOSTS else None
