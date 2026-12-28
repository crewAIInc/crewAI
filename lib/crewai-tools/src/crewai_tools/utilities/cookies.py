"""Keep a configured cookie on the site it was set for."""

import logging

from urllib3.util import parse_url


logger = logging.getLogger(__name__)


def cookies_for_url(
    cookies: dict[str, str] | None,
    domain: str | None,
    url: str,
    fixed_url: str | None,
) -> dict[str, str]:
    """Return the cookies to send to a URL, which the agent may have chosen.

    Args:
        cookies: The configured cookies.
        domain: The site the cookies are for, subdomains included.
        url: The URL about to be fetched.
        fixed_url: The URL set by the developer, trusted when there is no domain.

    Returns:
        The cookies if the URL is on their site, else an empty dict.
    """
    if not cookies:
        return {}
    # requests connects to the host urllib3 reads, which urlparse can read differently.
    host = parse_url(url).host or ""
    site = (domain or "").lstrip(".").lower()
    if site:
        return cookies if host == site or host.endswith(f".{site}") else {}
    if url == fixed_url:
        return cookies
    logger.warning(
        "The configured cookie was not sent to %s. Add a 'domain' to the cookie to "
        "say which site it is for.",
        host,
    )
    return {}
