"""Deterministic live exchange-rate lookup with timestamp and clickable source (never uses LLM for numbers)."""

from __future__ import annotations

import re
from typing import Any

from ..llm_client import _get_client

CURRENCY_ALIASES = {
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "rs": "INR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "jpy": "JPY",
    "yen": "JPY",
    "aud": "AUD",
    "cad": "CAD",
    "sgd": "SGD",
    "aed": "AED",
    "chf": "CHF",
    "cny": "CNY",
    "yuan": "CNY",
}

_CURRENCY_NAMES = "|".join(sorted(CURRENCY_ALIASES.keys(), key=len, reverse=True))
_PAIR_PATTERN = re.compile(
    rf"(?:(?P<amount>\d+(?:\.\d+)?)\s+)?(?P<src>{_CURRENCY_NAMES})\s+(?:in\s+to|into|to|in|vs|/)\s+(?P<dst>{_CURRENCY_NAMES})\b",
    re.IGNORECASE,
)
_FX_CONTEXT_PATTERN = re.compile(
    r"\b(rate|exchange|value|worth|convert|conversion|price|current|today|now|how\s+much)\b",
    re.IGNORECASE,
)
_CODE_SKIP_PATTERN = re.compile(
    r"\b(write|generate|create|code|function|script|program|implement)\b",
    re.IGNORECASE,
)


def parse_currency_pair(text: str) -> tuple[str, str, float] | None:
    """Extract (base, target, amount) for exchange-rate questions, skipping code-writing prompts."""
    if _CODE_SKIP_PATTERN.search(text):
        return None
    m = _PAIR_PATTERN.search(text)
    if not m:
        return None
    if not (_FX_CONTEXT_PATTERN.search(text) or m.group("amount")):
        return None
    src = CURRENCY_ALIASES[m.group("src").lower()]
    dst = CURRENCY_ALIASES[m.group("dst").lower()]
    if src == dst:
        return None
    amount = float(m.group("amount")) if m.group("amount") else 1.0
    return src, dst, amount


async def fetch_exchange_rate(
    base: str,
    target: str,
    amount: float = 1.0,
) -> tuple[str, list[dict[str, str]]]:
    """Fetch exact FX rate from free APIs with timestamp and clickable source. Never invents a number."""
    client = _get_client()
    endpoints = (
        ("open.er-api.com", f"https://open.er-api.com/v6/latest/{base}", f"https://open.er-api.com/v6/latest/{base}"),
        (
            "api.frankfurter.dev",
            f"https://api.frankfurter.dev/v1/latest?base={base}&symbols={target}",
            f"https://api.frankfurter.dev/v1/latest?base={base}&symbols={target}",
        ),
    )

    for domain, url, source_url in endpoints:
        try:
            resp = await client.get(url, timeout=6.0)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            rate = data.get("rates", {}).get(target)
            if not isinstance(rate, (int, float)):
                continue
            updated = data.get("time_last_update_utc") or data.get("date") or "unknown time"
            converted = amount * float(rate)
            amt_str = f"{amount:g}"
            answer = (
                f"### Direct Answer\n"
                f"**{amt_str} {base} = {converted:,.4f} {target}** *(last updated: {updated})*\n\n"
                f"### Details\n"
                f"- **Unit rate:** 1 {base} = {float(rate):,.4f} {target}\n"
                f"- **Last updated:** {updated}\n"
                f"- **Source:** [{domain}]({source_url})\n\n"
                f"*Live market rates fluctuate continuously; verify with your bank before converting.*"
            )
            sources = [{"title": f"{base}/{target} rate ({domain})", "url": source_url, "domain": domain}]
            return answer, sources
        except Exception:
            continue

    return (
        f"Live exchange rate for **{base}/{target}** is currently unavailable (rate APIs could not be reached). "
        "Please try again later.",
        [],
    )
