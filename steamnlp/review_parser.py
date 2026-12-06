"""Turn Steam Community review cards (HTML) into clean rows. No web requests here,
so it can be tested on saved pages and reused unchanged for the full crawl."""
import hashlib
import re
from datetime import date

import pandas as pd
from bs4 import BeautifulSoup

MONTHS = "january february march april may june july august september october november december".split()


def _number(text):
    """'2,207' -> 2207; None if there is no number."""
    m = re.search(r"\d[\d,]*", text or "")
    return int(m.group(0).replace(",", "")) if m else None


def parse_helpful(text):
    """'2,207 people found this review helpful<br>38 people found this review funny' -> (2207, 38)."""
    text = text or ""
    helpful = re.search(r"([\d,]+)\s+(?:people|person)\s+found this review helpful", text)
    funny = re.search(r"([\d,]+)\s+(?:people|person)\s+found this review funny", text)
    return (_number(helpful.group(1)) if helpful else 0, _number(funny.group(1)) if funny else 0)


def parse_hours(text):
    """'38.2 hrs on record (12.5 hrs at review time)' -> (38.2, 12.5)."""
    nums = re.findall(r"([\d,]+(?:\.\d+)?)\s*hrs?\b", text or "")
    vals = [float(n.replace(",", "")) for n in nums]
    return (vals[0] if vals else None, vals[1] if len(vals) > 1 else None)


def parse_posted(text, today=None):
    """'Posted: 12 March' / 'Posted: March 12, 2023' / '12 March, 2023' -> date. No year = this year."""
    today = today or date.today()
    t = (text or "").lower().replace("posted:", "").replace(",", " ")
    month = next((i + 1 for i, m in enumerate(MONTHS) if m in t or m[:3] in t.split()), None)
    nums = [int(n) for n in re.findall(r"\d+", t)]
    year = next((n for n in nums if n > 1900), today.year)
    day = next((n for n in nums if 1 <= n <= 31), None)
    if month is None or day is None:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def review_key(card):
    """A stable, anonymous ID: hash of the review's own link (which contains the profile)."""
    link = card.get("data-modal-content-url", "")
    return hashlib.sha256(link.encode()).hexdigest()[:16] if link else None


def review_text(card):
    """The review words only: drop the 'Posted' line and any badges inside the text block."""
    block = card.select_one(".apphub_CardTextContent")
    if block is None:
        return ""
    block = BeautifulSoup(str(block), "html.parser")      # copy, so the page itself is untouched
    for extra in block.select(".apphub_CardTextContent > div"):
        extra.decompose()
    return block.get_text("\n", strip=True)


def parse_review_cards(html, appid, today=None):
    """Every review card on a Steam Community reviews page -> list of dicts."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for card in soup.select("div.apphub_Card"):
        title = card.select_one(".vote_header .title")
        label = title.get_text(strip=True) if title else ""
        hours_total, hours_at_review = parse_hours(card.select_one(".hours").get_text(" ") if card.select_one(".hours") else "")
        helpful, funny = parse_helpful(card.select_one(".found_helpful").get_text(" ") if card.select_one(".found_helpful") else "")
        posted = card.select_one(".date_posted")
        comments = card.select_one(".apphub_CardCommentCount")
        text = review_text(card)
        rows.append({
            "review_key": review_key(card),
            "appid": int(appid),
            "label_text": label,
            "recommended": {"Recommended": True, "Not Recommended": False}.get(label),
            "review": text,
            "n_words": len(text.split()),
            "hours_on_record": hours_total,
            "hours_at_review": hours_at_review,
            "posted_date": parse_posted(posted.get_text(" ") if posted else "", today),
            "helpful_votes": helpful,
            "funny_votes": funny,
            "comment_count": _number(comments.get_text()) if comments else 0,
        })
    return rows


def check_parsed(rows):
    """Quick quality report: how many fields came out empty."""
    df = pd.DataFrame(rows)
    if df.empty:
        return "No review cards parsed."
    report = {
        "cards": len(df),
        "label missing": int(df["recommended"].isna().sum()),
        "text empty": int((df["n_words"] == 0).sum()),
        "hours missing": int(df["hours_on_record"].isna().sum()),
        "date missing": int(df["posted_date"].isna().sum()),
        "duplicate keys": int(df["review_key"].duplicated().sum()),
    }
    return report
