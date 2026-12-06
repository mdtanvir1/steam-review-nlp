"""Checks of what could stop the crawler (robots.txt, Cloudflare, API access), kept as evidence."""
import json
from urllib import robotparser

import pandas as pd

# Text that appears on Cloudflare's "checking your browser" pages
CHALLENGE_MARKERS = ("cf-chl", "challenge-platform", "Just a moment...", "Attention Required! | Cloudflare")
HEADERS_TO_KEEP = ("server", "via", "x-cache", "cf-ray", "cf-cache-status", "content-type")


def check_robots(net, host, paths):
    """Read host/robots.txt and ask whether the crawler's User-Agent may fetch each path."""
    try:
        resp = net.get(host + "/robots.txt", raise_for_status=False)
    except Exception as err:                # host unreachable: record it rather than stop
        return [{"host": host, "path": p, "robots_txt_found": f"failed: {type(err).__name__}",
                 "allowed_for_our_crawler": None} for p in paths], ""
    found = resp.status_code == 200
    rp = robotparser.RobotFileParser()
    rp.parse(resp.text.splitlines() if found else [])   # no robots.txt = no stated limits
    rows = [{"host": host, "path": p, "robots_txt_found": found,
             "allowed_for_our_crawler": rp.can_fetch(net.cfg.user_agent, host + p)} for p in paths]
    return rows, (resp.text if found else "")


def inspect_response(name, resp):
    """Summarise one response: status, server headers, and any sign of Cloudflare."""
    h = {k: resp.headers.get(k, "") for k in HEADERS_TO_KEEP}
    body = resp.text[:20000]
    return {
        "check": name,
        "url": resp.url[:90],
        "status": resp.status_code,
        **h,
        "cloudflare_in_headers": "cloudflare" in h["server"].lower() or bool(h["cf-ray"]),
        "challenge_page": any(m in body for m in CHALLENGE_MARKERS),
        "kb": round(len(resp.content) / 1024, 1),
    }


def run_barrier_checks(net, sample_appid=1145360, sample_tag=19):
    """Robots rules for the paths the crawler uses, then one real request to each kind of page."""
    cfg = net.cfg
    robots_rows, robots_texts = [], {}
    for host, paths in {cfg.store_base: ["/search/", f"/app/{sample_appid}/"],
                        cfg.api_base: ["/IUserReviewsService/GetAppReviews/v1/"]}.items():
        rows, text = check_robots(net, host, paths)
        robots_rows += rows
        robots_texts[host] = text

    page_rows, api_reply = [], None
    pages = {
        "search page": (f"{cfg.store_base}/search/", {"tags": sample_tag, "category1": 998, "supportedlang": "english"}),
        "store page": (f"{cfg.store_base}/app/{sample_appid}/", {"l": "english"}),
        "reviews API": (f"{cfg.api_base}/IUserReviewsService/GetAppReviews/v1/",
                        {"input_json": json.dumps({"appid": sample_appid, "num_per_page": 1, "languages": ["english"]})}),
    }
    for name, (url, params) in pages.items():
        try:
            resp = net.get(url, params=params, raise_for_status=False)
        except Exception as err:            # record the failure: a blocked page is evidence too
            page_rows.append({"check": name, "url": url[:90], "status": f"failed: {type(err).__name__}"})
            continue
        page_rows.append(inspect_response(name, resp))
        if name == "reviews API" and resp.status_code == 200:
            try:
                api_reply = resp.json()
            except ValueError:
                api_reply = None
    return pd.DataFrame(robots_rows), pd.DataFrame(page_rows), robots_texts, api_reply


def describe_api_reply(reply):
    """Summarise the structure of the reviews API answer."""
    if reply is None:
        return "No JSON reply (see the status in the table above)."
    inner = reply.get("response", reply)
    reviews = inner.get("reviews", [])
    lines = [f"Top-level keys: {list(reply)}",
             f"Wrapped in 'response': {'response' in reply}",
             f"Keys inside: {list(inner)}",
             f"Reviews returned: {len(reviews)}"]
    if reviews:
        r = reviews[0]
        lines += [f"Fields in one review: {sorted(r)}",
                  f"Author fields: {sorted(r.get('author', {}))}",
                  f"Label (voted_up): {r.get('voted_up')} | words in review: {len(r.get('review', '').split())}"]
    return "\n".join(lines)
