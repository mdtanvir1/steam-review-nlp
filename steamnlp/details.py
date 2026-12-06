"""Open each chosen game's store page (Selenium), pass the age check if shown,
read the details (BeautifulSoup), and replace games that fail with the next backup."""
import pandas as pd
from bs4 import BeautifulSoup
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select

PAGE_READY_CSS = "#appHubAppName"
AGE_COOKIES = {"birthtime": "283993201", "lastagecheckage": "1-January-1979",
               "mature_content": "1", "wants_mature_content": "1"}
# Store genres that mark software rather than a game: such entries are skipped
NON_GAME_GENRES = {"Utilities", "Game Development", "Software Training", "Design & Illustration",
                   "Animation & Modeling", "Video Production", "Audio Production", "Photo Editing",
                   "Web Publishing", "Education", "Accounting"}
# Player-voted tags that mark a tool rather than a game. Kept narrow on purpose:
# "Software" or "Game Development" would also exclude real games (e.g. Rocksmith, TRY AGAIN).
NON_GAME_TAGS = {"Utilities"}


def set_age_cookies(browser, cfg):
    """Tell Steam the age check was passed (the form below is the backup)."""
    browser.get(f"{cfg.store_base}/robots.txt")          # a light page on the store's domain
    for name, value in AGE_COOKIES.items():
        browser.driver.add_cookie({"name": name, "value": value, "path": "/"})


def pass_age_check(browser):
    """Fill in the age-check form if it is showing. True if it was submitted."""
    try:
        Select(browser.driver.find_element(By.ID, "ageYear")).select_by_value("1990")
        browser.driver.find_element(By.ID, "view_product_page_btn").click()
        return True
    except NoSuchElementException:
        return False


def fetch_store_page(browser, cfg, appid):
    """Returns (html or None, status). Pages are saved, so each game is loaded once."""
    cache = cfg.raw_dir / f"app_{appid}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8"), "cache"
    browser.get(f"{cfg.store_base}/app/{appid}/?l=english")
    status = "loaded"
    if "agecheck" in browser.url:
        status = "age check passed" if pass_age_check(browser) else "age check: no form"
    if not browser.wait_for(PAGE_READY_CSS):
        return None, status + " -> page did not load"
    html = browser.html
    cache.write_text(html, encoding="utf-8")
    return html, status


def _game_price(soup):
    """Price from the first purchase box that shows one (the game itself),
    skipping bundles and boxes without a price, such as demos."""
    for box in soup.select("div.game_area_purchase_game"):
        if "bundle" in " ".join(box.get("class", [])).lower():
            continue
        el = box.select_one("div.discount_final_price") or box.select_one("div.game_purchase_price")
        if el and el.get_text(strip=True):
            return el.get_text(" ", strip=True)
    return None


def parse_store_page(html):
    soup = BeautifulSoup(html, "html.parser")

    def text_of(css):
        el = soup.select_one(css)
        return el.get_text(" ", strip=True) if el else None

    genres = [a.get_text(strip=True) for a in soup.select("#genresAndManufacturer a[href*='/genre/']")]
    tags = [a.get_text(strip=True) for a in soup.select("a.app_tag")][:20]
    return {
        "name": text_of(PAGE_READY_CSS),
        "store_genres": "; ".join(genres),
        "tags": "; ".join(tags),
        "release_date": text_of("div.release_date div.date"),
        "price": _game_price(soup),
        "developers": "; ".join(a.get_text(strip=True) for a in soup.select("#developers_list a")),
        "is_software": bool(set(genres) & NON_GAME_GENRES or set(tags) & NON_GAME_TAGS),
    }


def collect_details(browser, cfg, ranked, max_tries_per_stratum=5):
    """Walk each stratum's candidates in pick_rank order until one game passes.
    Returns (chosen games with details, log of every candidate tried)."""
    set_age_cookies(browser, cfg)
    chosen, log = [], []
    strata = ranked.groupby(["genre", "band", "rating_group"], sort=False)
    for (genre, band, group), pool in strata:
        for _, cand in pool.sort_values("pick_rank").head(max_tries_per_stratum).iterrows():
            html, status = fetch_store_page(browser, cfg, cand["appid"])
            entry = {"genre": genre, "band": band, "rating_group": group, "pick_rank": cand["pick_rank"],
                     "appid": cand["appid"], "title": cand["title"], "status": status}
            if html is None:
                log.append({**entry, "result": "skipped: " + status})
                continue
            info = parse_store_page(html)
            if info["is_software"]:
                log.append({**entry, "result": f"skipped: software ({info['store_genres']})"})
                continue
            log.append({**entry, "result": "chosen"})
            chosen.append({**cand.to_dict(), **info, "page_status": status})
            break
        else:
            print(f"Warning: no usable game for {genre} / {band} / group {group}")
    return pd.DataFrame(chosen), pd.DataFrame(log)


def check_details(details):
    """How complete is each field from the store pages?"""
    return {"games": len(details),
            **{f"{c} missing": int(details[c].isna().sum() + (details[c] == "").sum())
               for c in ["name", "store_genres", "release_date", "developers"]}}
