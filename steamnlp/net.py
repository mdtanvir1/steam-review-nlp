"""Polite HTTP for the whole project: one session, a pause before every request,
back-off when Steam says "too many requests", and an optional disk cache."""
import time

import requests


class PoliteSession:
    def __init__(self, cfg):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": cfg.user_agent, "Accept-Language": "en-US,en;q=0.9"})
        self.request_count = 0

    def get(self, url, params=None, max_retries=5, timeout=30, raise_for_status=True):
        """GET with a pause first. Retries on HTTP 429 and server errors (5xx)."""
        for attempt in range(max_retries):
            time.sleep(self.cfg.delay_seconds)
            self.request_count += 1
            try:
                resp = self.session.get(url, params=params, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as err:
                wait = self.cfg.delay_seconds * 2 ** (attempt + 1)
                print(f"  {type(err).__name__} for {url}: waiting {wait:.0f}s, then retrying")
                time.sleep(wait)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = self._retry_wait(resp, attempt)
                print(f"  HTTP {resp.status_code} from {url}: waiting {wait:.0f}s, then retrying")
                time.sleep(wait)
                continue
            if raise_for_status:
                resp.raise_for_status()
            return resp
        raise RuntimeError(f"Gave up on {url} after {max_retries} attempts")

    def _retry_wait(self, resp, attempt):
        """Use Steam's Retry-After header if it gives seconds, else wait 3, 6, 12, 24... seconds."""
        try:
            return max(1, int(resp.headers.get("Retry-After", "")))
        except ValueError:
            return self.cfg.delay_seconds * 2 ** (attempt + 1)

    def get_text_cached(self, cache_name, url, params=None):
        """Return the page text, downloading it only if it is not already saved in data/raw/."""
        path = self.cfg.raw_dir / cache_name
        if path.exists():
            return path.read_text(encoding="utf-8")
        text = self.get(url, params).text
        path.write_text(text, encoding="utf-8")
        return text
