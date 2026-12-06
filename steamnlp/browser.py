"""One Selenium browser for the whole project: polite page loads, scrolling until
more items stop appearing, and saving pages. Used for search, store and review pages."""
import time

from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


class Browser:
    def __init__(self, cfg):
        self.cfg = cfg
        opts = Options()
        if cfg.headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1400,1000")
        opts.add_argument("--lang=en-US")
        self.driver = webdriver.Chrome(options=opts)       # Selenium Manager finds ChromeDriver
        self.driver.set_page_load_timeout(45)
        # Normal Chrome User-Agent plus contact details, so Steam can see who is crawling
        base_ua = self.driver.execute_script("return navigator.userAgent").replace("HeadlessChrome", "Chrome")
        self.user_agent = f"{base_ua} {cfg.user_agent}"
        self.driver.execute_cdp_cmd("Network.setUserAgentOverride", {"userAgent": self.user_agent})
        self.page_loads = 0

    # Context manager: Chrome always closes, even after an error
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.quit()

    def get(self, url):
        """Open a page after the polite pause."""
        time.sleep(self.cfg.delay_seconds)
        self.driver.get(url)
        self.page_loads += 1

    def count(self, css):
        return len(self.driver.find_elements(By.CSS_SELECTOR, css))

    def wait_for(self, css, timeout=20):
        """Wait until at least one element matches; False if it never appears."""
        try:
            WebDriverWait(self.driver, timeout).until(lambda d: d.find_elements(By.CSS_SELECTOR, css))
            return True
        except TimeoutException:
            return False

    def scroll_until(self, css, target, max_scrolls, wait=15):
        """Scroll to the bottom repeatedly until `target` items match `css`,
        or nothing new loads. Returns the item count after each scroll (for the log)."""
        counts = [self.count(css)]
        for _ in range(max_scrolls):
            if counts[-1] >= target:
                break
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            try:
                WebDriverWait(self.driver, wait).until(lambda d: len(d.find_elements(By.CSS_SELECTOR, css)) > counts[-1])
            except TimeoutException:
                break                                       # nothing more loaded
            time.sleep(self.cfg.delay_seconds)              # polite pause between "pages"
            counts.append(self.count(css))
        return counts

    @property
    def html(self):
        return self.driver.page_source

    @property
    def url(self):
        return self.driver.current_url

    def quit(self):
        try:
            self.driver.quit()
        except Exception:
            pass
