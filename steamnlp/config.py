"""All crawl settings in one place, checked as soon as they are created.

pilot_config() gives the small pilot crawl and full_config() the full corpus:
the code that uses the settings never changes, only the numbers do.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_GENRES = {"Action": 19, "RPG": 122, "Strategy": 9, "Simulation": 599, "Casual": 597}
DEFAULT_BANDS = {"high": (10_000, None), "mid": (1_000, 9_999), "low": (100, 999)}


@dataclass(frozen=True)
class CrawlConfig:
    contact: str                                   # contact email, shown to Steam in the User-Agent
    delay_seconds: float = 1.5                     # pause before every request
    headless: bool = True                          # False shows the Chrome window
    store_base: str = "https://store.steampowered.com"
    api_base: str = "https://api.steampowered.com"
    community_base: str = "https://steamcommunity.com"    # reviews come from here (robots.txt allows it)
    genres: dict = field(default_factory=lambda: dict(DEFAULT_GENRES))         # strata: name -> Steam tag ID
    release_years: tuple = (2021, 2025)            # inclusive
    popularity_bands: dict = field(default_factory=lambda: dict(DEFAULT_BANDS))  # band -> (min, max) reviews
    bands_to_use: tuple = ("mid",)
    games_per_band: int = 1
    reviews_per_game: int = 20
    time_windows: int = 2
    search_results_per_genre: int = 200
    max_scrolls: int = 15
    min_words: int = 20
    review_pool_per_order: int = 100               # review cards to load per page, per game
    # (which reviews, ordering): "all" = /reviews/, "negative" = /negativereviews/ (Not Recommended only)
    review_sources: tuple = (("all", "mostrecent"), ("all", "toprated"),
                             ("negative", "mostrecent"), ("negative", "toprated"))
    target_negative_share: float = 0.5             # aim for this share of Not Recommended per game
    max_pages_per_window: int = 5
    random_seed: int = 5851
    data_dir: Path = Path("data")

    def __post_init__(self):
        problems = []
        if "@" not in self.contact or self.contact.startswith("your."):
            problems.append("contact must be a real email address")
        if not 0 <= self.target_negative_share <= 1:
            problems.append("target_negative_share must be between 0 and 1")
        if self.delay_seconds < 1:
            problems.append("delay_seconds must be at least 1 (be polite to Steam)")
        if self.release_years[0] > self.release_years[1]:
            problems.append("release_years must be (first_year, last_year)")
        unknown = set(self.bands_to_use) - set(self.popularity_bands)
        if unknown:
            problems.append(f"bands_to_use has unknown bands: {sorted(unknown)}")
        for name in ("games_per_band", "reviews_per_game", "time_windows", "search_results_per_genre",
                     "max_scrolls", "min_words", "max_pages_per_window", "review_pool_per_order"):
            if getattr(self, name) < 1:
                problems.append(f"{name} must be 1 or more")
        if problems:
            raise ValueError("Invalid CrawlConfig:\n  - " + "\n  - ".join(problems))

    # Paths and values worked out from the settings
    @property
    def user_agent(self) -> str:
        return f"MA5851-student-research/0.1 (contact: {self.contact})"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "steam_reviews.db"

    @property
    def target_games(self) -> int:
        return len(self.genres) * len(self.bands_to_use) * self.games_per_band

    @property
    def target_reviews(self) -> int:
        return self.target_games * self.reviews_per_game

    def ensure_dirs(self) -> None:
        for folder in (self.raw_dir, self.processed_dir):
            folder.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        return (f"{len(self.genres)} genres x {len(self.bands_to_use)} band(s) x {self.games_per_band} game(s) "
                f"= {self.target_games} games; x {self.reviews_per_game} reviews = {self.target_reviews} reviews")


def pilot_config(contact: str, **overrides) -> CrawlConfig:
    """Pilot crawl: 5 games, about 100 reviews."""
    return replace(CrawlConfig(contact=contact), **overrides)


def full_config(contact: str, **overrides) -> CrawlConfig:
    """Full corpus: 30 games, about 1,000 reviews."""
    base = CrawlConfig(contact=contact, bands_to_use=("high", "mid", "low"), games_per_band=2,
                       reviews_per_game=34, time_windows=4)
    return replace(base, **overrides)
