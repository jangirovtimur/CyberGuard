"""
generate_dataset.py — CyberGuard
---------------------------------
Creates a realistic synthetic training dataset of phishing and legitimate URLs.

This dataset is used ONLY when no external CSV is available.
It is generated from templates that reflect real-world phishing patterns,
so the KNN model learns from structurally valid examples.

Run this script once if you do not have a real dataset:
    python generate_dataset.py

Output: dataset/phishing_urls.csv
Columns: url, label   (1 = legitimate, 0 = phishing)
"""

import csv
import random
import os

random.seed(42)  # fixed seed → reproducible dataset

# ── Legitimate URL parts ───────────────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "twitter.com",
    "instagram.com", "wikipedia.org", "amazon.com", "reddit.com",
    "netflix.com", "linkedin.com", "github.com", "microsoft.com",
    "apple.com", "stackoverflow.com", "nytimes.com", "bbc.com",
    "cnn.com", "forbes.com", "reuters.com", "bloomberg.com",
    "yahoo.com", "bing.com", "dropbox.com", "spotify.com",
    "zoom.us", "slack.com", "adobe.com", "salesforce.com",
    "shopify.com", "stripe.com", "twitch.tv", "discord.com",
    "paypal.com", "ebay.com", "etsy.com", "pinterest.com",
    "tumblr.com", "medium.com", "quora.com", "imdb.com",
]

LEGIT_PATHS = [
    "/", "/about", "/contact", "/home", "/search?q=python",
    "/products/electronics", "/help/faq", "/news/today",
    "/account/settings", "/blog/technology", "/docs/api",
    "/pricing", "/features", "/download", "/support",
]

LEGIT_SUBDOMAINS = ["www", "mail", "docs", "drive", "maps", "news", ""]

# ── Phishing URL parts ─────────────────────────────────────────────────────────
PHISH_KEYWORDS = [
    "secure", "login", "verify", "account", "update", "signin",
    "banking", "confirm", "support", "alert", "suspended",
    "password", "credential", "authentication",
]

PHISH_TARGETS = [
    "paypal", "amazon", "apple", "microsoft", "google",
    "facebook", "netflix", "ebay", "instagram", "bank",
    "chase", "wellsfargo", "citibank", "hsbc",
]

PHISH_TLDS = [
    ".xyz", ".ru", ".cc", ".tk", ".ml", ".ga", ".cf",
    ".gq", ".top", ".click", ".link", ".online", ".site",
]

PHISH_PATHS = [
    "/login.php", "/signin", "/verify-account", "/update-info",
    "/confirm-identity", "/reset-password", "/suspended-account",
    "/billing/update", "/security/check", "/?token=abc123&ref=xyz",
    "/webscr?cmd=_login-run", "/index.php?action=verify",
]

IP_BLOCKS = [
    "192.168.1.", "10.0.0.", "172.16.0.", "185.220.101.",
    "194.165.16.", "91.108.4.", "77.88.55.",
]


def make_legitimate_url() -> str:
    """Build a URL that looks like a real legitimate site."""
    subdomain = random.choice(LEGIT_SUBDOMAINS)
    domain = random.choice(LEGIT_DOMAINS)
    path = random.choice(LEGIT_PATHS)

    if subdomain:
        host = f"{subdomain}.{domain}"
    else:
        host = domain

    # Most legitimate sites use HTTPS
    scheme = "https" if random.random() < 0.90 else "http"
    return f"{scheme}://{host}{path}"


def make_phishing_url() -> str:
    """Build a URL that exhibits common phishing characteristics."""
    style = random.choice(["keyword_domain", "ip_based", "subdomain_abuse",
                           "long_misleading", "typosquat"])

    if style == "ip_based":
        # Use raw IP address
        ip = random.choice(IP_BLOCKS) + str(random.randint(1, 254))
        path = random.choice(PHISH_PATHS)
        return f"http://{ip}{path}"

    elif style == "keyword_domain":
        # e.g. http://secure-paypal-login.xyz/login.php
        kw1 = random.choice(PHISH_KEYWORDS)
        target = random.choice(PHISH_TARGETS)
        kw2 = random.choice(PHISH_KEYWORDS)
        tld = random.choice(PHISH_TLDS)
        path = random.choice(PHISH_PATHS)
        domain = f"{kw1}-{target}-{kw2}{tld}"
        return f"http://{domain}{path}"

    elif style == "subdomain_abuse":
        # e.g. http://paypal.com.secure-verify.xyz/update
        target = random.choice(PHISH_TARGETS)
        kw = random.choice(PHISH_KEYWORDS)
        tld = random.choice(PHISH_TLDS)
        path = random.choice(PHISH_PATHS)
        # the real domain in subdomain, fake TLD at the end
        domain = f"{target}.com.{kw}{tld}"
        return f"http://{domain}{path}"

    elif style == "long_misleading":
        # Very long URL with many parameters
        kw1 = random.choice(PHISH_KEYWORDS)
        kw2 = random.choice(PHISH_KEYWORDS)
        target = random.choice(PHISH_TARGETS)
        tld = random.choice(PHISH_TLDS)
        rand_str = "".join(random.choices("abcdef0123456789", k=16))
        return (
            f"http://{kw1}-{target}-{kw2}{tld}"
            f"/index.php?session={rand_str}&redirect=true"
            f"&token={rand_str[:8]}&next=/account/verify"
        )

    else:  # typosquat
        # e.g. http://arnazon.com/login (replace a letter)
        target = random.choice(PHISH_TARGETS)
        # swap one character
        pos = random.randint(0, max(0, len(target) - 1))
        chars = list(target)
        chars[pos] = random.choice("abcdefghijklmnopqrstuvwxyz")
        fake_target = "".join(chars)
        path = random.choice(PHISH_PATHS)
        return f"http://www.{fake_target}.com{path}"


def generate_dataset(n_legit: int = 2000, n_phish: int = 2000, output_path: str = "dataset/phishing_urls.csv"):
    """
    Generate the dataset CSV.

    Parameters
    ----------
    n_legit  : number of legitimate URL samples
    n_phish  : number of phishing URL samples
    output_path : where to save the CSV
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rows = []

    # Build legitimate rows (label = 1)
    for _ in range(n_legit):
        rows.append({"url": make_legitimate_url(), "label": 1})

    # Build phishing rows (label = 0)
    for _ in range(n_phish):
        rows.append({"url": make_phishing_url(), "label": 0})

    # Shuffle so the CSV is not sorted by class
    random.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["url", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset saved → {output_path}")
    print(f"  Legitimate URLs : {n_legit}")
    print(f"  Phishing URLs   : {n_phish}")
    print(f"  Total           : {n_legit + n_phish}")


if __name__ == "__main__":
    generate_dataset()
