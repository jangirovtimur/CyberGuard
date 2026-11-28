"""
feature_extraction.py — CyberGuard
-----------------------------------
Extracts numerical features from a URL string.
No HTTP requests are made — only the URL text is analysed.
"""

import re
import urllib.parse

# ── suspicious keywords that commonly appear in phishing URLs ──────────────────
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update",
    "banking", "confirm", "password", "credential", "paypal",
    "ebay", "amazon", "apple", "microsoft", "google", "facebook",
    "support", "alert", "suspended", "unlock", "click", "free",
    "winner", "prize", "congratulations", "urgent", "limited",
]


def extract_features(url: str) -> list:
    """
    Given a URL string, return a list of 12 numerical features.

    Parameters
    ----------
    url : str
        The raw URL to analyse.

    Returns
    -------
    list
        [url_length, dot_count, hyphen_count, digit_count,
         subdomain_count, has_https, has_ip, special_char_count,
         suspicious_word_count, has_at_symbol, param_count,
         hostname_length]
    """

    # ── 1. Normalise — make sure the URL has a scheme so urllib can parse it ──
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urllib.parse.urlparse(url)
    hostname = parsed.netloc.lower()
    full_path = url.lower()

    # ── Feature 1: total URL length ───────────────────────────────────────────
    url_length = len(url)

    # ── Feature 2: number of dots in the full URL ─────────────────────────────
    dot_count = url.count(".")

    # ── Feature 3: number of hyphens in the full URL ──────────────────────────
    hyphen_count = url.count("-")

    # ── Feature 4: number of digits in the full URL ───────────────────────────
    digit_count = sum(1 for ch in url if ch.isdigit())

    # ── Feature 5: number of subdomains ──────────────────────────────────────
    # Strip www. prefix, then count remaining dots in the hostname.
    # e.g. mail.secure.example.com → secure.example.com → 1 extra dot = 1 subdomain
    host_clean = re.sub(r"^www\.", "", hostname)
    parts = host_clean.split(".")
    subdomain_count = max(0, len(parts) - 2)   # TLD + domain = 2 base parts

    # ── Feature 6: HTTPS present? (1 = yes, 0 = no) ─────────────────────────
    has_https = 1 if parsed.scheme == "https" else 0

    # ── Feature 7: IP address used instead of a domain? ──────────────────────
    # Matches bare IPv4 addresses (e.g. 192.168.1.1)
    ip_pattern = re.compile(
        r"^(\d{1,3}\.){3}\d{1,3}$"
    )
    has_ip = 1 if ip_pattern.match(hostname.split(":")[0]) else 0

    # ── Feature 8: special characters (@, !, ~, etc.) ────────────────────────
    special_chars = re.findall(r"[!@#$%^&*()~|`<>{}[\]\\]", url)
    special_char_count = len(special_chars)

    # ── Feature 9: suspicious keyword count ──────────────────────────────────
    suspicious_word_count = sum(
        1 for word in SUSPICIOUS_WORDS if word in full_path
    )

    # ── Feature 10: '@' symbol present? (used to hide the real domain) ───────
    has_at_symbol = 1 if "@" in url else 0

    # ── Feature 11: number of query parameters ────────────────────────────────
    query = parsed.query
    param_count = len(urllib.parse.parse_qs(query)) if query else 0

    # ── Feature 12: length of the hostname ────────────────────────────────────
    hostname_length = len(hostname)

    # ── Return all 12 features as a list ─────────────────────────────────────
    features = [
        url_length,          # 0
        dot_count,           # 1
        hyphen_count,        # 2
        digit_count,         # 3
        subdomain_count,     # 4
        has_https,           # 5
        has_ip,              # 6
        special_char_count,  # 7
        suspicious_word_count,  # 8
        has_at_symbol,       # 9
        param_count,         # 10
        hostname_length,     # 11
    ]

    return features


def get_feature_names() -> list:
    """Return feature names in the same order as extract_features()."""
    return [
        "URL Length",
        "Dot Count",
        "Hyphen Count",
        "Digit Count",
        "Subdomain Count",
        "HTTPS Present",
        "IP Address Used",
        "Special Char Count",
        "Suspicious Word Count",
        "@ Symbol Present",
        "Parameter Count",
        "Hostname Length",
    ]


def get_feature_descriptions() -> dict:
    """Return a human-readable description for each feature."""
    return {
        "URL Length":            "Total character count. Phishing URLs are often unusually long.",
        "Dot Count":             "Number of dots. Excessive dots may indicate subdomain abuse.",
        "Hyphen Count":          "Number of hyphens. Hyphens are frequently used to mimic legitimate domains.",
        "Digit Count":           "Number of digits. High digit counts can signal an IP-based or obfuscated URL.",
        "Subdomain Count":       "Number of subdomains. Legitimate sites rarely use more than one.",
        "HTTPS Present":         "Whether the URL uses HTTPS. Absence raises risk, but HTTPS alone does not guarantee safety.",
        "IP Address Used":       "Whether an IP address replaces a domain name — a strong phishing signal.",
        "Special Char Count":    "Number of special characters like !, @, ~. Unusual characters are suspicious.",
        "Suspicious Word Count": "Number of common phishing keywords such as 'login', 'verify', or 'account'.",
        "@ Symbol Present":      "Whether '@' appears in the URL. Browsers ignore everything before '@', hiding the real destination.",
        "Parameter Count":       "Number of query parameters. Many parameters can obscure the actual destination.",
        "Hostname Length":       "Length of the domain/hostname. Very long hostnames are unusual for legitimate sites.",
    }


# ── Quick self-test when run directly ─────────────────────────────────────────
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login.php?user=admin",
        "http://secure-paypal-verify-account.suspicious-domain.com/login",
        "https://amazon.com",
        "http://free-winner-prize-click-here.ru/update?token=abc123&ref=xyz",
    ]

    names = get_feature_names()
    for url in test_urls:
        feats = extract_features(url)
        print(f"\nURL: {url}")
        for name, val in zip(names, feats):
            print(f"  {name:30s}: {val}")
