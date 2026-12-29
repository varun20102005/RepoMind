"""Controlled lexical checks using statements and mutations from a pinned HTML page."""
from backend import grounding, repositories as r
from evaluation.pinned import ROOT, INDEX


def controls():
    name = "varun20102005/portfolio.html"
    entry = r.read(INDEX / "registry.json")["repos"][name]
    if entry["commit"] != r.read(ROOT / "revisions.json")[name]:
        raise ValueError("Wrong snapshot")
    docs = r.read(INDEX / entry["snapshot"] / "files.json")
    hits = [docs["privacy.html"], docs["movie-ranking.html"]]
    cases = [
        ("Last Updated July 2026 [1].", False),
        ("Last Updated July 2025 [1].", True),
        ("Last Updated July 2026 [2].", True),
        ("Last Updated July 2026 [3].", True),
        ("Last Updated July 2026.", True),
        ("We do not sell, rent, or share user information with third parties [1].", False),
        ("We sell user information with third parties [1].", True),
        ("The application integrates with Meta Instagram APIs [1].", False),
        ("The application integrates with Stripe [1].", True),
        ("Spirited Away [2].", False),
        ("Spirited Away [1].", True),
        ("Spirited Away [2]. All movies won awards.", True),
    ]
    for claim, expected in cases:
        review = grounding.evaluate(claim, hits)["needs_review"]
        yield dict(claim=claim, expected_review=expected, review=review)


if __name__ == "__main__":
    rows = list(controls())
    failed = [row for row in rows if row["expected_review"] != row["review"]]
    print(f"{len(rows)-len(failed)}/{len(rows)} controls passed", failed)
    if failed:
        raise SystemExit(1)
