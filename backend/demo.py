"""Rebuild the read-only portfolio example with python -m backend.demo."""
from pathlib import Path
import json

from backend import repositories, ranking

SAMPLES = [
    ("How many times can a failed payment retry?", "checkout/retry.ts",
     "export function retryPayment(attempt: number) {\n  return attempt < 3;\n}"),
    ("Where is the shipping fee calculated?", "shipping/fees.go",
     "package shipping\n\nfunc ShippingFee(total int) int {\n    if total >= 50 { return 0 }\n    return 5\n}"),
    ("How is the email address normalized?", "users/Email.java",
     "class Email {\n    String normalizeEmail(String value) {\n        return value.trim().toLowerCase(java.util.Locale.ROOT);\n    }\n}"),
    ("How does the cart count items?", "cart/count.js",
     "export const countItems = items =>\n  items.reduce((sum, item) => sum + item.quantity, 0);"),
    ("When is a coupon expired?", "offers/coupon.rs",
     "pub fn coupon_expired(now: u64, expires: u64) -> bool {\n    now >= expires\n}"),
    ("How is the receipt number formatted?", "billing/receipt.py",
     'def receipt_number(order_id):\n    return f"INV-{order_id:06d}"'),
]


def build():
    from backend.syntax import declarations
    model = ranking.LocalRanker(ranking.folder())
    files = []
    for _, path, code in SAMPLES:
        if path.endswith(".py"):
            from backend.definitions import find_in_source
            symbol = find_in_source(code, "receipt_number")[0][0]
        else:
            symbol = list(declarations(path, code))[-1][0]
        name, _, a, b = repositories.definitions({path: {"content":code}}, symbol)[0]
        files.append(dict(path=path, code=code, symbol=name, start=a, end=b))
    results = []
    for question, _, _ in SAMPLES:
        scores = model.predict([(question, f["path"] + "\n" + f["code"]) for f in files])
        results.append(dict(question=question, scores=scores))
    return dict(files=files, results=results)


if __name__ == "__main__":
    page = Path(__file__).with_name("demo.html")
    template = page.read_text(encoding="utf8")
    before, after = template.split("/*DATA*/")[::2]
    payload = json.dumps(build(), allow_nan=False).replace("<", r"\u003c")
    page.write_text(before + "/*DATA*/" + payload + "/*DATA*/" + after, encoding="utf8")
