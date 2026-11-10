"""Generate the sample datasets in data/samples/ (deterministic: fixed random seed).

    python scripts/generate_sample_data.py

The data is synthetic but has realistic structure (seasonality, price
differences, correlated marks, some missing values) so questions have
interesting answers. Because it's generated from a seed, the Phase 4
benchmark can rely on exact expected answers.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"

PRODUCTS = {  # product: (category, base unit price)
    "Laptop": ("Electronics", 850.0),
    "Monitor": ("Electronics", 220.0),
    "Headphones": ("Electronics", 95.0),
    "Office Chair": ("Furniture", 180.0),
    "Standing Desk": ("Furniture", 420.0),
    "Bookshelf": ("Furniture", 130.0),
    "Notebook Pack": ("Stationery", 12.0),
    "Pen Set": ("Stationery", 8.5),
    "Printer Paper": ("Stationery", 25.0),
}
REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.3, 0.2, 0.28, 0.22]
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
SEGMENT_WEIGHTS = [0.5, 0.3, 0.2]


def generate_sales(rng: random.Random, n_rows: int = 600) -> list[dict[str, object]]:
    rows = []
    start = date(2024, 1, 1)
    for _ in range(n_rows):
        day = start + timedelta(days=rng.randrange(366))  # 2024 is a leap year
        product = rng.choice(list(PRODUCTS))
        category, base_price = PRODUCTS[product]
        # Q4 holiday bump: more units sold in Nov/Dec.
        season_boost = 1.6 if day.month in (11, 12) else 1.0
        max_units = 5 if category != "Stationery" else 40
        units = max(1, round(rng.randint(1, max_units) * season_boost))
        unit_price = round(base_price * rng.uniform(0.9, 1.1), 2)
        discount = rng.choice([0, 0, 0, 5, 10, 15])
        revenue = round(units * unit_price * (1 - discount / 100), 2)
        rows.append(
            {
                "order_date": day.isoformat(),
                "region": rng.choices(REGIONS, REGION_WEIGHTS)[0],
                "customer_segment": rng.choices(SEGMENTS, SEGMENT_WEIGHTS)[0],
                "category": category,
                "product": product,
                "units": units,
                "unit_price": unit_price,
                "discount_pct": discount,
                "revenue": revenue,
            }
        )
    rows.sort(key=lambda r: str(r["order_date"]))
    # Number orders after sorting so IDs increase with date, like a real system.
    return [{"order_id": f"ORD-{10001 + i}", **row} for i, row in enumerate(rows)]


FIRST_NAMES = [
    "Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Priya", "Arjun", "Sneha", "Kabir", "Meera",
    "Liam", "Emma", "Noah", "Olivia", "Ethan", "Sofia", "Lucas", "Mia", "Omar", "Fatima",
    "Chen", "Mei", "Kenji", "Yuki", "Mateo", "Lucia", "Kwame", "Amara", "Ivan", "Elena",
]  # fmt: skip
LAST_NAMES = [
    "Sharma", "Patel", "Iyer", "Reddy", "Khan", "Singh", "Nair", "Gupta", "Rao", "Das",
    "Smith", "Garcia", "Kim", "Nguyen", "Okafor", "Silva", "Müller", "Rossi", "Tanaka", "Ali",
]  # fmt: skip
SUBJECTS = ["math", "physics", "chemistry", "english", "computer_science"]


def generate_student_marks(rng: random.Random, n_students: int = 240) -> list[dict[str, object]]:
    rows = []
    for i in range(n_students):
        section = "ABCD"[i % 4]
        ability = rng.gauss(68, 12)  # general ability → marks are correlated across subjects
        attendance = round(min(100.0, max(45.0, rng.gauss(85, 9))), 1)
        row: dict[str, object] = {
            "student_id": f"S{2021001 + i}",
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "section": section,
            "attendance_pct": attendance,
        }
        total = 0.0
        counted = 0
        for subject in SUBJECTS:
            # ~2% of marks missing (student absent from the exam) → empty cell
            if rng.random() < 0.02:
                row[subject] = ""
                continue
            # Section B does a bit better at math; attendance helps a little everywhere.
            bonus = 5 if (section == "B" and subject == "math") else 0
            mark = ability + bonus + (attendance - 85) * 0.3 + rng.gauss(0, 8)
            mark = int(round(min(100, max(5, mark))))
            row[subject] = mark
            total += mark
            counted += 1
        avg = total / counted if counted else 0
        row["result"] = "Pass" if avg >= 50 and attendance >= 60 else "Fail"
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {path}")


def main() -> None:
    rng = random.Random(42)
    write_csv(OUT_DIR / "sales.csv", generate_sales(rng))
    write_csv(OUT_DIR / "student_marks.csv", generate_student_marks(rng))


if __name__ == "__main__":
    main()
