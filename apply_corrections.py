import csv
import sys

INPUT_PATH = '/sessions/blissful-kind-franklin/mnt/takemeter-opinions-classifications/labeled_data.csv'
OUTPUT_PATH = INPUT_PATH  # overwrite in place

# 0-based row index -> correct label
# Each entry verified by reading all 753 rows in the source file
CORRECTIONS = {
    148: 'analysis_or_insight',   # ROW 149: ADP Wisely warning — evaluable claim about company policy
    157: 'seeking_advice',        # ROW 158: No foreclosure 4 years — asking why, personal situation
    180: 'seeking_advice',        # ROW 181: End-of-life cost services — genuine financial question
    242: 'seeking_advice',        # ROW 243: Am I saving too much for retirement? — personal details + ask
    278: 'seeking_advice',        # ROW 279: Why contribute after-tax vs pre-tax? — personal context + ask
    372: 'seeking_advice',        # ROW 373: PPO vs HDHP newborn on way — personal details + asking to choose
    423: 'noise',                 # ROW 424: Thesis tracking painful with Google Docs — no real financial content
    428: 'seeking_advice',        # ROW 429: Humanoid robot ETF question — real question, not a mod thread
    447: 'seeking_advice',        # ROW 448: I'm 32, how risky would you be? — age + account + asking
    449: 'seeking_advice',        # ROW 450: How many people max a 457? — salary + details + asking
    592: 'seeking_advice',        # ROW 593: Whats a good long term thing to invest in? — young person asking
    620: 'personal_outcome',      # ROW 621: Guys am i fukd (MSFT) — venting about position, no argument
    628: 'personal_outcome',      # ROW 629: Good bye to trump era — shares 6 years of trading losses
    668: 'personal_outcome',      # ROW 669: Accidental regard in call credit spread — shares mistake
    692: 'personal_outcome',      # ROW 693: Tradesmen vs spy in 60 seconds — shares $80k weekly gain
    750: 'personal_outcome',      # ROW 751: Winning — shares impulse buy loss
    752: 'personal_outcome',      # ROW 753: FU regarding to Guh Part 2 — personal story, not evaluable thesis
}

# Read CSV
with open(INPUT_PATH, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

# Count before
from collections import Counter
before = Counter(r['label'] for r in rows)
print("=== BEFORE ===")
for k, v in sorted(before.items()):
    print(f"  {k}: {v}")

# Apply corrections
changed = 0
for idx, new_label in CORRECTIONS.items():
    old_label = rows[idx]['label']
    if old_label != new_label:
        print(f"\nROW {idx+1}: '{old_label}' -> '{new_label}'  | {rows[idx]['post_title'][:60]}")
        rows[idx]['label'] = new_label
        changed += 1
    else:
        print(f"\nROW {idx+1}: already '{new_label}' (no change)")

print(f"\n{changed} rows changed")

# Write back
with open(OUTPUT_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# Count after
after = Counter(r['label'] for r in rows)
print("\n=== AFTER ===")
for k, v in sorted(after.items()):
    print(f"  {k}: {v}")
