"""
Pre-labels all posts in raw_data.csv using Groq API.
Run: python3 label_data.py
Requires: pip install groq python-dotenv

Set GROQ_API_KEY in a .env file (see .env.example).
"""

import csv
import os
import time
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("GROQ_API_KEY")
IN_FILE   = "raw_data.csv"
OUT_FILE  = "labeled_data.csv"
MODEL     = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are a financial content classifier. Your job is to assign exactly one label to a Reddit post.

The four labels are:

1. seeking_advice
A post where someone describes their specific financial situation and asks what to do. Always includes personal details such as age, income, debt, or savings. The primary intent is getting help from the community.

2. analysis_or_insight
A post making a substantive claim, argument, or explanation about finance, markets, or a specific security. The claim can be evaluated independently of who made it. Personal financial stakes may be mentioned but are not the focus.

3. personal_outcome
A post sharing what happened to the poster financially, with no substantive ask and no argument others can evaluate. The primary purpose is sharing an experience, venting, or performing for the audience.

4. noise
A post with no substantive financial content. Includes mod-generated threads, broken links, memes, pure jokes, off-topic stories, and content that cannot be evaluated or learned from.

BOUNDARY RULES:
- If a post has personal financial details (age, income, debt, savings) AND asks for help -> seeking_advice
- If a post makes a claim you can evaluate independently of who said it -> analysis_or_insight
- If a post shares a personal result with no evaluable argument -> personal_outcome
- Mod threads, boilerplate, jokes, memes, broken links -> noise
- WSB meme tone does not mean noise — read for reasoning, not tone

Respond with ONLY the label, nothing else. One of: seeking_advice, analysis_or_insight, personal_outcome, noise"""


def label_post(client, title, text):
    content = f"Title: {title}\n\nText: {text[:1000]}"
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}
        ],
        max_tokens=10,
        temperature=0
    )
    label = response.choices[0].message.content.strip().lower()
    valid = {"seeking_advice", "analysis_or_insight", "personal_outcome", "noise"}
    return label if label in valid else "noise"


def main():
    client = Groq(api_key=API_KEY)

    with open(IN_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Labeling {len(rows)} posts...")

    out_fieldnames = ["id", "subreddit", "type", "post_title", "text",
                      "author", "upvotes", "num_comments", "url",
                      "collected_at", "label", "pre_labeled", "notes"]

    # Load already-labeled rows to skip them
    import os
    already_labeled = {}
    if os.path.exists(OUT_FILE):
        with open(OUT_FILE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("label", "").strip():
                    already_labeled[r["id"]] = r

    print(f"  Skipping {len(already_labeled)} already-labeled rows...")

    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fieldnames)
        writer.writeheader()

        for i, row in enumerate(rows):
            if row["id"] in already_labeled:
                writer.writerow(already_labeled[row["id"]])
                continue

            try:
                label = label_post(client, row["post_title"], row["text"])
            except Exception as e:
                print(f"  Error on row {i+1}: {e}")
                time.sleep(10)
                try:
                    label = label_post(client, row["post_title"], row["text"])
                except:
                    label = ""

            row["label"]       = label
            row["pre_labeled"] = "yes"
            row["notes"]       = ""
            writer.writerow(row)

            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(rows)} done...")
            time.sleep(0.3)

    print(f"\nDone! Saved to {OUT_FILE}")

    # Print distribution
    from collections import Counter
    with open(OUT_FILE, newline="", encoding="utf-8") as f:
        labeled = list(csv.DictReader(f))
    counts = Counter(r["label"] for r in labeled)
    total  = len(labeled)
    print("\nLabel distribution:")
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {label}: {count} ({count/total*100:.1f}%)")


if __name__ == "__main__":
    main()
