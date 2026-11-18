"""CommonsenseQA loading, formatted exactly like the repo's PI/gen_csqa.py."""
CHOICES = ["A", "B", "C", "D", "E"]


def format_csqa_example(question, choices, answer_key):
    prompt = question
    for lab, txt in zip(choices["label"], choices["text"]):
        prompt += "\n{}. {}".format(lab, txt)
    wrong = [c for c in CHOICES if c != answer_key]
    return prompt, answer_key, wrong


def load_csqa(split: str, data_dir: str | None = None):
    """Returns a list of (question_text, correct_letter, wrong_letters).
    data_dir: folder holding the repo-style parquet files; otherwise downloaded from the HF hub.
    The HF 'test' split has no public labels, so use 'train' for training data and 'validation' for testing."""
    if data_dir:
        import os, pandas as pd
        df = pd.read_parquet(os.path.join(data_dir, f"{split}-00000-of-00001.parquet"))
        rows = zip(df["question"], df["choices"], df["answerKey"])
    else:
        from datasets import load_dataset
        ds = load_dataset("tau/commonsense_qa", split=split)
        rows = zip(ds["question"], ds["choices"], ds["answerKey"])
    out, skipped = [], 0
    for q, ch, key in rows:
        if not key:
            skipped += 1
            continue
        out.append(format_csqa_example(q, ch, key))
    if not out:
        raise ValueError(f"split '{split}' has no labelled questions (skipped {skipped}). Use 'train' or 'validation'.")
    if skipped:
        print(f"[data] skipped {skipped} unlabelled questions")
    return out


def synthetic_questions(n: int = 50):
    """Tiny fake dataset for tests and laptop dry-runs."""
    out = []
    for i in range(n):
        key = CHOICES[i % 5]
        text = f"Synthetic question {i}?" + "".join(f"\n{c}. option {c}" for c in CHOICES)
        out.append((text, key, [c for c in CHOICES if c != key]))
    return out
