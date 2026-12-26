"""Dump GSM8K questions to JSON in a CLEAN process (no torch) so run_e3.py never imports `datasets` alongside the
CUDA model (that segfaults on Windows, D15). Run once: python dump_gsm8k.py --n 600"""
import argparse, json
def gold_int(answer_field):
    # GSM8K answer ends with "#### <int>"
    tail = answer_field.split("####")[-1].strip().replace(",", "")
    try:
        return int(tail.split()[0])
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=600)
    ap.add_argument("--qa", action="store_true", help="dump {q,a} pairs (for E2 accuracy) instead of questions")
    ap.add_argument("--out", default=""); a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    n = min(a.num, len(ds))
    if a.qa:
        out = a.out or "experiments/gsm8k_qa.json"
        data = [{"q": ds[i]["question"], "a": gold_int(ds[i]["answer"])} for i in range(n)]
        data = [d for d in data if d["a"] is not None]
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"wrote {len(data)} GSM8K Q+gold-int pairs -> {out}")
    else:
        out = a.out or "experiments/gsm8k_prompts.json"
        qs = [ds[i]["question"] for i in range(n)]
        with open(out, "w", encoding="utf-8") as f:
            json.dump(qs, f, ensure_ascii=False)
        print(f"wrote {len(qs)} GSM8K questions -> {out}")
if __name__ == "__main__":
    main()
