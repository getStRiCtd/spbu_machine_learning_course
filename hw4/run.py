import csv
import json
import random
import re
import time
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from gepa import optimize
from gepa.adapters.default_adapter.default_adapter import EvaluationResult

folder = Path(__file__).parent
endpoint = "https://rag.ai.dscs.pro:10443/or/v1/chat/completions"
prices = {
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
    "openai/gpt-4.1-nano": (0.10, 0.40),
}
msk = timezone(timedelta(hours=3))
ru = ("Разметь обращения в поддержку. R — возврат денег, C — отмена, "
      "S — статус, O — другое. Для каждой строки выдай одну букву по порядку. "
      "Ответь только буквами через пробел.")
en = ("Classify support tickets. R = refund, C = cancellation, S = status, "
      "O = other. Give one letter per line in order. Reply only with letters separated by spaces.")
pony = en + " Do the least work needed. Skip anything optional. No preamble, no explanations."
short = "Tickets: R refund, C cancel, S status, O other. One letter each, in order, spaces only."

def load():
    with (folder / "benchmark.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(42)
    data = {}
    for split in ["train", "dev", "test"]:
        items = [i for i, row in enumerate(rows) if row["split"] == split]
        rng.shuffle(items)
        data[split] = items
    return rows, data

rows, data = load()

def batches(ids, size):
    return [ids[i:i+size] for i in range(0, len(ids), size)]

def examples(ids):
    return "\n".join(rows[i]["text"] for i in ids)

def parse(text, n):
    letters = re.sub(r"[\s,;]+", "", text.upper())
    if len(letters) == n and set(letters) <= set("RCSO"):
        return list(letters)
    return ["?"] * n

def messages(prompt, text):
    return [{"role": "system", "content": prompt}, {"role": "user", "content": text}]

def log(record):
    with (out / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def ask(model, msgs, stage, variant, ids=(), cap=128):
    global spent
    body = dict(model=model, messages=msgs, temperature=0, max_tokens=cap)
    req = Request(endpoint, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + key
    })
    for attempt in range(3):
        a, b = prices[model]
        reserve = ((len(json.dumps(msgs, ensure_ascii=False).encode()) + 256)*a + cap*b) / 1e6
        if spent + reserve > 0.49:
            raise RuntimeError("Стоп по бюджету")
        row = dict(time=datetime.now(msk).isoformat(timespec="milliseconds"), model=model,
                   stage=stage, variant=variant, ids=list(ids), attempt=attempt)
        start = time.perf_counter()
        try:
            with urlopen(req, timeout=35) as response:
                result = json.load(response)
            row["sec"] = time.perf_counter() - start
            usage = result["usage"]
            answer = result["choices"][0]["message"]["content"] or ""
            inp, gen = usage["prompt_tokens"], usage["completion_tokens"]
            usd = (inp*a + gen*b) / 1e6
            spent += max(usd, usage.get("cost") or 0)
            log(dict(row, status=200, inp=inp, gen=gen, usd=usd, billed=usage.get("cost"),
                     answer=answer, served=result.get("model"), finish=result["choices"][0]["finish_reason"]))
            return answer
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            spent += reserve
            status = getattr(exc, "code", None) or type(exc).__name__
            delay = 2 ** (attempt + 1)
            if isinstance(exc, HTTPError):
                wait = exc.headers.get("Retry-After", "")
                if wait.isdigit():
                    delay = max(delay, int(wait))
            retry = attempt < 2 and status not in [400, 401, 402, 403, 404] and delay <= 60
            log(dict(row, status=status, sec=time.perf_counter()-start, wait=delay if retry else 0))
            print(stage, model, status, flush=True)
            if not retry:
                raise RuntimeError(f"API {status}") from None
            time.sleep(delay)

def tune(model, teacher):
    groups = {examples(ids): ids for split in ["train", "dev"] for ids in batches(data[split], 8)}

    def samples(split):
        return [dict(input=examples(ids), answer=" ".join(rows[i]["label"] for i in ids))
                for ids in batches(data[split], 8)]

    def classify(msgs):
        ids = groups[msgs[-1]["content"]]
        return ask(model, msgs, "tune", rows[ids[0]]["split"], ids)

    def evaluate(item, response):
        gold = item["answer"].split()
        pred = parse(response, len(gold))
        errors = [f"line {i}: got {p}, need {y}" for i, (p, y) in enumerate(zip(pred, gold), 1) if p != y]
        return EvaluationResult(1 - len(errors)/len(gold), "; ".join(errors) or "All correct")

    def reflect(prompt):
        return ask(teacher, [{"role": "user", "content": prompt}], "tune", "reflect", cap=480)

    template = """Improve this classifier instruction using the labeled mistakes.
<curr_instructions>
<inputs_outputs_feedback>
Return only a revised English system prompt in triple backticks, under 110 words.
Keep all four letter codes and the space separated output format.
Generalize the rules. Do not copy the ticket texts or the answer sequences."""
    result = optimize(
        seed_candidate={"instruction": en}, trainset=samples("train"), valset=samples("dev"),
        task_lm=classify, reflection_lm=reflect, evaluator=evaluate,
        reflection_prompt_template=template, reflection_minibatch_size=2,
        max_metric_calls=22, skip_perfect_score=False, seed=42,
    )
    history = [dict(prompt=c["instruction"], dev=score) for c, score in
               zip(result.candidates, result.val_aggregate_scores)]
    save("gepa", history)
    return result.best_candidate["instruction"]

def save(name, value):
    (out / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def measure_window(name, model):
    for ids in batches(data["test"], 8):
        ask(model, messages(en, examples(ids)), "window", name, ids)

def by_hour(hours):
    now = datetime.now(msk)
    slots = []
    for hour in set(hours):
        start = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if start < now:
            start += timedelta(days=1)
        slots.append(start)
    for start in sorted(slots):
        print("Следующий замер", start.isoformat(), flush=True)
        time.sleep(max(0, (start - datetime.now(msk)).total_seconds()))
        measure_window(start.strftime("%d.%m %H:%M"), "google/gemini-2.5-flash-lite")

def main():
    available = []
    for model in prices:
        ids = data["dev"][:8]
        try:
            reply = ask(model, messages(en, examples(ids)), "probe", "warmup", ids)
            print(model, reply[:70], flush=True)
            if "?" not in parse(reply, len(ids)):
                available.append(model)
        except RuntimeError as err:
            if str(err) in ["API 401", "API 402", "Стоп по бюджету"]:
                raise
    if not available:
        raise RuntimeError("Нет ответов в нужном формате")
    model = available[0]
    teacher = available[1] if len(available) > 1 else model
    measure_window("start", model)
    best = tune(model, teacher)
    print("GEPA done", flush=True)
    train = [row for row in rows if row["split"] == "train"]
    few = en + "\nExamples:\n" + "\n".join(
        row["text"] + " -> " + row["label"] for row in train[:8]
    )
    configs = {
        "RU": (model, ru, 8), "EN": (model, en, 8),
        "Ponytail": (model, pony, 8), "Caveman": (model, short, 8),
        "Few-shot": (model, few, 8), "GEPA": (model, best, 8),
        "EN x1": (model, en, 1), "EN x24": (model, en, 24),
    }
    for other in available[1:]:
        configs[other.split("/")[1]] = (other, en, 8)
    save("configs", configs)
    jobs = [(name, llm, prompt, ids) for name, (llm, prompt, size) in configs.items()
            for ids in batches(data["test"], size)]
    random.Random(42).shuffle(jobs)
    for i, (name, llm, prompt, ids) in enumerate(jobs):
        if i == len(jobs)//2:
            measure_window("middle", model)
        ask(llm, messages(prompt, examples(ids)), "test", name, ids)
        if i % 10 == 0:
            print(i, len(jobs), round(spent,5),flush=True)
    measure_window("end", model)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--hours", nargs="+", type=int, choices=range(24), help="Часы замеров по Москве")
    args = parser.parse_args()
    out = folder / datetime.now(msk).strftime("run_%Y%m%d_%H%M%S")
    out.mkdir()
    key = getpass("API key: ").strip()
    spent = 0
    if args.hours:
        by_hour(args.hours)
    else:
        main()
