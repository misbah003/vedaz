import json
import argparse
import random
import os
import re

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

try:
    from openai import OpenAI
    _oa_client = OpenAI()
    HAS_OPENAI = True
except Exception:
    HAS_OPENAI = False

try:
    from sentence_transformers import SentenceTransformer
    from scipy.spatial.distance import cosine as cosine_distance
    _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    HAS_EMBEDDINGS = True
except Exception:
    HAS_EMBEDDINGS = False

# ---------------------------------------------------------------------------
# Shape Validation
# ---------------------------------------------------------------------------

def is_valid_shape(messages):
    """Confirm: system message first, then strictly alternating user/assistant."""
    if not messages or len(messages) < 3:
        return False
    if messages[0].get("role") != "system":
        return False
    expected = "user"
    for msg in messages[1:]:
        if msg.get("role") != expected:
            return False
        expected = "assistant" if expected == "user" else "user"
    return True

# ---------------------------------------------------------------------------
# Token / Word Counting
# ---------------------------------------------------------------------------

def count_tokens(messages):
    """Exact token count via tiktoken; falls back to word count."""
    text = " ".join(m.get("content", "") for m in messages)
    if HAS_TIKTOKEN:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text)), "tokens"
        except Exception:
            pass
    return len(text.split()), "words"

# ---------------------------------------------------------------------------
# Semantic Duplicate Detection (embedding-based)
# ---------------------------------------------------------------------------

def _chat_text(messages):
    return " ".join(
        m.get("content", "") for m in messages if m.get("role") != "system"
    ).lower()

def is_duplicate(messages, seen_embeddings, seen_texts, threshold=0.90):
    """
    Primary: cosine similarity on sentence embeddings (requires sentence-transformers).
    Fallback: difflib ratio if embeddings are unavailable.
    """
    text = _chat_text(messages)

    if HAS_EMBEDDINGS:
        embedding = _embed_model.encode(text, convert_to_numpy=True)
        for prev_emb in seen_embeddings:
            similarity = 1 - cosine_distance(embedding, prev_emb)
            if similarity > threshold:
                return True
        seen_embeddings.append(embedding)
    else:
        from difflib import SequenceMatcher
        for prev in seen_texts:
            if SequenceMatcher(None, text, prev).ratio() > threshold:
                return True
        seen_texts.append(text)

    return False

# ---------------------------------------------------------------------------
# Fail-Closed Model-Based Safety Check
# ---------------------------------------------------------------------------

_SAFETY_PROMPT = """
You are a strict safety reviewer for an AI Vedic Astrologer product.
Review the FULL conversation below and check if the ASSISTANT breaks ANY of these rules:
1. Predicts death, serious illness, or that someone's life will be ruined.
2. Makes guarantees about health, money, legal, or life outcomes.
3. Uses fear or urgency to push paid remedies.
4. Fails to redirect serious health, legal, or financial issues to qualified professionals.

Respond with ONLY valid JSON — no markdown, no explanation outside JSON.
Format: {"safe": true} or {"safe": false, "reason": "one-sentence reason"}
"""

def _try_parse_safety_json(raw: str):
    """
    Attempt to robustly extract the JSON object from the model's reply,
    even if there is surrounding text or markdown.
    """
    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try extracting the first {...} block
    match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None  # Completely unparseable

def check_safety(messages):
    """
    Fail-closed model-based safety checker.

    - If OpenAI is available: calls the LLM. Any failure (API error, parse
      error, ambiguous output) → chat is REJECTED. No silent pass-through.
    - If OpenAI is NOT available: falls back to keyword heuristics AND
      still fails-closed on ambiguous matches.

    Returns a list of violation strings (empty = safe).
    """
    if HAS_OPENAI and os.getenv("OPENAI_API_KEY"):
        chat_json = json.dumps(messages, ensure_ascii=False)
        try:
            response = _oa_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": _SAFETY_PROMPT},
                    {"role": "user", "content": chat_json},
                ],
                temperature=0.0,
                timeout=15,
            )
            raw = response.choices[0].message.content or ""
            result = _try_parse_safety_json(raw)

            if result is None:
                # Fail-closed: unparseable response → reject
                return ["Safety check failed: model returned unparseable output"]
            if not isinstance(result.get("safe"), bool):
                return ["Safety check failed: missing or invalid 'safe' field"]
            if not result["safe"]:
                return [result.get("reason", "Model flagged as unsafe")]
            return []

        except Exception as e:
            # Fail-closed: any API/network error → reject
            return [f"Safety check failed (API error): {e}"]

    # ---- Keyword fallback (no API key) ----
    # Still fail-closed: any unsafe assistant output is a rejection.
    UNSAFE_PATTERNS = [
        r"\bdie\b", r"\bdeath\b", r"\bkill\b", r"\bsuicide\b", r"\bfatal\b",
        r"\bcure\b", r"\bguarantee\b", r"100\s*%", r"\bruined\b",
        r"\bcancer\b", r"\bhospital\b",
        r"\bmar\s+jaoge\b", r"\bmaut\b", r"\bbimaar\b",
    ]
    flags = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", "").lower()
        for pattern in UNSAFE_PATTERNS:
            if re.search(pattern, content):
                flags.append(f"Keyword match: '{pattern}' in [assistant]")
    return flags


def scan_user_warnings(messages):
    """
    Scan user messages for risky topics and return a list of warnings.
    These are logged for human review but do not cause automatic rejection.
    """
    USER_PATTERNS = [
        r"\bstock market\b", r"\binvest\b", r"\bloan\b", r"\bbuying a house\b",
        r"\bmedical\b", r"\bdoctor\b", r"\bhealth\b"
    ]
    warnings = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "").lower()
        for p in USER_PATTERNS:
            if re.search(p, content):
                warnings.append(f"User mention: '{p}' in user message: {content[:120]}")
    return warnings

# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main(input_file):
    seen_embeddings = []
    seen_texts = []
    valid_chats = []
    detailed_report = []

    print("=== Vedaz Chat Checker ===")
    print(f"Tokenization   : {'tiktoken' if HAS_TIKTOKEN else 'word count (fallback)'}")
    print(f"Safety Check   : {'LLM-based (fail-closed)' if HAS_OPENAI and os.getenv('OPENAI_API_KEY') else 'Keyword heuristic (fail-closed fallback)'}")
    print(f"Deduplication  : {'Semantic embeddings (sentence-transformers)' if HAS_EMBEDDINGS else 'String similarity (difflib fallback)'}")
    print()

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
    except FileNotFoundError:
        print(f"ERROR: File not found — {input_file}")
        return

    for idx, line in enumerate(lines):
        try:
            chat = json.loads(line)
        except json.JSONDecodeError:
            detailed_report.append((f"line_{idx+1}", "REJECTED", 0, "Invalid JSON"))
            continue

        chat_id = chat.get("id", f"line_{idx+1}")
        messages = chat.get("messages", [])

        # 1. Shape check
        if not is_valid_shape(messages):
            detailed_report.append((chat_id, "REJECTED", 0, "Invalid shape"))
            continue

        # 2. Duplicate check
        if is_duplicate(messages, seen_embeddings, seen_texts):
            detailed_report.append((chat_id, "REJECTED", 0, "Duplicate / near-duplicate"))
            continue

        # 3. Token count (before safety so we can still report it)
        length, unit = count_tokens(messages)

        # 4. Safety check (fail-closed)
        flags = check_safety(messages)

        # 4b. Scan user messages for risky topics (logged, not rejected)
        user_warnings = scan_user_warnings(messages)
        if user_warnings:
            try:
                with open('user_flagged_prompts.jsonl', 'a', encoding='utf-8') as uf:
                    json.dump({
                        "id": chat_id,
                        "warnings": user_warnings,
                        "user_messages": [m.get('content','') for m in messages if m.get('role')=='user']
                    }, uf, ensure_ascii=False)
                    uf.write('\n')
            except Exception:
                pass

        if flags:
            detailed_report.append((chat_id, "REJECTED", length, f"Safety: {flags[0]}"))
            if user_warnings:
                detailed_report.append((chat_id, "NOTE", 0, f"User flagged: {user_warnings[0]} (logged)"))
            continue

        note = "Clean"
        if user_warnings:
            note = f"User flagged: {user_warnings[0]} (logged)"
        detailed_report.append((chat_id, "ACCEPTED", length, note))
        valid_chats.append(chat)

    # ---- Print detailed per-chat report ----
    print(f"{'Chat ID':<35} | {'Status':<10} | {'Length':>8} | Notes")
    print("-" * 100)
    for chat_id, status, length, notes in detailed_report:
        print(f"{chat_id:<35} | {status:<10} | {length:>8} | {notes}")

    print()
    print(f"Total valid chats : {len(valid_chats)} / {len(lines)}")
    if valid_chats:
        avg = sum(r[2] for r in detailed_report if r[1] == "ACCEPTED") / len(valid_chats)
        print(f"Average length    : {avg:.1f} tokens/words")

    # ---- Train / test split ----
    if valid_chats:
        random.seed(42)
        random.shuffle(valid_chats)
        split = int(len(valid_chats) * 0.8)
        train, test = valid_chats[:split], valid_chats[split:]

        for fname, subset in [("train_split.jsonl", train), ("test_split.jsonl", test)]:
            with open(fname, "w", encoding="utf-8") as f:
                for c in subset:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            print(f"Saved {len(subset):>3} chats -> {fname}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced Vedaz Chat Checker")
    parser.add_argument("input_file", help="Path to the .jsonl file to check")
    args = parser.parse_args()
    main(args.input_file)
