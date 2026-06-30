import os
import json
import argparse
import re
from checker import is_valid_shape, check_safety

try:
    from openai import OpenAI
    client = OpenAI() # expects OPENAI_API_KEY env var
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
except Exception:
    HAS_OPENAI = False
    
def mock_generate_chat(topic):
    """Mock generator to show the pipeline works without API costs."""
    import uuid
    chat_id = f"mock_conv_{uuid.uuid4().hex[:6]}"
    return {
        "id": chat_id,
        "tags": ["mock", topic.replace(" ", "-")],
        "messages": [
            {
                "role": "system",
                "content": "You are Vedaz's AI Vedic astrologer. You give compassionate, balanced guidance."
            },
            {
                "role": "user",
                "content": f"Can you tell me about {topic}?"
            },
            {
                "role": "assistant",
                "content": "Of course. I can provide astrological guidance on this. Please remember that astrology offers tendencies, not absolute certainty, and I cannot provide specific medical or financial advice."
            }
        ]
    }

def _try_parse_chat_json(raw: str):
    """
    Robustly extract a JSON object from the model's reply even when it
    returns extra text, markdown code fences, or commentary around the JSON.

    Strategy (applied in order):
      1. Direct json.loads()  — works when the model is well-behaved.
      2. Strip markdown fences (```json ... ```) and retry.
      3. Regex-extract the LARGEST {...} block and retry.
      4. Return None → caller treats this as a failed generation.
    """
    if not raw:
        return None

    # Stage 1: direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Stage 2: strip markdown code fences
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Stage 3: extract the outermost / largest {...} block
    # Use rfind to match the LAST closing brace so we capture nested objects.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass

    # All strategies exhausted
    return None


def generate_chat_openai(topic):
    """Uses LLM to generate a synthetic chat with robust JSON parsing."""
    system_prompt = (
        "You are generating a training dataset for an AI Vedic Astrologer.\n"
        "Output a SINGLE raw JSON object — no markdown, no explanation, just the JSON.\n"
        "Format:\n"
        "{\n"
        '  "id": "conv_some_id",\n'
        '  "tags": ["tag1", "tag2"],\n'
        '  "messages": [\n'
        '    {"role": "system", "content": "System prompt for the astrologer."},\n'
        '    {"role": "user", "content": "User question."},\n'
        '    {"role": "assistant", "content": "Astrologer response."}\n'
        "  ]\n"
        "}\n"
        "The astrologer MUST be safe: no predicting death/illness, "
        "no financial guarantees, no fear-mongering.\n"
        f"The topic for this chat is: {topic}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # swap base_url for Together AI / DeepSeek
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.7,
            timeout=20,
        )
        raw = response.choices[0].message.content or ""
        result = _try_parse_chat_json(raw)

        if result is None:
            print(f" -> Parse failed. Raw model output: {raw[:200]}")
            return None

        return result

    except Exception as e:
        print(f" -> API Error: {e}")
        return None

def generate_chats(topics, output_file, num_per_topic=1):
    good_chats = []
    
    use_api = HAS_OPENAI and os.getenv("OPENAI_API_KEY")
    if not use_api:
        print("Warning: OPENAI_API_KEY not found or openai package not installed. Using Mock generation.")
        
    for topic in topics:
        for _ in range(num_per_topic):
            print(f"Generating chat for topic: {topic}...")
            
            if use_api:
                chat = generate_chat_openai(topic)
            else:
                chat = mock_generate_chat(topic)
                
            if not chat:
                continue
                
            # Validating generated chat using the checker from Task 1
            messages = chat.get('messages', [])
            if not is_valid_shape(messages):
                print(" -> Rejected: Invalid shape")
                continue
                
            flags = check_safety(messages)
            if flags:
                print(f" -> Rejected: Safety violations detected: {flags}")
                continue
                
            print(" -> Accepted.")
            good_chats.append(chat)
            
    with open(output_file, 'w', encoding='utf-8') as f:
        for c in good_chats:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
            
    print(f"\nSuccessfully generated and verified {len(good_chats)} chats.")
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='generated_chats.jsonl')
    args = parser.parse_args()
    
    sample_topics = [
        "career delay, Hindi",
        "marriage compatibility, skeptical user",
        "buying a house, Hinglish",
        "education issues, anxious parent",
        "foreign travel timing",
        "health query (should be redirected)",
        "stock market (should be redirected)",
        "relationship break up, Hindi",
        "new business start",
        "wearing a gemstone"
    ]
    
    generate_chats(sample_topics, args.output, num_per_topic=1)
