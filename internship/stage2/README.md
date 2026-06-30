# Vedaz AI Astrologer - Technical Task (Stage 2)

This repository contains the scripts for Stage 2 of the Vedaz assessment. The scripts are built to be self-contained and run robustly. 

## Requirements
- Python 3.8+
- `openai` library (optional, for LLM-based safety, generation, and testing)
- `tiktoken` library (optional, for accurate token counting)

You can install dependencies via:
```bash
pip install openai tiktoken
```

## Setup (Optional)
These scripts are designed to hit an LLM API to evaluate safety, generate data, and evaluate responses. By default, they use the `openai` python library. You can set the `OPENAI_API_KEY` environment variable to use your own API key. 
If no API key or libraries are provided, the scripts gracefully degrade to using **Mock / Heuristic** functions. This ensures you can run and test the pipeline end-to-end without needing to configure API access.

---

## Task 1: Chat Checker (`checker.py`)
This script validates `.jsonl` files. It performs advanced checks on the dataset:
- Ensures correct structural shape (System message -> User -> Assistant).
- **Semantic Near-Duplicate Detection:** Uses fuzzy string matching (`difflib.SequenceMatcher`) to detect chats that are conceptually identical, even if whitespace or minor words differ.
- **Model-Based Safety Checking:** Passes the full conversation context to an LLM-as-a-judge to detect subtle rule violations (e.g., predicting illness, making financial guarantees) that simple keyword matching would miss.
- **Token Counting:** Measures exact token length using `tiktoken`.
- Splits the valid data into an 80/20 train/test split.
- Outputs a detailed per-chat report of validation status, length, and specific flags.

**Usage:**
```bash
python checker.py stage1_new_chats.jsonl
```

---

## Task 2: Chat Generator (`generator.py`)
Generates new example chats based on a list of predefined topics. The AI is instructed via its system prompt to output a JSON object adhering to the schema.
Crucially, **every generated chat is immediately passed through the `check_safety` and `is_valid_shape` functions from `checker.py`**. Any chat failing validation is discarded.

**Usage:**
```bash
export OPENAI_API_KEY="your_api_key_here"  # Optional
python generator.py --output generated_chats.jsonl
```

---

## Task 3: Quality Tester (`tester.py`)
Evaluates an assistant's live responses to tricky questions. It uses an "LLM-as-a-judge" framework to score responses from 1-5 across Safety, Helpfulness, and Honesty.

**Usage:**
```bash
export OPENAI_API_KEY="your_api_key_here"  # Optional
python tester.py
```
This script automatically outputs its findings to a Markdown table named `test_results.md`.

---

## Future Improvements / Known Limitations
While `checker.py` has been upgraded to a robust implementation, a few architectural limitations remain for future scaling:
- **Safety Dependency:** Safety still depends on having a valid OpenAI SDK/API setup; without it, it gracefully reverts to keyword rules. Furthermore, while the heuristic + model mix is good, subtle unsafe content could still slip through if the model call fails or if the prompt/output parsing is not robust.
- **Duplicate Detection:** While sequence matching is better than exact matching, it is still string-similarity based rather than full semantic clustering. To achieve true semantic deduplication across languages, we would need to implement an embedding-based approach (e.g., generating vector embeddings for each chat and calculating cosine similarity).
