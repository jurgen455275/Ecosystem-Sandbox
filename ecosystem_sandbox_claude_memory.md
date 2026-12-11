# Ecosystem Sandbox: Project Memory

Summary of the work session on 2026-12-10. Paste this at the start of a new chat to restore the context.

## Project

- **Name:** Ecosystem Sandbox (course: Big Data 26)
- **Goal:** an educational chatbot about ecology and biodiversity in Costa Rica, built on a fine-tuned small LLM plus scientific RAG.
- **Project root (Windows):** `C:\Users\linoa\OneDrive\Desktop\Big Data 26\Ecosystem-Sandbox`
- **Environment:** Anaconda on Windows, Jupyter notebooks, CPU only (no GPU).

### Layout

```
Ecosystem-Sandbox/
├── .env                      # MODEL_NAME, ADAPTER_PATH
├── data/processed/
│   ├── train_dataset.jsonl   # 190 training examples
│   ├── test_heldout.jsonl    # 25 held-out examples
│   └── rag/                  # RAG index / embeddings
├── src/
│   ├── chatbot.py            # EcosystemChatbot class
│   └── rag/retriever.py      # EcosystemRetriever
├── app/streamlit_app.py      # Streamlit UI (folder name assumed)
└── run_chatbot.py            # optional terminal launcher
```

## Dataset

- JSONL. Each line is `{"messages": [system, user, assistant]}`, always exactly 3 turns.
- Lengths after tokenization: 156–370 tokens (average 260). None are truncated at `MAX_LENGTH = 512`.
- **Exact system prompt used in training. Keep it unchanged at inference:**

  > Eres un chatbot educativo especializado en ecología y biodiversidad de Costa Rica. Explica conceptos científicos en español sencillo, reconoce las limitaciones de la evidencia y evita inventar información.

## Fine-tuning (notebook `finetune_qwen3_lora_optimizado.ipynb`)

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-0.6B`, float32, CPU |
| Method | LoRA SFT with loss masking (prompt labels = -100) |
| LoRA | r=8, alpha=16, dropout=0.05, `q_proj` + `v_proj` |
| Batch | 2 × grad accumulation 4 = 8 effective |
| Epochs | 2 (24 steps/epoch, 48 total) |
| LR | 2e-4, cosine schedule, warmup about 5% (`warmup_steps`) |
| Chat template | `enable_thinking=False` |
| Evaluation | first 15 held-out questions (`N_EVAL = 15`), greedy, `max_new_tokens=220`, `repetition_penalty=1.1` |

Notebook outputs: `baseline_outputs.jsonl`, `eval_comparison_heldout.jsonl` (with empty 0–6 rubric score fields), and the adapter in `./qwen3-0.6b-cr-eco-lora`.

Optimizations applied to the notebook:
- removed `device_map`
- batched generation with left padding
- stops at `<|im_end|>` / `<|endoftext|>`
- baseline caching
- frees RAM between model loads
- length grouping, with the setting name chosen to suit the installed transformers version

## Published adapter

- **Hugging Face repo:** https://huggingface.co/GramatikL/qwen3-0.6b-cr-eco-lora
- **Watch out:** the files are inside the subfolder `qwen3-0.6b-cr-eco-lora/`, not at the repo root. Load it with:

  ```python
  PeftModel.from_pretrained(base, "GramatikL/qwen3-0.6b-cr-eco-lora",
                            subfolder="qwen3-0.6b-cr-eco-lora")
  ```

- Files: `adapter_model.safetensors` (4.6 MB), `adapter_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `README.md`.

## `src/chatbot.py` (updated version)

- `EcosystemChatbot(model_name="Qwen/Qwen3-0.6B", adapter_path="GramatikL/qwen3-0.6b-cr-eco-lora", adapter_subfolder="qwen3-0.6b-cr-eco-lora", rag_dir=None, num_threads=None, max_input_tokens=2048)`
- `adapter_path=None` gives the base model only. A local folder skips the subfolder.
- The system prompt is the training prompt, plus lines about geology, climate and conservation and answering in the user's language. RAG instructions are in Spanish.
- RAG user message format: `Evidencia científica:\n{context}\n\nPregunta:\n{question}`.
- History keeps the last 6 messages, always starting with a user turn. The oldest turns are dropped when the prompt is longer than `max_input_tokens`.
- Generation: greedy, `repetition_penalty=1.1`, stops on `<|im_end|>` / `<|endoftext|>`, uses `dtype=` with a `torch_dtype` fallback.
- `ask()` returns: `answer`, `sources`, `context`, `retrieval_time`, `generation_time`, `total_time`, `rag_enabled`, `adapter_loaded`, `history_messages_used`.

## Streamlit app (`streamlit_app.py`)

- A chat UI with a sidebar:
  - RAG toggle
  - top_k (1–5)
  - max tokens (100–600)
  - clear conversation
  - knowledge-base stats from `chatbot.rag.config`
- Each answer shows its sources (title, URL, DOI, similarity score) and the retrieval, generation and total times.
- **Required fix:** the app does `adapter_path = os.getenv("ADAPTER_PATH") or None`, so without the variable it runs the **base model**. Add this to `.env`:

  ```
  ADAPTER_PATH=GramatikL/qwen3-0.6b-cr-eco-lora
  ```

- Small risk: `source['title']` crashes if a source has no title. Use `.get('title', 'Untitled')`.
- Run from the project root: `streamlit run app/streamlit_app.py` (opens at http://localhost:8501).

## Errors already solved

| Error | Fix |
|---|---|
| `device_map` requires `accelerate` | Remove `device_map='cpu'`, since the CPU is the default |
| `Trainer` requires `accelerate>=1.1.0` | `%pip install -U "accelerate>=1.1.0"` in the notebook, then **restart the kernel** |
| `group_by_length` not accepted | Transformers 5.x renamed it `train_sampling_strategy='group_by_length'` |
| Baseline cell "stuck" | It was slow, not frozen: the model looped until `max_new_tokens`. Fixed with stop tokens, a repetition penalty and batching |
| huggingface_hub symlinks warning on Windows | Harmless; ignore it |

General tips:
- Install packages into the same environment as the Jupyter kernel: use `%pip install ...` from the notebook, and restart the kernel afterwards.
- On Windows, use raw strings for paths: `Path(r"C:\...")`.

## Possible next steps

- Score `eval_comparison_heldout.jsonl` with the 0–6 rubric (accuracy, recognizing limits, clarity).
- Compare answers with and without the adapter, and with and without RAG.
- Optionally move the adapter files to the repo root, then use `adapter_subfolder=None`.
- Optionally merge the adapter (`merge_and_unload()`) to publish a standalone model of about 2.4 GB.
