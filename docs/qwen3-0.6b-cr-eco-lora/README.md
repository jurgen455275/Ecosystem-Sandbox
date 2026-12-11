---
base_model: Qwen/Qwen3-0.6B
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- es
tags:
- base_model:adapter:Qwen/Qwen3-0.6B
- lora
- peft
- transformers
- ecology
- biodiversity
- costa-rica
- education
---

# Qwen3-0.6B Costa Rica Ecology LoRA (`qwen3-0.6b-cr-eco-lora`)

A LoRA adapter for [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). It turns the base model into a short-answer educational
assistant about the ecology and biodiversity of Costa Rica, in Spanish.

It was built for the **Ecosystem Sandbox** chatbot at the Costa Rica Big Data School 2026 (CRBDS 2026) Hackathon. In that chatbot it
is used together with a retrieval (RAG) knowledge base of scientific documents.

> **Use it with RAG.** The fine-tuning changed *how* the model answers (Spanish, educational tone, Costa Rican focus). It did **not**
> add reliable knowledge. On its own, the model still states wrong facts with confidence. See [Evaluation](#evaluation).

## Model Details

| | |
|---|---|
| Base model | Qwen/Qwen3-0.6B (597 M parameters) |
| Adapter type | LoRA (PEFT 0.22) |
| Trainable parameters | 1 146 880 (0.19 %) |
| Language | Spanish |
| Domain | Ecology, biodiversity, conservation and climate of Costa Rica |
| Developed by | Jurgen Herrera Alfaro (UNA), from the *Ecosystem Sandbox* proposal by Diego Obando |
| Context | CRBDS 2026 Hackathon (CeNAT / CNCA) |

## How to Use

The adapter files are in the `qwen3-0.6b-cr-eco-lora/` subfolder of this repository. With PEFT 0.22,
`PeftModel.from_pretrained(..., subfolder=...)` fails with *"Can't find weights"*, because PEFT looks for the weights at the repo root.
Download the subfolder first and load it from disk:

```python
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
REPO = "GramatikL/qwen3-0.6b-cr-eco-lora"
SUB = "qwen3-0.6b-cr-eco-lora"

adapter_dir = snapshot_download(REPO, allow_patterns=[f"{SUB}/*"]) + f"/{SUB}"

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
model = PeftModel.from_pretrained(model, adapter_dir).eval()

# Use this exact system prompt: it is the one used in training.
SYSTEM = (
    "Eres un chatbot educativo especializado en ecología y biodiversidad de Costa Rica. "
    "Explica conceptos científicos en español sencillo, reconoce las limitaciones de la "
    "evidencia y evita inventar información."
)

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "¿Qué es un bosque nuboso?"},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=False,   # trained without Qwen3's thinking mode
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

with torch.inference_mode():
    out = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        repetition_penalty=1.1,
        eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id],
    )
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Recommendations:

- **Keep the system prompt above unchanged.** The adapter learned its behavior with that text.
- **Pass `enable_thinking=False`** to the chat template.
- **Use greedy decoding with stop tokens.** Without `<|im_end|>` as a stop token, the model can keep generating until `max_new_tokens`.
- **Provide evidence in the prompt (RAG)** for factual questions.

The Ecosystem Sandbox app sends it in this format:

```
Evidencia científica:
[Source 1]
Title: ...
Content: ...

Pregunta:
...
```

Note that the adapter never saw this format during training.

## Training

### Data

- **Size:** 190 single-turn conversations in Spanish (system, user, assistant).
- **Sources:**
  - Scientific documents.
  - Material on Costa Rican biodiversity and climate change.
  - Interviews with naturalists and conservationists.
- **Format:** `{"messages": [system, user, assistant]}` in JSONL. The system message is always the prompt above.
- **Length:** 156 to 370 tokens per example (average 260). None were truncated at the 512-token limit.
- **Held-out set:** 25 further examples were kept out of training.

### Procedure

Supervised fine-tuning with **loss masking**: only the assistant tokens count toward the loss, and prompt labels are set to -100.

| Setting | Value |
|---|---|
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Epochs | 2 (24 steps per epoch, 48 steps) |
| Batch size | 2 × gradient accumulation 4 = 8 |
| Learning rate | 2e-4, cosine schedule, warmup ≈ 5 % |
| Max sequence length | 512 tokens |
| Precision / hardware | float32 on CPU |

The training loss went from **2.56** (step 5) to **2.25** (step 45). That is a modest decrease, consistent with a small dataset and a
low-rank adapter.

## Evaluation

There is no quantitative score yet. A 0–6 rubric (accuracy, recognizing the limits of evidence, clarity) is planned on the held-out
questions. The comparison below is a qualitative test of the same questions in three setups.

| | Base model | This adapter, no RAG | This adapter + RAG |
|---|---|---|---|
| Language | Answers Spanish questions in English | Spanish | Spanish |
| Tone | Encyclopedic, very confident | Short, educational, Costa Rican focus | Same, with source citations |
| Facts | Invented (e.g. a "*Rana goldfish*", "the islands of Costa Rica") | Vague and partly wrong (says the golden toad lives in Costa Rica, without noting it is extinct) | Correct where the evidence covers the question (golden toad: Monteverde, about 1500 m, endemic) |
| Admits lack of knowledge | No | No | Only sometimes |

**Conclusion:** the adapter achieves the style goal: Spanish, simple educational explanations, and a Costa Rican framing. It does not
make the model a reliable source of facts. It also did not teach the model to say "I don't know". A 0.6B model trained on 190 examples
cannot store that knowledge, so factual accuracy has to come from retrieval.

## Limitations

- **Hallucinations.** Without evidence in the prompt, the model invents species, places and facts.
- **Source mixing.** With RAG, it can attribute information from one source to the place or species asked about. For example, it
  described fauna from a Nicoya Peninsula list as fauna of the Huetar Norte region.
- **Closing offers.** It often ends with an off-topic offer ("¿Quieres saber…?"). The Ecosystem Sandbox app removes these.
- **Coverage.** The training data is small and focuses on Costa Rica. Performance on other regions or topics is not evaluated.
- **Use.** It is an educational prototype. It is not a source for scientific, conservation or policy decisions.

## Future Work

- Train on examples in the RAG format, including cases with irrelevant evidence where the expected answer says that the evidence does
  not cover the question.
- Score the held-out set with the 0–6 rubric.
- Compare with Qwen3-1.7B.

## License

The adapter weights are released under Apache-2.0, the same license as the base model.

Part of the training conversations was derived from third-party material: interviews and published texts. That material keeps its
original rights. The training dataset is not published in this repository.

## Framework Versions

- PEFT 0.22.0
- Transformers 5.x
- PyTorch (CPU)
