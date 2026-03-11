# Multimodal Visual QA System

**Ask questions about images using a local vision-language model.**

Upload an image, ask in natural language (e.g. *"What is in this image?"*, *"How many people are there?"*), and get answers from **LLaVA 1.5** running on your machine — no API keys, full control over data and model.

---

## Why this project

- **CV + LLMs**: Combines computer vision and large language models, aligned with where the industry is going.
- **Multimodal**: Shows you understand both image and text modalities, not just text-only LLMs.
- **Portfolio-ready**: Pairs well with a RAG project (e.g. "retrieval + visual QA" as one system).
- **Differentiation**: Few intern candidates have multimodal projects; this stands out.

---

## Stack

| Component        | Technology                          |
|-----------------|--------------------------------------|
| Vision + language | LLaVA 1.5 (HuggingFace Transformers) |
| Framework       | PyTorch                              |
| UI              | Gradio                               |
| Optional retrieval | FAISS + CLIP (sentence-transformers) |

---

## Setup

### 1. Clone / open the project

```bash
cd "Multimodal Visual QA System"
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux / macOS
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**GPU:** PyTorch will use CUDA if available.  
**Low VRAM (e.g. 8GB):** Install `bitsandbytes` and set `VQA_LOAD_IN_4BIT=1` (see [Configuration](#configuration)).

### 4. Run the app

```bash
python app.py
```

Open the URL shown in the terminal (default: http://127.0.0.1:7860). Upload an image, type a question, and click **Ask**.

---

## Configuration

Environment variables (optional):

| Variable | Default | Description |
|----------|---------|-------------|
| `VQA_MODEL_ID` | `llava-hf/llava-1.5-7b-hf` | HuggingFace model id |
| `VQA_DEVICE` | `auto` | `auto` (GPU if available), `cuda`, or `cpu` |
| `VQA_MAX_NEW_TOKENS` | `256` | Max length of the answer |
| `VQA_TEMPERATURE` | `0.7` | Sampling temperature |
| `VQA_LOAD_IN_4BIT` | `0` | Set to `1` for 4-bit quantization (saves VRAM) |

You can also edit `config.py` directly.

---

## Optional: FAISS image retrieval

To search a folder of images by **text** or **by image** (e.g. “find images like this one”):

1. Put images in `data/images/` (or set `IMAGES_DIR` in `config.py`).
2. Build the index and run an example search:

```bash
python -m src.retrieval
```

This builds a FAISS index using CLIP embeddings and runs a sample text query. Use `search()` and `search_by_image()` from `src.retrieval` in your own scripts or extend the Gradio app to add a “Search my gallery” tab.

---

## Project layout

```
Multimodal Visual QA System/
├── app.py              # Gradio UI entry point
├── config.py           # Model id, device, paths
├── requirements.txt
├── README.md
├── data/               # Optional: images for FAISS
│   └── images/
└── src/
    ├── __init__.py
    ├── inference.py    # LLaVA load + answer(image, question)
    └── retrieval.py    # FAISS + CLIP image retrieval
```

---

## License

Use and adapt as you like for learning and portfolio.
