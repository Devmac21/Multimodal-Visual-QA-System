"""LLaVA-based vision-language inference for Visual QA."""

from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DEFAULT_MODEL_ID,
    DEVICE,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    DO_SAMPLE,
    LOAD_IN_4BIT,
)


def _get_model_kwargs():
    kwargs = {
        "torch_dtype": torch.float16,
        "device_map": DEVICE,
    }
    if LOAD_IN_4BIT:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            kwargs.pop("torch_dtype", None)
        except Exception:
            pass
    return kwargs


class VisualQAModel:
    """Loads LLaVA and runs image + question -> answer."""

    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or DEFAULT_MODEL_ID
        self._model = None
        self._processor = None

    def load(self):
        if self._model is not None:
            return
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = LlavaForConditionalGeneration.from_pretrained(
            self.model_id,
            **_get_model_kwargs(),
        )
        # Left padding for batched decode (recommended in LLaVA docs)
        if hasattr(self._processor, "tokenizer") and self._processor.tokenizer is not None:
            self._processor.tokenizer.padding_side = "left"
            if self._processor.tokenizer.pad_token is None:
                self._processor.tokenizer.pad_token = self._processor.tokenizer.eos_token

    def _image_to_path(self, image: Image.Image | str | Path) -> str:
        """Turn image input into a file path the processor can load (local path or file URI)."""
        if isinstance(image, (str, Path)):
            path = Path(image).resolve()
            if path.exists():
                return str(path)
            raise FileNotFoundError(f"Image not found: {path}")
        if isinstance(image, Image.Image):
            import tempfile
            f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            image.save(f.name, format="JPEG")
            f.close()
            return str(Path(f.name).resolve())
        raise TypeError("image must be PIL Image, file path, or path string")

    def answer(self, image: Image.Image | str | Path, question: str) -> str:
        """Answer a natural language question about the image."""
        self.load()
        image_path = self._image_to_path(image)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": image_path},
                    {"type": "text", "text": question.strip() or "What is shown in this image?"},
                ],
            },
        ]
        inputs = self._processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device, torch.float16)
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                do_sample=DO_SAMPLE,
                pad_token_id=self._processor.tokenizer.pad_token_id,
            )
        answer = self._processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        # Strip to only the new assistant part (after ASSISTANT:)
        if "ASSISTANT:" in answer:
            answer = answer.split("ASSISTANT:")[-1].strip()
        elif "assistant" in answer.lower():
            parts = answer.lower().split("assistant")
            if len(parts) > 1:
                answer = answer.split(parts[-1].strip(), 1)[-1] if parts[-1].strip() else answer
        return answer.strip()


# Singleton for Gradio so we load once
_model: Optional[VisualQAModel] = None


def get_model() -> VisualQAModel:
    global _model
    if _model is None:
        _model = VisualQAModel()
    return _model
