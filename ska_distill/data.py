"""
data.py -- Multi-source data pipeline for SKA fine-tuning.

Two data streams, mixed at the batch level:

  1. TEXT-ONLY (packed): FineWeb-Edu + StarCoder
     - Documents concatenated with EOS separators
     - Packed into fixed-length sequences (no padding waste)
     - Efficient for learning general language dynamics

  2. MULTIMODAL (padded): the_cauldron + ShareGPT4V + OBELICS
     - Each example has images + text conversation
     - Processed through Qwen's AutoProcessor (handles vision tokens)
     - Exercises cross-modal attention patterns SKA needs to learn

The training loop alternates between streams according to mix weights.
"""

import random
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from typing import List, Optional, Dict, Any, Tuple
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Text-only packed dataset (FineWeb, code)
# ============================================================================

class TextPackedDataset(IterableDataset):
    """
    Stream from text-only datasets, tokenize, pack into fixed-length sequences.
    Multiple sources with weighted sampling.
    """
    def __init__(self, sources, tokenizer, max_len, seed=42, correct_labels=False):
        """
        sources: list of (dataset_name, subset_or_None, weight) tuples
        """
        self.sources = [(n, s, w) for n, s, w in sources if w > 0]
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.correct_labels = correct_labels

    def __iter__(self):
        from datasets import load_dataset

        # Load all sources as streaming iterators
        iters, weights = [], []
        for name, subset, weight in self.sources:
            try:
                if subset:
                    ds = load_dataset(name, subset, split="train", streaming=True)
                else:
                    ds = load_dataset(name, split="train", streaming=True)
                ds = ds.shuffle(seed=self.seed, buffer_size=10000)
                iters.append(iter(ds))
                weights.append(weight)
            except Exception as e:
                logger.warning(f"Failed to load {name}/{subset}: {e}")

        if not iters:
            return

        rng = random.Random(self.seed)
        buffer = []

        while iters:
            probs = [w / sum(weights) for w in weights]
            src_idx = rng.choices(range(len(iters)), weights=probs, k=1)[0]
            try:
                example = next(iters[src_idx])
            except StopIteration:
                iters.pop(src_idx)
                weights.pop(src_idx)
                continue

            text = example.get("text") or example.get("content") or ""
            if not text:
                continue

            tokens = self.tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
            buffer.extend(tokens)
            buffer.append(self.tokenizer.eos_token_id)

            while len(buffer) >= self.max_len + 1:
                chunk = buffer[:self.max_len + 1]
                buffer = buffer[self.max_len:]
                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels = input_ids.clone() if self.correct_labels else torch.tensor(chunk[1:], dtype=torch.long)
                yield {"type": "text", "input_ids": input_ids, "labels": labels}


# ============================================================================
# Multimodal dataset adapters
# ============================================================================

def _safe_load_image(img_data) -> Optional[Image.Image]:
    """Safely load an image from various formats."""
    if isinstance(img_data, Image.Image):
        return img_data.convert("RGB")
    if isinstance(img_data, bytes):
        try:
            return Image.open(io.BytesIO(img_data)).convert("RGB")
        except Exception:
            return None
    if isinstance(img_data, dict) and "bytes" in img_data:
        try:
            return Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
        except Exception:
            return None
    return None


def _resize_if_needed(img: Image.Image, max_pixels: int = 1024 * 1024) -> Image.Image:
    """Resize image if it exceeds max_pixels to avoid OOM."""
    w, h = img.size
    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img


def _adapt_cauldron(example) -> Optional[Dict]:
    """
    Adapt HuggingFaceM4/the_cauldron format.
    Input:  {"images": [PIL.Image, ...], "texts": [{"user": "...", "assistant": "..."}]}
    Output: {"images": [PIL.Image], "messages": [{"role": ..., "content": ...}]}
    """
    images_raw = example.get("images", [])
    texts = example.get("texts", [])
    if not texts:
        return None

    images = []
    for img in images_raw:
        loaded = _safe_load_image(img)
        if loaded:
            images.append(_resize_if_needed(loaded))

    if not images:
        return None

    messages = []
    for i, turn in enumerate(texts):
        user_text = turn.get("user", "")
        assistant_text = turn.get("assistant", "")
        if not user_text or not assistant_text:
            continue

        # Only attach images to the first user turn
        if i == 0:
            content = [{"type": "image", "image": img} for img in images]
            content.append({"type": "text", "text": user_text})
        else:
            content = [{"type": "text", "text": user_text}]

        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": assistant_text})

    if len(messages) < 2:
        return None

    return {"images": images, "messages": messages}


def _adapt_sharegpt(example) -> Optional[Dict]:
    """
    Adapt ShareGPT-style format (ShareGPT4V, LLaVA-OneVision).
    Input:  {"image": PIL.Image or path, "conversations": [{"from": "human"/"gpt", "value": "..."}]}
    Output: {"images": [PIL.Image], "messages": [...]}
    """
    img_raw = example.get("image")
    convos = example.get("conversations", [])
    if not convos:
        return None

    img = _safe_load_image(img_raw) if img_raw else None
    if img:
        img = _resize_if_needed(img)

    messages = []
    for i, turn in enumerate(convos):
        role = "user" if turn.get("from") in ("human", "user") else "assistant"
        text = turn.get("value", "")
        if not text:
            continue

        # Clean <image> placeholder tokens from text
        text = text.replace("<image>", "").replace("<image>\n", "").strip()

        if role == "user" and i == 0 and img:
            content = [{"type": "image", "image": img}, {"type": "text", "text": text}]
        else:
            content = [{"type": "text", "text": text}] if role == "user" else text

        messages.append({"role": role, "content": content})

    if len(messages) < 2:
        return None

    return {"images": [img] if img else [], "messages": messages}


def _adapt_obelics(example) -> Optional[Dict]:
    """
    Adapt HuggingFaceM4/OBELICS interleaved format.
    Input:  {"images": [img_or_None, ...], "texts": [text_or_None, ...]}
    Output: {"images": [...], "messages": [...]}
    """
    images_raw = example.get("images", [])
    texts_raw = example.get("texts", [])

    # Build interleaved content
    images = []
    content_parts = []

    for img_data, text in zip(images_raw, texts_raw):
        if img_data is not None:
            img = _safe_load_image(img_data)
            if img:
                img = _resize_if_needed(img)
                images.append(img)
                content_parts.append({"type": "image", "image": img})
        if text:
            content_parts.append({"type": "text", "text": text})

    if not content_parts or not images:
        return None

    # Treat as a single-turn: user provides interleaved doc, assistant summarizes
    # For pretraining-style, we just do next-token prediction on the text
    all_text = " ".join(t for t in texts_raw if t)
    if len(all_text) < 20:
        return None

    messages = [
        {"role": "user", "content": content_parts},
        {"role": "assistant", "content": all_text[:500]},  # truncate for training
    ]

    return {"images": images, "messages": messages}


# Format adapter registry
ADAPTERS = {
    "cauldron": _adapt_cauldron,
    "sharegpt": _adapt_sharegpt,
    "obelics": _adapt_obelics,
}

# Auto-detect adapter from dataset name
DATASET_ADAPTERS = {
    "HuggingFaceM4/the_cauldron": "cauldron",
    "lin-chen/ShareGPT4V": "sharegpt",
    "lmms-lab/LLaVA-OneVision-Data": "sharegpt",
    "HuggingFaceM4/OBELICS": "obelics",
}


# ============================================================================
# Multimodal dataset
# ============================================================================

class MultimodalDataset(IterableDataset):
    """
    Stream from vision-language datasets, normalize format,
    process through Qwen's processor for model input.
    """
    def __init__(self, sources, processor, max_len, seed=42):
        """
        sources: list of (dataset_name, subset_or_None, weight, adapter_name) tuples
        processor: AutoProcessor from Qwen3.5
        """
        self.sources = [(n, s, w, a) for n, s, w, a in sources if w > 0]
        self.processor = processor
        self.max_len = max_len
        self.seed = seed

    def __iter__(self):
        from datasets import load_dataset

        iters, weights, adapters = [], [], []
        for name, subset, weight, adapter_name in self.sources:
            try:
                if subset:
                    ds = load_dataset(name, subset, split="train", streaming=True)
                else:
                    ds = load_dataset(name, split="train", streaming=True)
                ds = ds.shuffle(seed=self.seed, buffer_size=5000)
                iters.append(iter(ds))
                weights.append(weight)
                adapters.append(ADAPTERS[adapter_name])
            except Exception as e:
                logger.warning(f"Failed to load {name}/{subset}: {e}")

        if not iters:
            return

        rng = random.Random(self.seed)

        while iters:
            probs = [w / sum(weights) for w in weights]
            src_idx = rng.choices(range(len(iters)), weights=probs, k=1)[0]

            try:
                raw = next(iters[src_idx])
            except StopIteration:
                iters.pop(src_idx)
                weights.pop(src_idx)
                adapters.pop(src_idx)
                continue

            # Normalize format
            try:
                adapted = adapters[src_idx](raw)
            except Exception:
                continue

            if adapted is None:
                continue

            # Process through Qwen processor
            try:
                processed = self._process_example(adapted)
            except Exception:
                continue

            if processed is not None:
                yield processed

    def _process_example(self, example: Dict) -> Optional[Dict]:
        """Convert normalized example to model inputs using Qwen processor."""
        messages = example["messages"]
        images = example["images"]

        # Apply chat template for full text (includes assistant response)
        full_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
        )

        # Apply chat template for prompt only (for label masking)
        prompt_messages = messages[:-1]  # everything except last assistant turn
        prompt_text = self.processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
        )

        # Process with images
        if images:
            inputs = self.processor(
                text=[full_text], images=images,
                return_tensors="pt", padding=False,
                truncation=True, max_length=self.max_len,
            )
        else:
            inputs = self.processor(
                text=[full_text],
                return_tensors="pt", padding=False,
                truncation=True, max_length=self.max_len,
            )

        input_ids = inputs["input_ids"].squeeze(0)

        # Create labels: mask prompt portion with -100
        prompt_ids = self.processor.tokenizer(
            prompt_text, truncation=True, max_length=self.max_len,
            add_special_tokens=False,
        )["input_ids"]
        prompt_len = len(prompt_ids)

        labels = input_ids.clone()
        labels[:prompt_len] = -100

        result = {
            "type": "multimodal",
            "input_ids": input_ids,
            "labels": labels,
        }

        # Add vision inputs if present
        if "pixel_values" in inputs:
            result["pixel_values"] = inputs["pixel_values"].squeeze(0)
        if "image_grid_thw" in inputs:
            result["image_grid_thw"] = inputs["image_grid_thw"].squeeze(0)
        if "mm_token_type_ids" in inputs:
            result["mm_token_type_ids"] = inputs["mm_token_type_ids"].squeeze(0)

        return result


# ============================================================================
# Collation functions
# ============================================================================

def collate_text_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate text-only packed sequences (all same length, no padding needed)."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


def collate_multimodal_batch(batch: List[Dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """Collate multimodal examples with padding."""
    max_len = max(b["input_ids"].shape[0] for b in batch)

    input_ids_list = []
    labels_list = []
    attention_mask_list = []

    for b in batch:
        seq_len = b["input_ids"].shape[0]
        pad_len = max_len - seq_len

        input_ids_list.append(F.pad(b["input_ids"], (0, pad_len), value=pad_id))
        labels_list.append(F.pad(b["labels"], (0, pad_len), value=-100))
        mask = torch.ones(seq_len, dtype=torch.long)
        attention_mask_list.append(F.pad(mask, (0, pad_len), value=0))

    result = {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attention_mask_list),
    }

    # Collect pixel_values — concatenate along batch dimension
    pixel_values = [b["pixel_values"] for b in batch if "pixel_values" in b]
    if pixel_values:
        result["pixel_values"] = torch.cat(pixel_values, dim=0)

    # Collect image_grid_thw
    grid_thw = [b["image_grid_thw"] for b in batch if "image_grid_thw" in b]
    if grid_thw:
        result["image_grid_thw"] = torch.cat(grid_thw, dim=0)

    return result


# ============================================================================
# Mixed data loader
# ============================================================================

class MixedDataLoader:
    """
    Alternates between text-only and multimodal batches according to weights.

    Usage:
        loader = MixedDataLoader(text_ds, mm_ds, text_weight=0.6, mm_weight=0.4, ...)
        for batch in loader:
            # batch is either text-only or multimodal
            outputs = model(**batch)
    """
    def __init__(
        self,
        text_dataset: Optional[TextPackedDataset],
        mm_dataset: Optional[MultimodalDataset],
        text_weight: float = 0.6,
        mm_weight: float = 0.4,
        batch_size: int = 4,
        mm_batch_size: Optional[int] = None,  # smaller for multimodal (more memory)
        pad_token_id: int = 0,
        seed: int = 42,
    ):
        self.text_weight = text_weight
        self.mm_weight = mm_weight
        self.pad_token_id = pad_token_id
        self.rng = random.Random(seed)

        # Text dataloader (if enabled)
        self.text_loader = None
        if text_dataset and text_weight > 0:
            self.text_loader = DataLoader(
                text_dataset, batch_size=batch_size,
                collate_fn=collate_text_batch,
            )

        # Multimodal dataloader (if enabled)
        self.mm_loader = None
        if mm_dataset and mm_weight > 0:
            mm_bs = mm_batch_size or max(1, batch_size // 2)  # smaller batches for images
            self.mm_loader = DataLoader(
                mm_dataset, batch_size=mm_bs,
                collate_fn=lambda b: collate_multimodal_batch(b, pad_token_id),
            )

    def __iter__(self):
        text_iter = iter(self.text_loader) if self.text_loader is not None else None
        mm_iter = iter(self.mm_loader) if self.mm_loader is not None else None

        total = self.text_weight + self.mm_weight
        text_prob = self.text_weight / total if total > 0 else 0.5

        while True:
            use_text = self.rng.random() < text_prob

            if use_text and text_iter is not None:
                try:
                    batch = next(text_iter)
                    batch["_type"] = "text"
                    yield batch
                    continue
                except StopIteration:
                    text_iter = None

            if mm_iter is not None:
                try:
                    batch = next(mm_iter)
                    batch["_type"] = "multimodal"
                    yield batch
                    continue
                except StopIteration:
                    mm_iter = None

            # If both exhausted, try text again (it's infinite via streaming)
            if text_iter is None and self.text_loader is not None:
                text_iter = iter(self.text_loader)
                continue

            if text_iter is None and mm_iter is None:
                break


# ============================================================================
# Builder: construct the full data pipeline from config
# ============================================================================

def build_data_pipeline(config, tokenizer, processor=None):
    """
    Build the complete mixed data pipeline from config.

    Args:
        config: SKAFinetuneConfig
        tokenizer: for text-only tokenization
        processor: AutoProcessor for multimodal (None = text-only mode)

    Returns:
        MixedDataLoader
    """
    # ---- Text-only sources ----
    text_sources = []
    if config.fineweb_weight > 0:
        text_sources.append((config.fineweb_name, config.fineweb_subset, config.fineweb_weight))
    if config.code_weight > 0:
        text_sources.append((config.code_name, config.code_subset, config.code_weight))

    text_ds = TextPackedDataset(
        text_sources, tokenizer, config.max_seq_len, config.seed,
        correct_labels=getattr(config, "correct_labels", False),
    ) if text_sources else None

    # ---- Multimodal sources ----
    mm_ds = None
    if processor and config.mm_weight > 0:
        mm_sources = []
        for name, subset, weight in config.mm_sources:
            if weight <= 0:
                continue
            adapter = DATASET_ADAPTERS.get(name, "cauldron")  # default adapter
            mm_sources.append((name, subset, weight, adapter))

        if mm_sources:
            mm_ds = MultimodalDataset(
                mm_sources, processor, config.max_seq_len, config.seed,
            )

    # Compute stream-level weights
    text_total = config.fineweb_weight + config.code_weight
    mm_total = config.mm_weight

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    return MixedDataLoader(
        text_dataset=text_ds,
        mm_dataset=mm_ds,
        text_weight=text_total,
        mm_weight=mm_total,
        batch_size=config.per_device_batch_size,
        mm_batch_size=max(1, config.per_device_batch_size // 2),
        pad_token_id=pad_id,
        seed=config.seed,
    )
