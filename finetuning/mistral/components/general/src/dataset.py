"""
Data utilities for structured fine-tuning with JSON output format.

This module provides a PyTorch Dataset class for training models to generate
structured JSON responses enclosed in special <json>...</json> tags.

Key design points:
Uses the model's chat template (Mistral-Instruct) to build the prefix.
Masks the prefix in the labels; supervises only the target (assistant) tokens.
Adds EOS at the end of the target so the model learns to stop.
Right-pads to a fixed max_length for stable batching.
Truncation policy: keep the full (templated) prefix if possible and right-truncate
the target. If the prefix would fill the entire window, we preserve the *end*
of the prefix and reserve at least one token for the target so each sample
provides learning signal.

Assumptions:
You are using a Mistral-Instruct tokenizer that supports `apply_chat_template`.
Your data file is a JSON lines file with fields: "input" (user text) and "output"
  (assistant text that already contains the <json>...</json> block).
"""
import json
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class StructuredSFTDataset(Dataset):
    """Dataset for structured fine-tuning with JSON output format."""

    JSON_START = "<json>"
    JSON_END = "</json>"

    def __init__(
        self,
        dataset: str,  # Path to a JSON/JSONL file with "input"/"output" fields
        tokenizer,  # Hugging Face tokenizer (e.g., Mistral-Instruct)
        config,
        validate_json_block: bool = False,  # Drop samples with invalid <json>...</json> blocks if True
    ) -> None:
        """
        Initialize the dataset.

        Loads raw examples from `dataset`.
        Optionally validates that the output contains a well-formed JSON block
        between <json> and </json>.
        Keeps at most `config.num_samples` examples if provided.

        The tokenizer should already be configured in `create_model_and_tokenizer`,
        with `pad_token = eos_token` (for causal LMs) and `padding_side = "right"`.
        """
        super().__init__()

        self.tokenizer = tokenizer
        self.config = config

        if self.tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer has no pad_token_id set. "
                "Please set `tokenizer.pad_token = tokenizer.eos_token` "
                "in create_model_and_tokenizer before constructing the dataset."
            )

        if getattr(self.tokenizer, "padding_side", None) != "right":
            raise ValueError(
                "Expected tokenizer.padding_side == 'right' for causal LM SFT."
            )

        raw = load_dataset("json", data_files=dataset, split="train")

        self.samples = self._process_data(
            raw, validate_json_block, self.config.num_samples
        )

    def __len__(self) -> int:
        """Return the number of usable samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Build a single supervised training example.
        Construct the chat-formatted prefix (system + user, open assistant turn).
        Tokenize prefix and target separately.
        Append EOS to target (if defined) so the model learns to stop.
        Truncate to max_length (keep prefix; right-truncate target; reserve at
        least 1 supervised token if needed).
        Concatenate input_ids and create attention_mask/labels.
        labels = -100 for prefix (ignored) + target_ids (supervised)
        Right-pad to exactly config.max_length with PAD tokens; mask padded
        positions in attention_mask and labels.
        """
        sample = self.samples[idx]
        prefix_text, target_text = self._build_texts(sample)
        # Tokenize prefix using raw IDs (the chat template already injects BOS/role tokens).
        prefix_ids = self.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        # Tokenize the target exactly as-is (it should already include <json>...</json>).
        target_ids = self.tokenizer(target_text, add_special_tokens=False)["input_ids"]
        # Ensure EOS so the model learns when to stop emitting.
        if self.tokenizer.eos_token_id is not None:
            target_ids = target_ids + [self.tokenizer.eos_token_id]
        # Enforce the max sequence length with a policy that favors keeping the prefix
        # and the *beginning* of the target (so we don't chop off "<json>").
        prefix_ids, target_ids = self._handle_sequence_length(prefix_ids, target_ids)
        # Concatenate inputs: [prefix | target]
        input_ids: list[int] = prefix_ids + target_ids
        # Full attention on real tokens; padding added later will get 0s.
        attention_mask: list[int] = [1] * len(input_ids)
        # Supervision only on the target tokens; ignore prefix with -100.
        labels: list[int] = [-100] * len(prefix_ids) + target_ids
        # Right-pad everything to exactly max_length.
        pad_token_id = self.tokenizer.pad_token_id
        input_ids, attention_mask, labels = self._pad_sequences(
            input_ids, attention_mask, labels, pad_token_id
        )
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _process_data(
        self,
        dataset: Any,
        validate_json_block: bool,
        num_samples: int | None,
    ) -> list[dict[str, str]]:
        """
        Process raw examples into a clean (input, output) list.
        Drops examples with missing/blank fields.
        If validate_json_block=True, keeps only examples whose output contains
        <json>...</json> with a parseable JSON object inside.
        Applies a simple head cap to `num_samples` if provided.
        """
        records: list[dict[str, str]] = []
        for ex in dataset:
            input_text = (ex.get("input") or "").strip()
            output_text = (ex.get("output") or "").strip()
            if not input_text or not output_text:
                continue
            if validate_json_block and not self._validate_json_output(output_text):
                continue
            records.append({"input": input_text, "output": output_text})
        if num_samples is not None:
            records = records[:num_samples]
        return records

    def _validate_json_output(self, output: str) -> bool:
        """
        Validate that `output` contains <json>...</json> with valid JSON inside.
        Returns:
            True if both tags exist and the enclosed content parses as JSON; False otherwise.
        """
        if self.JSON_START not in output or self.JSON_END not in output:
            return False
        try:
            start_idx = output.index(self.JSON_START) + len(self.JSON_START)
            end_idx = output.rindex(self.JSON_END)
            json_content = output[start_idx:end_idx].strip()
            json.loads(json_content)  # raises if not valid JSON
            return True
        except (ValueError, json.JSONDecodeError):
            return False

    def _build_texts(self, sample: dict[str, str]) -> tuple[str, str]:
        """
        Build the chat-formatted prefix and return (prefix_text, target_text).
        We prefer the model's chat template (Mistral-Instruct) so the prompt
        structure matches what the model expects. We open the assistant turn
        via `add_generation_prompt=True`, which means the target is the model's
        completion.
        If your tokenizer doesn't support `apply_chat_template`, you can replace
        this with a manual format such as:
            f"{system}\\n\\nUSER: {user}\\nASSISTANT:\\n"
        """
        system = getattr(self.config, "system_prompt", "") or ""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": sample["input"]})
        if hasattr(self.tokenizer, "apply_chat_template"):
            prefix_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Robust manual fallback if the tokenizer lacks a chat template.
            prefix_text = f"{system}\n\nUSER: {sample['input']}\nASSISTANT:\n"
        target_text = sample["output"]
        return prefix_text, target_text

    def _handle_sequence_length(
        self, prefix_ids: list[int], target_ids: list[int]
    ) -> tuple[list[int], list[int]]:
        """
        Ensure (prefix + target) fits within config.max_length.
        Policy: If it already fits, do nothing.
        Otherwise, keep the entire prefix if possible and right-truncate the target
        (we want to preserve the beginning of the target, which likely starts
        with "<json>"). If the prefix alone exceeds the window, keep the *end* of the prefix and
        reserve at least ONE token for the target so the sample still trains.
        This safeguard avoids producing samples with no supervised labels.
        """
        max_len = self.config.max_length
        total = len(prefix_ids) + len(target_ids)
        if total <= max_len:
            return prefix_ids, target_ids
        room_for_target = max_len - len(prefix_ids)
        if room_for_target > 0:
            # Prefix fits; trim the target from the RIGHT to fit the remaining room.
            return prefix_ids, target_ids[:room_for_target]
        # Edge case: prefix by itself is too long.
        # Reserve 1 token for the target (if max_len >= 1), and keep the tail of the prefix.
        if max_len <= 0:
            # Degenerate case (shouldn't happen due to validation), but be defensive.
            return [], []
        # Keep last (max_len - 1) tokens of the prefix and the first 1 token of the target.
        # This guarantees at least one supervised label for the loss.
        keep_prefix = max_len - 1
        new_prefix = prefix_ids[-keep_prefix:] if keep_prefix > 0 else []
        new_target = target_ids[:1]  # one supervised token is better than none
        return new_prefix, new_target

    def _pad_sequences(
        self,
        input_ids: list[int],
        attention_mask: list[int],
        labels: list[int],
        pad_token_id: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """
        Right-pad input_ids, attention_mask, and labels to exactly config.max_length.
        input_ids: pad with pad_token_id
        attention_mask: pad with 0
        labels: pad with -100 (ignored in loss)
        """
        target_len = self.config.max_length
        pad_len = target_len - len(input_ids)
        if pad_len <= 0:
            # Already at or over max length (shouldn't be over due to truncation),
            # but if equal, just return as-is.
            return input_ids, attention_mask, labels
        input_ids = input_ids + [pad_token_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len
        labels = labels + [-100] * pad_len
        return input_ids, attention_mask, labels
