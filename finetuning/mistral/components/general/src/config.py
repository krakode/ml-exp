from pydantic import BaseModel, ConfigDict, Field, model_validator

SYSTEM_PROMPT = """You are a financial NLP router.
Reply with ONLY a JSON object inside <json>...</json> (no other text).
Choose exactly one tool and provide its arguments.

Tools:
- get_categories(date_expression: string, categories: string[], direction ∈ {IN, OUT})
- get_total_spend(date_expression: string)
- get_merchants(merchants: string[], time_expression: string)
- handle_unsupported_queries(error_type ∈ {FINANCIAL_ADVICE, UNCLASSIFIABLE})

Rules:
- Dates must be natural-language spans (e.g., "last month", "this week", "Jan 2024", "last 90 days").
- Categories must be UPPERCASE enums you support; unknowns → "OTHER".
- If the user asks for general financial tips/advice → handle_unsupported_queries(FINANCIAL_ADVICE).
- If unrelated to finance → handle_unsupported_queries(UNCLASSIFIABLE).
- No extra keys. No prose outside <json>...</json>.

Response format:
<json>
{"tool":"<one of: get_categories|get_total_spend|get_merchants|handle_unsupported_queries>",
 "arguments":{ ... tool-specific keys ... }}
</json>

Arguments by tool:
- get_categories: {"date_expression": string, "categories": string[], "direction": "IN"|"OUT"}
- get_total_spend: {"date_expression": string}
- get_merchants: {"merchants": string[], "time_expression": string}
- handle_unsupported_queries: {"error_type": "FINANCIAL_ADVICE"|"UNCLASSIFIABLE"}
"""


class Config(BaseModel):
    # Pydantic settings
    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
        frozen=False,
    )
    # Training
    system_prompt: str = SYSTEM_PROMPT
    num_epochs: int = Field(2, ge=1)
    batch_size: int = Field(2, ge=1)
    learning_rate: float = Field(2e-6, gt=0)
    seed: int = 42
    max_grad_norm: float = 1.0  # derived; will be recalculated
    # Model
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3"
    max_length: int = Field(512, ge=1)
    use_4bit: bool = True
    # LoRA
    lora_r: int = Field(16, ge=1)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.1, ge=0, le=1)
    # Data
    num_samples: int | None = Field(default=50, ge=1)
    # Monitoring
    save_every: int = Field(5, ge=1)
    log_every: int = Field(1, ge=1)
    enable_tensorboard: bool = True

    # Recompute derived fields after validation
    @model_validator(mode="after")
    def _derive(self):
        self.max_grad_norm = 0.3 if self.use_4bit else 1.0
        return self

    @classmethod
    def from_overrides(
        cls, overrides=None, *, strict_unknown_keys: bool = True
    ) -> "Config":
        if overrides is None or (
            isinstance(overrides, str) and overrides.strip() == ""
        ):
            return cls()
        if isinstance(overrides, str):
            return cls.model_validate_json(overrides)
        if isinstance(overrides, dict):
            return cls.model_validate(overrides)
        raise TypeError("overrides must be dict | JSON str | None")
