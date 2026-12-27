import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class PretrainedTransformerLanguageModel(nn.Module):

    def __init__(
        self,
        model_id="HuggingFaceTB/SmolLM2-360M",
        pad_token_id=None,
        torch_dtype=None,
        gradient_checkpointing=False,
    ):
        super(PretrainedTransformerLanguageModel, self).__init__()

        load_kwargs = {"dtype": torch_dtype} if torch_dtype is not None else {}

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        self.config = self.model.config

        if pad_token_id is not None:
            self.model.config.pad_token_id = pad_token_id

        if gradient_checkpointing:
            self.model.config.use_cache = False
            self.model.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)
