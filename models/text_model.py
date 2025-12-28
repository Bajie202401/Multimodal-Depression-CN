import torch, torch.nn as nn
from transformers import AutoModel
class TextEncoderHead(nn.Module):
    def __init__(self, model_name: str, task: str = "binary"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.head = nn.Linear(hidden, 2 if task=='binary' else 1)
        self.task = task
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return self.head(cls)
