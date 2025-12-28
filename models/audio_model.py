import torch, torch.nn as nn
from transformers import AutoModel
class AudioEncoderHead(nn.Module):
    def __init__(self, model_name: str, task: str = "binary"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(hidden, 2 if task=='binary' else 1)
        self.task = task
    def forward(self, audio_feat):
        out = self.encoder(input_values=audio_feat, attention_mask=(audio_feat!=0).long())
        x = out.last_hidden_state.transpose(1,2)
        x = self.pool(x).squeeze(-1)
        return self.head(x)
