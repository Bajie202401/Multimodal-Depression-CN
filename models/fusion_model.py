import torch, torch.nn as nn, random
from models.audio_model import AudioEncoderHead
from models.text_model import TextEncoderHead
class LateFusionModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.task = cfg['task']
        self.use_audio = cfg['data']['use_audio']
        self.use_text = cfg['data']['use_text']
        self.modality_dropout_p = cfg['models']['modality_dropout_p']
        # alpha range constraints (default [0.0, 1.0])
        self.alpha_min = float(cfg['models'].get('alpha_min', 0.0))
        self.alpha_max = float(cfg['models'].get('alpha_max', 1.0))
        if self.use_audio: self.audio = AudioEncoderHead(cfg['models']['audio_model_name'], task=self.task)
        if self.use_text: self.text = TextEncoderHead(cfg['models']['text_model_name'], task=self.task)
        self.alpha = nn.Parameter(torch.tensor(0.5))
    def forward(self, batch, train_mode=False):
        logits_list = []
        drop_audio = drop_text = False
        if train_mode and self.modality_dropout_p > 0:
            import random as _r
            if self.use_audio and _r.random() < self.modality_dropout_p: drop_audio = True
            if self.use_text and _r.random() < self.modality_dropout_p: drop_text = True
            if drop_audio and drop_text: drop_text = False
        if self.use_audio and not drop_audio and 'audio' in batch:
            logits_list.append(self.audio(batch['audio']))
        if self.use_text and not drop_text and 'input_ids' in batch:
            logits_list.append(self.text(batch['input_ids'], batch['attention_mask']))
        if len(logits_list)==1:
            return logits_list[0], {'audio': not drop_audio and self.use_audio, 'text': not drop_text and self.use_text}
        la, lb = logits_list[0], logits_list[1]
        alpha = torch.clamp(self.alpha, self.alpha_min, self.alpha_max)
        fused = alpha * la + (1 - alpha) * lb
        return fused, {'audio': not drop_audio and self.use_audio, 'text': not drop_text and self.use_text}
