import torch, torchaudio, pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoFeatureExtractor

class MultimodalDataset(Dataset):
    def __init__(self, csv_path, split, cfg):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df[cfg['data']['split_column']] == split].reset_index(drop=True)
        self.cfg = cfg
        self.audio_col = cfg['data']['audio_column']
        self.text_col = cfg['data']['text_column']
        self.label_col = cfg['data']['label_column']
        self.sample_rate = cfg['data']['sample_rate']
        self.max_seconds = cfg['data']['max_audio_seconds']
        self.use_audio = cfg['data']['use_audio']
        self.use_text = cfg['data']['use_text']
        self.task = cfg['task']
        if self.use_text:
            self.text_tok = AutoTokenizer.from_pretrained(cfg['models']['text_model_name'])
        if self.use_audio:
            self.audio_extractor = AutoFeatureExtractor.from_pretrained(cfg['models']['audio_model_name'])
    def __len__(self):
        return len(self.df)
    def _load_audio(self, path):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1: wav = wav[:1, :]
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        max_len = int(self.sample_rate * self.max_seconds)
        if wav.shape[1] > max_len: wav = wav[:, :max_len]
        return wav.squeeze(0)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        item = {}
        if self.use_audio and pd.notna(row[self.audio_col]):
            try: item['audio'] = self._load_audio(str(row[self.audio_col]))
            except Exception: item['audio'] = torch.zeros(int(self.sample_rate * self.max_seconds))
        else:
            item['audio'] = None
        text = str(row[self.text_col]) if self.use_text and pd.notna(row[self.text_col]) else ""
        y = int(row[self.label_col]) if self.task == "binary" else float(row[self.label_col])
        item['label'] = y; item['text'] = text
        return item

class MultimodalDatasetDF(Dataset):
    def __init__(self, df, cfg):
        self.df = df.reset_index(drop=True).copy()
        self.cfg = cfg
        self.audio_col = cfg['data']['audio_column']
        self.text_col = cfg['data']['text_column']
        self.label_col = cfg['data']['label_column']
        self.sample_rate = cfg['data']['sample_rate']
        self.max_seconds = cfg['data']['max_audio_seconds']
        self.use_audio = cfg['data']['use_audio']
        self.use_text = cfg['data']['use_text']
        self.task = cfg['task']
        if self.use_text:
            self.text_tok = AutoTokenizer.from_pretrained(cfg['models']['text_model_name'])
        if self.use_audio:
            self.audio_extractor = AutoFeatureExtractor.from_pretrained(cfg['models']['audio_model_name'])
    def __len__(self):
        return len(self.df)
    def _load_audio(self, path):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1: wav = wav[:1, :]
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        max_len = int(self.sample_rate * self.max_seconds)
        if wav.shape[1] > max_len: wav = wav[:, :max_len]
        return wav.squeeze(0)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        item = {}
        if self.use_audio and pd.notna(row[self.audio_col]):
            try: item['audio'] = self._load_audio(str(row[self.audio_col]))
            except Exception: item['audio'] = torch.zeros(int(self.sample_rate * self.max_seconds))
        else:
            item['audio'] = None
        text = str(row[self.text_col]) if self.use_text and pd.notna(row[self.text_col]) else ""
        y = int(row[self.label_col]) if self.task == "binary" else float(row[self.label_col])
        item['label'] = y; item['text'] = text; item['row_index'] = idx
        return item

def collate_fn(batch, cfg):
    use_audio = cfg['data']['use_audio']; use_text = cfg['data']['use_text']; task = cfg['task']
    batch_audio = [b['audio'] for b in batch]; batch_texts = [b['text'] for b in batch]; labels = [b['label'] for b in batch]
    out = {}
    out['labels'] = torch.tensor(labels, dtype=torch.long if task=="binary" else torch.float32)
    if use_audio:
        max_len = max([a.shape[0] if a is not None else 0 for a in batch_audio])
        audio_tensor = torch.zeros(len(batch), max_len)
        for i, a in enumerate(batch_audio):
            if a is not None: audio_tensor[i, :a.shape[0]] = a
        out['audio'] = audio_tensor
    if use_text:
        tok = AutoTokenizer.from_pretrained(cfg['models']['text_model_name'])
        enc = tok(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=256)
        out['input_ids'] = enc['input_ids']; out['attention_mask'] = enc['attention_mask']
    if 'row_index' in batch[0]:
        import torch as _t
        out['row_index'] = _t.tensor([b['row_index'] for b in batch], dtype=_t.long)
    return out

def make_loader(csv_path, split, cfg, shuffle=False):
    ds = MultimodalDataset(csv_path, split, cfg)
    return DataLoader(ds,
                      batch_size=cfg['training']['batch_size'],
                      shuffle=shuffle,
                      num_workers=cfg['training']['num_workers'],
                      collate_fn=lambda b: collate_fn(b, cfg),
                      pin_memory=True)

def make_loader_df(df, cfg, shuffle=False):
    ds = MultimodalDatasetDF(df, cfg)
    return DataLoader(ds,
                      batch_size=cfg['training']['batch_size'],
                      shuffle=shuffle,
                      num_workers=cfg['training']['num_workers'],
                      collate_fn=lambda b: collate_fn(b, cfg),
                      pin_memory=True)
