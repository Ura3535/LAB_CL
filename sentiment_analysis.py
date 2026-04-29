"""
================================================================================
АНАЛІЗ ЕМОЦІЙНОЇ НАПРАВЛЕНОСТІ ТЕКСТУ (Sentiment Analysis)
================================================================================
Мова програмування: Python 3.10+
Алгоритм: Transformer (XLM-RoBERTa) — fine-tuning попередньо натренованої моделі
Підтримувані мови: українська, англійська, російська + ще ~100 мов

Чому саме цей вибір:
  • Python — де-факто стандарт для ML/NLP завдяки екосистемі (PyTorch,
    HuggingFace, scikit-learn, pandas, numpy).
  • XLM-RoBERTa — багатомовна трансформерна модель від Facebook AI, яка
    показує state-of-the-art результати для української мови, де класичні
    підходи (Naive Bayes, SVM, LSTM) суттєво поступаються.

Встановлення залежностей:
  pip install torch transformers datasets scikit-learn pandas numpy
================================================================================
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    AutoConfig,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from datasets import load_dataset
import pandas as pd


class Config:
    MODEL_NAME = "xlm-roberta-base"

    NUM_LABELS = 3
    LABELS = {0: "negative", 1: "neutral", 2: "positive"}
    LABELS_UA = {0: "негативний", 1: "нейтральний", 2: "позитивний"}

    MAX_LENGTH = 128
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    EPOCHS = 3
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01

    SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_SAVE_PATH = "./sentiment_model"


class SentimentDataset(Dataset):
    """Обгортка для текстів та міток у форматі, придатному для PyTorch."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }



def load_sample_dataset():
    print("Завантаження датасету KSE-RESEARCH-Group/UAReviews...")
    ds = load_dataset("KSE-RESEARCH-Group/UAReviews")
    df = ds["train"].to_pandas()
    
    TEXT_COL = 'content' 
    LABEL_COL = 'final_emotion' 
    
    # Перейменовуємо для сумісності з іншим вашим кодом
    df = df.rename(columns={TEXT_COL: "text", LABEL_COL: "raw_label"})
    
    label_map = {
        'Happiness': 2,    
        'Neutral': 1, 
        'Surprise': 1,
        'Anger': 0,        
        'Sadness': 0,
        'Disgust': 0,
        'Fear': 0
    }
    
    df["label"] = df["raw_label"].map(label_map).fillna(1).astype(int)
    
    df = df.dropna(subset=["text"])
    
    return df[["text", "label"]]


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        logits = outputs.logits

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        total_loss += outputs.loss.item()
        preds = torch.argmax(outputs.logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def train_model(df, config: Config):
    print(f"Пристрій: {config.DEVICE}")
    print(f"Модель:   {config.MODEL_NAME}\n")

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["text"].values,
        df["label"].values,
        test_size=0.2,
        random_state=config.SEED,
        stratify=df["label"].values,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
    ).to(config.DEVICE)
    
    train_ds = SentimentDataset(train_texts, train_labels, tokenizer, config.MAX_LENGTH)
    val_ds = SentimentDataset(val_texts, val_labels, tokenizer, config.MAX_LENGTH)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    total_steps = len(train_loader) * config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    best_f1 = 0.0
    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, config.DEVICE
        )
        metrics = evaluate(model, val_loader, config.DEVICE)

        print(f"Епоха {epoch}/{config.EPOCHS}")
        print(f"  train: loss={train_loss:.4f}  acc={train_acc:.4f}")
        print(f"  val  : loss={metrics['loss']:.4f}  acc={metrics['accuracy']:.4f} "
              f"f1={metrics['f1']:.4f}\n")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            model.save_pretrained(config.MODEL_SAVE_PATH)
            tokenizer.save_pretrained(config.MODEL_SAVE_PATH)
            print(f"  → збережено модель з f1={best_f1:.4f}\n")

    print("=" * 70)
    print("ФІНАЛЬНІ МЕТРИКИ")
    print("=" * 70)
    print(classification_report(
        metrics["y_true"], metrics["y_pred"],
        target_names=[config.LABELS[i] for i in range(config.NUM_LABELS)],
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(confusion_matrix(metrics["y_true"], metrics["y_pred"]))

    return model, tokenizer


class SentimentPredictor:
    def __init__(self, model_path: str, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        cfg = AutoConfig.from_pretrained("xlm-roberta-base", num_labels=3)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, config=cfg)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, text: str, max_length: int = 128):
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        pred = int(np.argmax(probs))

        return {
            "text": text,
            "label_id": pred,
            "label": Config.LABELS[pred],
            "label_ua": Config.LABELS_UA[pred],
            "confidence": float(probs[pred]),
            "probabilities": {
                Config.LABELS_UA[i]: float(probs[i])
                for i in range(len(probs))
            },
        }

    def predict_batch(self, texts):
        return [self.predict(t) for t in texts]


def main():
    config = Config()

    df = load_sample_dataset()
    print(f"Розмір датасету: {len(df)}")
    print(f"Розподіл класів:\n{df['label'].value_counts().sort_index()}\n")

    train_model(df, config)

    print("\n" + "=" * 70)
    print("ДЕМОНСТРАЦІЯ ПРОГНОЗУВАННЯ")
    print("=" * 70)

    predictor = SentimentPredictor(config.MODEL_SAVE_PATH)
    examples = [
        "Це найкраще, що зі мною траплялося!",
        "Звичайний продукт, нічого особливого.",
        "Я страшенно розчарований цією покупкою.",
        "The service was absolutely terrible.",
    ]
    for ex in examples:
        result = predictor.predict(ex)
        print(f"\nТекст: {result['text']}")
        print(f"  → клас: {result['label_ua']} (впевненість: {result['confidence']:.2%})")
        print(f"  → ймовірності: {result['probabilities']}")


if __name__ == "__main__":
    main()
