import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

from .data_cv import load_cv_split, subsample
from .text_norm import normalize_text
from .wer import corpus_rate, utt_errors


class CVDataset(Dataset):
    """Menghitung fitur log-mel saat dibutuhkan (hemat RAM)."""

    def __init__(self, items, feature_extractor, tokenizer):
        self.items, self.fe, self.tok = items, feature_extractor, tokenizer

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        from faster_whisper import decode_audio

        for attempt in range(5):  # lewati file rusak
            it = self.items[(idx + attempt) % len(self.items)]
            try:
                audio = decode_audio(str(it["path"]), sampling_rate=16000)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Terlalu banyak file audio rusak berturut-turut")
        feats = self.fe(audio, sampling_rate=16000).input_features[0]
        labels = self.tok(it["sentence"]).input_ids[:448]
        return {"input_features": feats, "labels": labels}


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", required=True)
    ap.add_argument("--base-model", default="openai/whisper-small")
    ap.add_argument("--out-dir", default="models/whisper-small-id-cv")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--eval-samples", type=int, default=200)
    ap.add_argument("--train-limit", type=int, default=0, help="batasi jumlah data latih (0 = semua)")
    ap.add_argument("--lora", action="store_true", help="pakai LoRA (hemat VRAM; belum diuji penulis)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    fe = WhisperFeatureExtractor.from_pretrained(args.base_model)
    tok = WhisperTokenizer.from_pretrained(args.base_model, language="indonesian", task="transcribe")
    processor = WhisperProcessor.from_pretrained(args.base_model, language="indonesian", task="transcribe")

    train_items = subsample(load_cv_split(args.cv_dir, "train"), args.train_limit, args.seed)
    dev_items = subsample(load_cv_split(args.cv_dir, "dev"), args.eval_samples, args.seed)
    print(f"Data latih: {len(train_items)} | data dev (untuk pemilihan checkpoint): {len(dev_items)}")
    print("Test set TIDAK disentuh di sini; evaluasi akhir dilakukan dengan src.eval_asr.")

    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    model.generation_config.language = "indonesian"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None

    use_ckpt = not args.lora
    if use_ckpt:
        model.config.use_cache = False
    if args.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"],
                                                 lora_dropout=0.05, bias="none"))
        model.print_trainable_parameters()

    def compute_metrics(pred):
        pred_ids, label_ids = pred.predictions, pred.label_ids
        label_ids[label_ids == -100] = tok.pad_token_id
        preds = tok.batch_decode(pred_ids, skip_special_tokens=True)
        refs = tok.batch_decode(label_ids, skip_special_tokens=True)
        per = [utt_errors(normalize_text(r), normalize_text(p), "word") for r, p in zip(refs, preds)
               if normalize_text(r)]
        return {"wer": 100 * corpus_rate(per)}

    kwargs = dict(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        max_steps=args.max_steps,
        gradient_checkpointing=use_ckpt,
        fp16=torch.cuda.is_available(),
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        logging_steps=25,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,  # aman di Windows
        seed=args.seed,
    )
    try:
        targs = Seq2SeqTrainingArguments(eval_strategy="steps", **kwargs)
    except TypeError:  # transformers versi lama
        targs = Seq2SeqTrainingArguments(evaluation_strategy="steps", **kwargs)

    import inspect

    trainer_kwargs = dict(
        model=model,
        args=targs,
        train_dataset=CVDataset(train_items, fe, tok),
        eval_dataset=CVDataset(dev_items, fe, tok),
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
    )
    # transformers baru memakai 'processing_class', versi lama memakai 'tokenizer'
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor
    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()

    final_model = trainer.model.merge_and_unload() if args.lora else trainer.model
    out = Path(args.out_dir)
    final_model.save_pretrained(out)
    processor.save_pretrained(out)
    (out / "training_info.json").write_text(json.dumps({
        "base_model": args.base_model, "max_steps": args.max_steps, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "lr": args.lr, "lora": args.lora, "seed": args.seed,
        "train_utterances": len(train_items), "log_history": trainer.state.log_history,
    }, indent=2), encoding="utf-8")
    print(f"Model tersimpan di {out}. Lanjut: konversi ke CTranslate2 lalu jalankan src.eval_asr.")


if __name__ == "__main__":
    main()
