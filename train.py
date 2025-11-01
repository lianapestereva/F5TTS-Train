# train.py
import os
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from f5_tts.model import F5TTS  # ← убедитесь, что путь корректен
from f5_tts.data import AudioDataset, collate_fn
from config import MODEL_PATH, TRAINING_ARGS, DATA_DIR, OUTPUT_DIR

def main():
    accelerator = Accelerator()
    device = accelerator.device

    # Загрузка предобученной модели
    model = F5TTS.from_pretrained(MODEL_PATH)
    model.to(device)

    # Датасет и загрузчик
    dataset = AudioDataset(
        metafile=DATA_DIR / "metadata.csv",
        wav_dir=DATA_DIR / "wavs",
        max_length_sec=TRAINING_ARGS["max_audio_length_sec"],
        sample_rate=TRAINING_ARGS["sample_rate"]
    )
    dataloader = DataLoader(
        dataset,
        batch_size=TRAINING_ARGS["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING_ARGS["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TRAINING_ARGS["num_epochs"])

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    # Обучение
    for epoch in range(TRAINING_ARGS["num_epochs"]):
        model.train()
        for step, batch in enumerate(dataloader):
            loss = model(batch["texts"], batch["audios"])
            accelerator.backward(loss)
            if (step + 1) % TRAINING_ARGS["grad_accumulation_steps"] == 0:
                optimizer.step()
                optimizer.zero_grad()

            if step % TRAINING_ARGS["log_every_n_steps"] == 0:
                accelerator.print(f"Epoch {epoch}, Step {step}, Loss: {loss.item():.4f}")

        scheduler.step()
        if (epoch + 1) % TRAINING_ARGS["save_every_n_epochs"] == 0:
            save_path = OUTPUT_DIR / f"epoch_{epoch+1}"
            accelerator.save_model(model, save_path)
            accelerator.print(f"Model saved to {save_path}")

if __name__ == "__main__":
    main()