# config.py
from pathlib import Path

DATA_DIR = Path("dataset")
OUTPUT_DIR = Path("output")

MODEL_PATH = "F5-TTS_RUSSIAN/F5TTS_v1_Base_v2"  # или другая подмодель

TRAINING_ARGS = {
    "num_epochs": 10,
    "batch_size": 16,
    "learning_rate": 1e-4,
    "grad_accumulation_steps": 1,
    "save_every_n_epochs": 1,
    "log_every_n_steps": 100,
    "warmup_steps": 200,
    "max_audio_length_sec": 10.0,  # отсекаем длинные аудио
    "sample_rate": 16000,
}