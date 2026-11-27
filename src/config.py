import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message="IProgress not found")

IN_COLAB = "google.colab" in sys.modules

LAB_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = LAB_DIR.parent / "datasets" / "goodbooks-10k"
RAW_DIR = DATA_ROOT
DATA_URL = "https://github.com/zygmuntz/goodbooks-10k/releases/download/v1.0/goodbooks-10k.zip"
DATA_SHA256 = "261b97b56db61f3fb2ce5aadbb13704d30179fcc986c17ace665a0af9ed00731"
OUT_DIR = LAB_DIR / "outputs" / "goodbooks"
CKPT_DIR = LAB_DIR / "checkpoints"
GEN_DIR = OUT_DIR / "llm"

SEED = 42
K = 10                    # длина списка рекомендаций
POS_RATING = 4            # положительное взаимодействие: оценка 4 или 5
TEST_QUANTILE = 0.8       # разбиение по времени: последние 20 % оценок — тест
VAL_QUANTILE = 0.8        # внутри обучающей части: последние 20 % — валидация

# LLM: переранжирование кандидатов
LLM_USERS = 500           # тестовые пользователи для LLM (одни и те же для всех методов в этом сравнении)
LLM_CANDIDATES = 30       # кандидаты от лучшей модели
LLM_HISTORY = 20          # последних понравившихся книг в промпте
LMSTUDIO_URL = "http://localhost:1234/v1"
QWEN_MODEL = "qwen/qwen3.6-35b-a3b"
OPENAI_MODEL = "gpt-6-luna"
OPENAI_PRICE = (0.10, 0.50)   # $ за 1 млн токенов (вход, выход), developers.openai.com/api/docs/pricing
LLM_MAX_NEW_TOKENS = 200
QWEN_PARAMS = {"temperature": 0, "max_tokens": LLM_MAX_NEW_TOKENS, "reasoning_effort": "none"}
OPENAI_PARAMS = {"temperature": 0, "max_completion_tokens": LLM_MAX_NEW_TOKENS, "reasoning_effort": "none"}
