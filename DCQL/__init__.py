"""
DCQL (Deep Convolutional Q-Learning) ile Pong.

Proje kök dizininden çalıştır:
    python -m DCQL.DCQL_TrainAgent   # ajanı eğit
    python -m DCQL.DCQL_PlayAgent    # eğitilmiş ajanı izle

Eğitilen modeller proje kök dizinindeki models/ klasörüne kaydedilir.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent

MODEL_PATH = ROOT_DIR / "models" / "DCQL_Pong_model.pt"
HISTORY_PLOT_PATH = PACKAGE_DIR / "DCQL_Pong_history.png"
