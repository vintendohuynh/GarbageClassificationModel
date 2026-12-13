"""Utility functions for visualization, and training metrics.

Extracted from evaluation code in GarbageMLModel_CS549 notebook (Cell 18).
"""

import os
from typing import Optional
import matplotlib.pyplot as plt


def plot_training_history(history, save_path: Optional[str] = None) -> None:
    """Plots training and validation accuracy and loss curves.

    Args:
        history: Keras History object or dict containing 'accuracy', 'val_accuracy',
                 'loss', and 'val_loss'.
        save_path: Optional path to save the resulting figure as an image.
    """
    history_dict = history.history if hasattr(history, "history") else history

    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy Plot
    if "accuracy" in history_dict:
        ax1.plot(epochs, history_dict["accuracy"], label="Training Accuracy", color="#1f77b4", lw=2)
    if "val_accuracy" in history_dict:
        ax1.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", color="#ff7f0e", lw=2)
    ax1.set_title("Training and Validation Accuracy", fontsize=13)
    ax1.set_xlabel("Epochs", fontsize=11)
    ax1.set_ylabel("Accuracy", fontsize=11)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Loss Plot
    if "loss" in history_dict:
        ax2.plot(epochs, history_dict["loss"], label="Training Loss", color="#1f77b4", lw=2)
    if "val_loss" in history_dict:
        ax2.plot(epochs, history_dict["val_loss"], label="Validation Loss", color="#ff7f0e", lw=2)
    ax2.set_title("Training and Validation Loss", fontsize=13)
    ax2.set_xlabel("Epochs", fontsize=11)
    ax2.set_ylabel("Loss", fontsize=11)
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()
