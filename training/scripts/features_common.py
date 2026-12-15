"""Shared helpers: build upstream's Augmentation from config/hey_nabu.yaml."""
from pathlib import Path


def make_augmenter(cfg: dict, data: Path, augmentation_duration_s="config"):
    from microwakeword.audio.augmentation import Augmentation

    a = cfg["augmentation"]
    aug_dir = Path(data) / "augmentation"
    return Augmentation(
        augmentation_duration_s=a["augmentation_duration_s"]
        if augmentation_duration_s == "config"
        else augmentation_duration_s,
        augmentation_probabilities=dict(a["augmentation_probabilities"]),
        impulse_paths=[str(aug_dir / d) for d in a["impulse_dirs"]],
        background_paths=[str(aug_dir / d) for d in a["background_dirs"]],
        background_min_snr_db=a["background_min_snr_db"],
        background_max_snr_db=a["background_max_snr_db"],
        min_jitter_s=a["min_jitter_s"],
        max_jitter_s=a["max_jitter_s"],
    )
