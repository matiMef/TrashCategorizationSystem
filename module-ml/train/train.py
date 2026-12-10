from pathlib import Path


def run_training(model, data_yaml: Path, epochs: int = 50, batch: int | None = None, seed: int = 42):
    kwargs = {"seed": seed}
    if batch is not None:
        kwargs["batch"] = batch

    results = model.train(data_yaml=data_yaml, epochs=epochs, **kwargs)
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Zakończono trening. Najlepsze wagi: {best_weights}")
    return best_weights