from __future__ import annotations
from typing import Iterable, List, Optional
import os
import importlib.util
import numpy as np

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import importlib  # local to avoid global linter issues
    torch = importlib.import_module("torch")  # type: ignore[assignment]
    nn = importlib.import_module("torch.nn")  # type: ignore[assignment]
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


MODEL_FILENAME = os.path.join(os.path.dirname(__file__), "model.pth")


if TORCH_AVAILABLE:
    class RuleMLP(nn.Module):  # type: ignore[misc]
        def __init__(self, n_rules: int) -> None:
            super().__init__()
            self.seq = nn.Sequential(
                nn.Linear(n_rules, max(8, n_rules // 2)),
                nn.ReLU(),
                nn.Linear(max(8, n_rules // 2), 1),
                nn.Sigmoid(),
            )

        def forward(self, x):  # type: ignore[override]
            return self.seq(x)
else:
    # Define a minimal placeholder so references don't fail if used accidentally.
    class RuleMLP:  # type: ignore[no-redef]
        def __init__(self, n_rules: int) -> None:
            raise RuntimeError("PyTorch is not available. Install torch to use the neuro layer.")


def _ensure_tensor(array_like: Iterable[float]):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not available. Cannot create tensors.")
    return torch.as_tensor(np.array(list(array_like), dtype=np.float32))


def predict_with_neuro_layer(rule_activations: List[float]) -> Optional[float]:
    """
    If a trained model exists, use it to predict risk in [0,1].
    Returns None if torch unavailable or model missing.
    """
    if not TORCH_AVAILABLE or not os.path.exists(MODEL_FILENAME):
        return None
    n_rules = len(rule_activations)
    model = RuleMLP(n_rules)
    model.load_state_dict(torch.load(MODEL_FILENAME, map_location="cpu"))  # type: ignore[arg-type]
    if TORCH_AVAILABLE:
        model.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            x = _ensure_tensor(rule_activations).unsqueeze(0)
            y = model(x).squeeze(0).item()  # type: ignore[operator]
        return float(y)
    return None


def train_model(X: np.ndarray, y: np.ndarray, epochs: int = 200, lr: float = 1e-2) -> Optional[str]:
    """
    Train model on provided data (X: [num_samples, n_rules], y: [num_samples]).
    Saves to model.pth on success. Returns model path or None if torch unavailable.
    """
    if not TORCH_AVAILABLE:
        return None

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    n_rules = X.shape[1]

    model = RuleMLP(n_rules)  # type: ignore[call-arg]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # type: ignore[union-attr]
    criterion = nn.MSELoss()  # type: ignore[operator]

    X_t = torch.as_tensor(X)  # type: ignore[assignment]
    y_t = torch.as_tensor(y)  # type: ignore[assignment]

    model.train()  # type: ignore[union-attr]
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)  # type: ignore[operator]
        loss = criterion(pred, y_t)  # type: ignore[operator]
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), MODEL_FILENAME)  # type: ignore[union-attr]
    return MODEL_FILENAME


