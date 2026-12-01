"""LSTM classifier (PyTorch) with a small training wrapper."""
import numpy as np
import config as C


def _torch():
    try:
        import torch, torch.nn as nn
        return torch, nn
    except ImportError as e:
        raise SystemExit("PyTorch is required for the LSTM: pip install torch  (or run train.py --no-lstm)") from e


class LSTMModel:
    """sklearn-like wrapper: fit(Xtr,ytr,Xva,yva) / predict_proba(X) -> P(drowsy)."""

    def __init__(self, n_features=C.N_FEATURES):
        torch, nn = _torch()
        self.torch = torch
        self.mu = None; self.sd = None

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(n_features, C.LSTM_HIDDEN, C.LSTM_LAYERS, batch_first=True)
                s.drop = nn.Dropout(0.3)
                s.fc = nn.Linear(C.LSTM_HIDDEN, 1)

            def forward(s, x):
                o, _ = s.lstm(x)
                return s.fc(s.drop(o[:, -1])).squeeze(-1)

        self.net = Net()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.to(self.device)

    def _prep(self, X):
        return self.torch.tensor((X - self.mu) / self.sd, dtype=self.torch.float32)

    def fit(self, Xtr, ytr, Xva, yva, log=print):
        torch = self.torch
        flat = Xtr.reshape(-1, Xtr.shape[-1])
        self.mu = flat.mean(0, keepdims=True); self.sd = flat.std(0, keepdims=True) + 1e-6
        Xt, yt = self._prep(Xtr), torch.tensor(ytr, dtype=torch.float32)
        pos = max(1.0, (len(ytr) - ytr.sum()) / max(1, ytr.sum()))          # class weight
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos, device=self.device))
        opt = torch.optim.Adam(self.net.parameters(), lr=C.LSTM_LR)
        best, best_state, bad = 1e9, None, 0
        for ep in range(C.LSTM_EPOCHS):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), C.LSTM_BATCH):
                b = perm[i:i + C.LSTM_BATCH]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[b].to(self.device)), yt[b].to(self.device))
                loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                Xv = self._prep(Xva).to(self.device)
                vl = loss_fn(self.net(Xv), torch.tensor(yva, dtype=torch.float32, device=self.device)).item()
            log(f"  epoch {ep + 1:02d}  val loss {vl:.4f}")
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= C.LSTM_PATIENCE:
                    log("  early stop"); break
        self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        torch = self.torch
        self.net.eval()
        out = []
        with torch.no_grad():
            Xt = self._prep(X)
            for i in range(0, len(Xt), 512):
                out.append(torch.sigmoid(self.net(Xt[i:i + 512].to(self.device))).cpu().numpy())
        return np.concatenate(out)

    def save(self, path):
        self.torch.save(dict(state=self.net.state_dict(), mu=self.mu, sd=self.sd), path)

    @classmethod
    def load(cls, path):
        m = cls()
        d = m.torch.load(path, map_location="cpu", weights_only=False)
        m.net.load_state_dict(d["state"]); m.mu, m.sd = d["mu"], d["sd"]
        return m
