from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred).statistic
    pearson = pearsonr(y_true, y_pred)[0]
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "spearman": float(spearman),
        "pearson": float(pearson),
    }


def load_dataset(path: Path, target: str, feature_columns: List[str]) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
    missing = set(feature_columns) - set(df.columns)
    for col in missing:
        df[col] = "NA"
    df = df.copy()
    for col in feature_columns:
        df[col] = df[col].astype(str)
    y = df[target].to_numpy(dtype=np.float32)
    X = df[feature_columns]
    return X, y


def build_vocab(smiles_list: List[str]) -> Dict[str, int]:
    chars = set()
    for smi in smiles_list:
        chars.update(smi)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for ch in sorted(chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_smiles(smiles: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    if not smiles:
        return [vocab[UNK_TOKEN]]
    ids = [vocab.get(ch, vocab[UNK_TOKEN]) for ch in smiles]
    if max_len > 0:
        ids = ids[:max_len]
    return ids


class SmilesDataset(Dataset):
    def __init__(
        self,
        head_list: List[str],
        tail1_list: List[str],
        tail2_list: List[str],
        y: np.ndarray,
        vocab: Dict[str, int],
        max_len: int,
    ) -> None:
        self.head_ids = [encode_smiles(s, vocab, max_len) for s in head_list]
        self.tail1_ids = [encode_smiles(s, vocab, max_len) for s in tail1_list]
        self.tail2_ids = [encode_smiles(s, vocab, max_len) for s in tail2_list]
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.head_ids[idx], self.tail1_ids[idx], self.tail2_ids[idx], self.y[idx]


def collate_smiles(batch):
    heads, tail1s, tail2s, ys = zip(*batch)

    head_t = pad_sequence([torch.tensor(x, dtype=torch.long) for x in heads], batch_first=True)
    tail1_t = pad_sequence([torch.tensor(x, dtype=torch.long) for x in tail1s], batch_first=True)
    tail2_t = pad_sequence([torch.tensor(x, dtype=torch.long) for x in tail2s], batch_first=True)

    head_len = torch.tensor([len(x) for x in heads], dtype=torch.long)
    tail1_len = torch.tensor([len(x) for x in tail1s], dtype=torch.long)
    tail2_len = torch.tensor([len(x) for x in tail2s], dtype=torch.long)
    y_t = torch.tensor(ys, dtype=torch.float32)
    return head_t, head_len, tail1_t, tail1_len, tail2_t, tail2_len, y_t


class SmilesEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def forward(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        lengths = lengths.clamp(min=1)
        emb = self.embed(seq)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        batch = seq.size(0)
        h_n = h_n.view(self.num_layers, 2, batch, self.hidden_dim)
        last = h_n[-1]
        return torch.cat([last[0], last[1]], dim=1)


class SmilesRegressor(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        mlp_dims: List[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = SmilesEncoder(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        in_dim = hidden_dim * 2 * 3
        layers: List[nn.Module] = []
        prev = in_dim
        for dim in mlp_dims:
            layers.append(nn.Linear(prev, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = dim
        layers.append(nn.Linear(prev, 1))
        self.regressor = nn.Sequential(*layers)

    def forward(
        self,
        head: torch.Tensor,
        head_len: torch.Tensor,
        tail1: torch.Tensor,
        tail1_len: torch.Tensor,
        tail2: torch.Tensor,
        tail2_len: torch.Tensor,
    ) -> torch.Tensor:
        head_vec = self.encoder(head, head_len)
        tail1_vec = self.encoder(tail1, tail1_len)
        tail2_vec = self.encoder(tail2, tail2_len)
        features = torch.cat([head_vec, tail1_vec, tail2_vec], dim=1)
        return self.regressor(features).squeeze(-1)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_smiles)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    losses: List[float] = []
    for head, head_len, tail1, tail1_len, tail2, tail2_len, yb in loader:
        head = head.to(device)
        head_len = head_len.to(device)
        tail1 = tail1.to(device)
        tail1_len = tail1_len.to(device)
        tail2 = tail2.to(device)
        tail2_len = tail2_len.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        preds = model(head, head_len, tail1, tail1_len, tail2, tail2_len)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("inf")


def eval_epoch(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> float:
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for head, head_len, tail1, tail1_len, tail2, tail2_len, yb in loader:
            head = head.to(device)
            head_len = head_len.to(device)
            tail1 = tail1.to(device)
            tail1_len = tail1_len.to(device)
            tail2 = tail2.to(device)
            tail2_len = tail2_len.to(device)
            yb = yb.to(device)
            preds = model(head, head_len, tail1, tail1_len, tail2, tail2_len)
            loss = criterion(preds, yb)
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("inf")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    patience: int,
) -> Tuple[Dict[str, List[float]], Dict[str, torch.Tensor]]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": []}
    best_state: Dict[str, torch.Tensor] = {}
    best_val = float("inf")
    wait = 0

    for _ in range(epochs):
        train_loss = train_epoch(model, train_loader, device, optimizer, criterion)
        val_loss = eval_epoch(model, val_loader, device, criterion)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    return history, best_state


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for head, head_len, tail1, tail1_len, tail2, tail2_len, _ in loader:
            head = head.to(device)
            head_len = head_len.to(device)
            tail1 = tail1.to(device)
            tail1_len = tail1_len.to(device)
            tail2 = tail2.to(device)
            tail2_len = tail2_len.to(device)
            out = model(head, head_len, tail1, tail1_len, tail2, tail2_len)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds, axis=0)


def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer learning with SMILES language encoder (AA -> MAN)")
    parser.add_argument("--aa-path", type=Path, default=Path("/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv"))
    parser.add_argument("--man-path", type=Path, default=Path("/home/haowei/Lipid/New_attempt/data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("New_attempt/log_compare/transfer_smiles_language"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--mlp-dims", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--pretrain-epochs", type=int, default=200)
    parser.add_argument("--finetune-epochs", type=int, default=150)
    parser.add_argument("--freeze-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--max-len", type=int, default=120)
    args = parser.parse_args()

    set_seed(args.seed)

    feature_columns = ["head_group", "tail_1", "tail_2"]

    X_aa_raw, y_aa = load_dataset(args.aa_path, "Mean_Log10", feature_columns)
    X_man_raw, y_man = load_dataset(args.man_path, "log10", feature_columns)

    smiles_all = (
        X_aa_raw["head_group"].tolist()
        + X_aa_raw["tail_1"].tolist()
        + X_aa_raw["tail_2"].tolist()
        + X_man_raw["head_group"].tolist()
        + X_man_raw["tail_1"].tolist()
        + X_man_raw["tail_2"].tolist()
    )
    vocab = build_vocab(smiles_all)

    y_scaler = StandardScaler()
    y_aa_scaled = y_scaler.fit_transform(y_aa.reshape(-1, 1)).reshape(-1)
    y_man_scaled = y_scaler.transform(y_man.reshape(-1, 1)).reshape(-1)

    aa_train_idx, aa_val_idx = train_test_split(
        np.arange(len(X_aa_raw)),
        test_size=args.val_size,
        random_state=args.seed,
    )
    man_train_idx, man_val_idx = train_test_split(
        np.arange(len(X_man_raw)),
        test_size=args.val_size,
        random_state=args.seed,
    )

    aa_train_ds = SmilesDataset(
        X_aa_raw.loc[aa_train_idx, "head_group"].tolist(),
        X_aa_raw.loc[aa_train_idx, "tail_1"].tolist(),
        X_aa_raw.loc[aa_train_idx, "tail_2"].tolist(),
        y_aa_scaled[aa_train_idx],
        vocab,
        args.max_len,
    )
    aa_val_ds = SmilesDataset(
        X_aa_raw.loc[aa_val_idx, "head_group"].tolist(),
        X_aa_raw.loc[aa_val_idx, "tail_1"].tolist(),
        X_aa_raw.loc[aa_val_idx, "tail_2"].tolist(),
        y_aa_scaled[aa_val_idx],
        vocab,
        args.max_len,
    )
    man_train_ds = SmilesDataset(
        X_man_raw.loc[man_train_idx, "head_group"].tolist(),
        X_man_raw.loc[man_train_idx, "tail_1"].tolist(),
        X_man_raw.loc[man_train_idx, "tail_2"].tolist(),
        y_man_scaled[man_train_idx],
        vocab,
        args.max_len,
    )
    man_val_ds = SmilesDataset(
        X_man_raw.loc[man_val_idx, "head_group"].tolist(),
        X_man_raw.loc[man_val_idx, "tail_1"].tolist(),
        X_man_raw.loc[man_val_idx, "tail_2"].tolist(),
        y_man_scaled[man_val_idx],
        vocab,
        args.max_len,
    )

    aa_train_loader = make_loader(aa_train_ds, args.batch_size, True)
    aa_val_loader = make_loader(aa_val_ds, args.batch_size, False)
    man_train_loader = make_loader(man_train_ds, args.batch_size, True)
    man_val_loader = make_loader(man_val_ds, args.batch_size, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SmilesRegressor(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        mlp_dims=args.mlp_dims,
        dropout=args.dropout,
    ).to(device)

    pretrain_history, pretrain_state = train_model(
        model,
        aa_train_loader,
        aa_val_loader,
        epochs=args.pretrain_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        patience=args.patience,
    )
    model.load_state_dict(pretrain_state)

    aa_val_pred_scaled = predict(model, aa_val_loader, device)
    aa_val_pred = y_scaler.inverse_transform(aa_val_pred_scaled.reshape(-1, 1)).reshape(-1)
    aa_val_true = y_aa[aa_val_idx]

    if args.freeze_epochs > 0:
        set_requires_grad(model.encoder, False)
        freeze_history, freeze_state = train_model(
            model,
            man_train_loader,
            man_val_loader,
            epochs=args.freeze_epochs,
            lr=args.finetune_lr,
            weight_decay=args.weight_decay,
            device=device,
            patience=max(5, args.patience // 2),
        )
        model.load_state_dict(freeze_state)
        set_requires_grad(model.encoder, True)
    else:
        freeze_history = {"train_loss": [], "val_loss": []}

    finetune_history, finetune_state = train_model(
        model,
        man_train_loader,
        man_val_loader,
        epochs=args.finetune_epochs,
        lr=args.finetune_lr,
        weight_decay=args.weight_decay,
        device=device,
        patience=args.patience,
    )
    model.load_state_dict(finetune_state)

    man_val_pred_scaled = predict(model, man_val_loader, device)
    man_val_pred = y_scaler.inverse_transform(man_val_pred_scaled.reshape(-1, 1)).reshape(-1)
    man_val_true = y_man[man_val_idx]

    man_full_ds = SmilesDataset(
        X_man_raw["head_group"].tolist(),
        X_man_raw["tail_1"].tolist(),
        X_man_raw["tail_2"].tolist(),
        y_man_scaled,
        vocab,
        args.max_len,
    )
    man_full_loader = make_loader(man_full_ds, args.batch_size, False)
    man_full_pred_scaled = predict(model, man_full_loader, device)
    man_full_pred = y_scaler.inverse_transform(man_full_pred_scaled.reshape(-1, 1)).reshape(-1)

    metrics = {
        "aa_pretrain": {
            "train_history": pretrain_history,
            "val_metrics": compute_metrics(aa_val_true, aa_val_pred),
        },
        "man_finetune": {
            "freeze_history": freeze_history,
            "train_history": finetune_history,
            "val_metrics": compute_metrics(man_val_true, man_val_pred),
        },
        "config": {
            "feature_columns": feature_columns,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "mlp_dims": args.mlp_dims,
            "dropout": args.dropout,
            "pretrain_epochs": args.pretrain_epochs,
            "finetune_epochs": args.finetune_epochs,
            "freeze_epochs": args.freeze_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "finetune_lr": args.finetune_lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "val_size": args.val_size,
            "seed": args.seed,
            "max_len": args.max_len,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)
    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    torch.save(pretrain_state, args.output_dir / "smiles_pretrained_aa.pt")
    torch.save(finetune_state, args.output_dir / "smiles_finetuned_man.pt")
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(metrics["config"], f, indent=2)

    val_pred_df = pd.DataFrame(
        {
            "index": man_val_idx,
            "y_true": man_val_true,
            "y_pred": man_val_pred,
        }
    )
    val_pred_df.to_csv(args.output_dir / "man_val_predictions.csv", index=False)

    full_pred_df = pd.DataFrame(
        {
            "index": np.arange(len(man_full_pred)),
            "y_true": y_man,
            "y_pred": man_full_pred,
        }
    )
    full_pred_df.to_csv(args.output_dir / "man_full_predictions.csv", index=False)


if __name__ == "__main__":
    main()
