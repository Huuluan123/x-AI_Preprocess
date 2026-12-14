import time
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.explain import Explainer, GNNExplainer, fidelity


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ablation_datasets(data_path):
    """
    Tạo 2 phiên bản từ cùng một tập dữ liệu gốc:
    1. baseline_list: Chỉ giữ đặc trưng AST (201 chiều) và cạnh AST thuần
    2. proposed_list: Giữ đầy đủ AST + Word2Vec (265 chiều) và cạnh AST + Data-Flow
    """
    raw_obj = torch.load(data_path, weights_only=False)
    num_types = raw_obj["num_node_types"]
    w2v_emb = raw_obj["w2v_embeddings"]

    baseline_list = []
    proposed_list = []

    for g in raw_obj["graphs"]:
        x_syntax = F.one_hot(g["node_types"].long(), num_classes=num_types).float()
        x_sem = w2v_emb[g["token_ids"].long()]
        x_full = torch.cat([x_syntax, x_sem], dim=-1)

        edge_full = g["edge_index"].long()
        src, dst = edge_full[0], edge_full[1]
        ast_mask = (src < dst)
        ast_children = dst[ast_mask]
        ast_parents = src[ast_mask]

        keep_ast = torch.zeros_like(ast_children, dtype=torch.bool)
        seen_child = set()
        for idx in range(ast_children.size(0)):
            c = int(ast_children[idx].item())
            if c not in seen_child:
                seen_child.add(c)
                keep_ast[idx] = True

        u_ast = ast_parents[keep_ast]
        v_ast = ast_children[keep_ast]
        edge_ast = torch.stack([torch.cat([u_ast, v_ast]), torch.cat([v_ast, u_ast])], dim=0)

        y = torch.tensor([g["y"]], dtype=torch.long)

        baseline_list.append(Data(x=x_syntax, edge_index=edge_ast, y=y))
        proposed_list.append(Data(x=x_full, edge_index=edge_full, y=y))

    return baseline_list, proposed_list


class GINClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=128, num_classes=2):
        super().__init__()
        self.input_proj = Linear(in_channels, hidden_channels)
        self.conv1 = GINConv(Sequential(
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
        ))
        self.conv2 = GINConv(Sequential(
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
        ))
        self.conv3 = GINConv(Sequential(
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
            Linear(hidden_channels, hidden_channels), BatchNorm1d(hidden_channels), ReLU(),
        ))
        self.lin1 = Linear(hidden_channels * 2, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = F.relu(self.input_proj(x))
        h1 = self.conv1(h, edge_index) + h
        h2 = self.conv2(h1, edge_index) + h1
        h3 = self.conv3(h2, edge_index) + h2
        out = torch.cat([global_mean_pool(h3, batch), global_max_pool(h3, batch)], dim=-1)
        out = F.dropout(F.relu(self.lin1(out)), p=0.4, training=self.training)
        return self.lin2(out)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_at_fixed_threshold(model, loader, device, threshold=0.50):
    model.eval()
    tp = fp = tn = fn = 0
    for batch in loader:
        batch = batch.to(device)
        probs = F.softmax(model(batch.x, batch.edge_index, batch.batch), dim=-1)[:, 1]
        preds = (probs >= threshold).long()
        targets = batch.y.view(-1)
        tp += int(((preds == 1) & (targets == 1)).sum())
        fp += int(((preds == 1) & (targets == 0)).sum())
        tn += int(((preds == 0) & (targets == 0)).sum())
        fn += int(((preds == 0) & (targets == 1)).sum())

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return acc, prec, rec, f1


def run_single_experiment(name, train_ds, val_ds, test_ds, device, epochs=60, batch_size=64, lr=0.001, seed=42):
    set_seed(seed)
    in_channels = train_ds[0].x.size(1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    model = GINClassifier(in_channels=in_channels, hidden_channels=128, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        _, _, _, val_f1 = evaluate_at_fixed_threshold(model, val_loader, device, threshold=0.50)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    train_time = time.time() - t_start
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Đánh giá trên Test tại đúng ngưỡng cố định 0.50
    acc, prec, rec, f1 = evaluate_at_fixed_threshold(model, test_loader, device, threshold=0.50)

    # Chạy GNNExplainer trên 50 mẫu True Positive tại ngưỡng 0.50
    model.eval()
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200, lr=0.01),
        explanation_type="model",
        node_mask_type=None,
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="graph", return_type="raw"),
    )

    candidates = []
    with torch.no_grad():
        for s in test_ds:
            if s.y.item() == 1:
                sd = s.to(device)
                p1 = F.softmax(model(sd.x, sd.edge_index), dim=-1)[0, 1].item()
                if p1 >= 0.50:
                    candidates.append(s)
            if len(candidates) >= 50:
                break

    fid_pos_list, fid_neg_list, spar_list, time_list = [], [], [], []
    for s in candidates:
        s = s.to(device)
        t0 = time.time()
        exp = explainer(s.x, s.edge_index)
        em = exp.edge_mask
        k = max(1, int(round(0.3 * em.numel())))
        topk = torch.topk(em, k).indices
        bmask = torch.zeros_like(em)
        bmask[topk] = 1.0
        exp.edge_mask = bmask
        time_list.append(time.time() - t0)
        spar_list.append(1.0 - k / em.numel())
        fp_val, fn_val = fidelity(explainer, exp)
        fid_pos_list.append(fp_val)
        fid_neg_list.append(fn_val)

    return {
        "name": name,
        "in_channels": in_channels,
        "train_time": train_time,
        "acc": acc * 100,
        "prec": prec * 100,
        "rec": rec * 100,
        "f1": f1 * 100,
        "fid_pos": sum(fid_pos_list) / len(fid_pos_list),
        "fid_neg": sum(fid_neg_list) / len(fid_neg_list),
        "sparsity": (sum(spar_list) / len(spar_list)) * 100,
        "xai_time": sum(time_list) / len(time_list),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./data/devign_graphs_opt.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Fair Ablation Study on {device} (Fixed Threshold = 0.50)...")

    base_ds, prop_ds = load_ablation_datasets(args.data_path)

    # Dùng chung một hoán vị chỉ số để Train / Val / Test giống hệt nhau 100%
    set_seed(args.seed)
    indices = list(range(len(base_ds)))
    random.shuffle(indices)

    n_train = int(len(indices) * 0.8)
    n_val = int(len(indices) * 0.1)
    tr_idx = indices[:n_train]
    va_idx = indices[n_train:n_train + n_val]
    te_idx = indices[n_train + n_val:]

    res_base = run_single_experiment(
        "Baseline (AST thuần)",
        [base_ds[i] for i in tr_idx], [base_ds[i] for i in va_idx], [base_ds[i] for i in te_idx],
        device, epochs=args.epochs, seed=args.seed
    )
    res_prop = run_single_experiment(
        "Proposed (AST + W2V + Data-Flow)",
        [prop_ds[i] for i in tr_idx], [prop_ds[i] for i in va_idx], [prop_ds[i] for i in te_idx],
        device, epochs=args.epochs, seed=args.seed
    )

    print("\n" + "=" * 85)
    print("KẾT QUẢ ĐỐI CHỨNG CÔNG BẰNG (FAIR ABLATION STUDY - CÙNG KIẾN TRÚC & THRESHOLD = 0.50)")
    print("=" * 85)
    print(f"{'Chỉ số (Metric)':<38} | {'Baseline (AST)':<20} | {'Proposed (Full)':<20}")
    print("-" * 85)
    print(f"{'Số chiều đặc trưng nút':<38} | {res_base['in_channels']:<20} | {res_prop['in_channels']:<20}")
    print(f"{'Ngưỡng phân loại (Threshold)':<38} | {'0.50 (Cố định)':<20} | {'0.50 (Cố định)':<20}")
    print(f"{'Test Accuracy (%)':<38} | {res_base['acc']:<20.2f} | {res_prop['acc']:<20.2f}")
    print(f"{'Test Precision (%)':<38} | {res_base['prec']:<20.2f} | {res_prop['prec']:<20.2f}")
    print(f"{'Test Recall (%)':<38} | {res_base['rec']:<20.2f} | {res_prop['rec']:<20.2f}")
    print(f"{'Test F1-Score (%)':<38} | {res_base['f1']:<20.2f} | {res_prop['f1']:<20.2f}")
    print("-" * 85)
    print(f"{'Fidelity+ (Càng cao càng tốt)':<38} | {res_base['fid_pos']:<20.4f} | {res_prop['fid_pos']:<20.4f}")
    print(f"{'Fidelity- (Càng thấp càng tốt)':<38} | {res_base['fid_neg']:<20.4f} | {res_prop['fid_neg']:<20.4f}")
    print(f"{'Sparsity (%)':<38} | {res_base['sparsity']:<20.2f} | {res_prop['sparsity']:<20.2f}")
    print(f"{'Thời gian XAI / đồ thị (s)':<38} | {res_base['xai_time']:<20.3f} | {res_prop['xai_time']:<20.3f}")
    print("=" * 85)


if __name__ == "__main__":
    main()