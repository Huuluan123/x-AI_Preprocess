import json
import re
import torch
import numpy as np
from gensim.models import Word2Vec
import tree_sitter_c as tsc
from tree_sitter import Language, Parser

C_LANGUAGE = Language(tsc.language())
parser = Parser(C_LANGUAGE)

node_type_to_id = {}
token_to_id = {"<UNK>": 0, "<INTERNAL>": 1}


def get_node_type_id(node_type):
    if node_type not in node_type_to_id:
        node_type_to_id[node_type] = len(node_type_to_id)
    return node_type_to_id[node_type]


def tokenize_code(code_str):
    # Tách token C/C++ cơ bản (tên biến, hàm, toán tử, số)
    return re.findall(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|->|&&|\|\||[^\s\w]", code_str)


def parse_ast_and_dataflow(code_str, label, max_nodes=500):
    code_bytes = bytes(code_str, "utf8")
    tree = parser.parse(code_bytes)
    root = tree.root_node

    node_types = []
    node_tokens = []
    edges_src = []
    edges_dst = []

    # Lưu vết các nút identifier theo tên biến để tạo cạnh Data-Flow (Def-Use)
    var_occurrences = {}

    queue = [(root, -1)]
    while queue and len(node_types) < max_nodes:
        curr_node, parent_idx = queue.pop(0)
        curr_idx = len(node_types)
        n_type = curr_node.type
        node_types.append(get_node_type_id(n_type))

        # Lấy text thực tế nếu là nút lá (leaf node)
        if len(curr_node.children) == 0:
            tok_text = code_bytes[curr_node.start_byte:curr_node.end_byte].decode("utf8", errors="ignore").strip()
            if not tok_text:
                tok_text = "<INTERNAL>"
        else:
            tok_text = "<INTERNAL>"

        node_tokens.append(tok_text)

        # 1. Cạnh cấu trúc cây AST (vô hướng)
        if parent_idx != -1:
            edges_src.extend([parent_idx, curr_idx])
            edges_dst.extend([curr_idx, parent_idx])

        # 2. Cạnh Data-Flow: Nối các lần xuất hiện liên tiếp của cùng một biến (identifier)
        if n_type == "identifier" and tok_text != "<INTERNAL>":
            if tok_text in var_occurrences:
                prev_idx = var_occurrences[tok_text]
                edges_src.extend([prev_idx, curr_idx])
                edges_dst.extend([curr_idx, prev_idx])
            var_occurrences[tok_text] = curr_idx

        for child in curr_node.children:
            queue.append((child, curr_idx))

    if len(node_types) < 2 or len(edges_src) == 0:
        return None

    return node_types, node_tokens, edges_src, edges_dst, int(label)


print("[1/3] Đang đọc ./function.json và huấn luyện Word2Vec ngữ nghĩa C/C++...")
with open("./function.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

sentences = [tokenize_code(item["func"]) for item in raw_data]
w2v_dim = 64
w2v_model = Word2Vec(
    sentences=sentences,
    vector_size=w2v_dim,
    window=5,
    min_count=2,
    workers=4,
    epochs=10,
    seed=42,
)

# Xây dựng bảng từ vựng và ma trận embedding chung
vocab_words = ["<UNK>", "<INTERNAL>"] + list(w2v_model.wv.index_to_key)
token_to_id = {w: i for i, w in enumerate(vocab_words)}

rng = np.random.default_rng(42)
emb_matrix = np.zeros((len(vocab_words), w2v_dim), dtype=np.float32)
emb_matrix[0] = rng.normal(0, 0.1, size=(w2v_dim,))  # <UNK>
# <INTERNAL> giữ nguyên vector 0 để phân biệt với nút lá chứa code

for word, idx in token_to_id.items():
    if word in w2v_model.wv:
        emb_matrix[idx] = w2v_model.wv[word]

print(f"Kích thước từ điển token: {len(vocab_words)} | Chiều Word2Vec: {w2v_dim}")

print("[2/3] Đang trích xuất đồ thị AST + Data-Flow cho 27.318 hàm...")
graphs = []
for item in raw_data:
    parsed = parse_ast_and_dataflow(item["func"], item["target"])
    if parsed is None:
        continue
    node_types, node_tokens, edges_src, edges_dst, label = parsed
    tok_ids = [token_to_id.get(t, 0) for t in node_tokens]

    graphs.append({
        "node_types": torch.tensor(node_types, dtype=torch.uint8),
        "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
        "edge_index": torch.tensor([edges_src, edges_dst], dtype=torch.int16),
        "y": label,
    })

num_node_types = len(node_type_to_id)
print(f"[3/3] Tổng số loại node AST: {num_node_types} | Đồ thị hợp lệ: {len(graphs)}")

torch.save(
    {
        "num_node_types": num_node_types,
        "w2v_embeddings": torch.from_numpy(emb_matrix),
        "graphs": graphs,
    },
    "./data/devign_graphs_opt.pt",
)
print("Đã lưu thành công tại: ./data/devign_graphs_opt.pt")
