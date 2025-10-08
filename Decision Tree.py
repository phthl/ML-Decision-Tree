# ======================
# A2 Option 1 — Decision Tree (from scratch)
# Dataset: perthWeather.xlsx (classification: RainTomorrow)
# ======================

import sys
import numpy as np
import pandas as pd

# ----------------------
# Small utilities
# ----------------------
def train_test_split_np(X, y, test_size=0.2, random_state=41):
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    n_test = int(len(X) * test_size)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([y_true, y_pred]))
    C = np.zeros((len(classes), len(classes)), dtype=int)
    for i, ct in enumerate(classes):
        for j, cp in enumerate(classes):
            C[i, j] = int(np.sum((y_true == ct) & (y_pred == cp)))
    return classes, C


# ============================
# 1) Data Loading (Perth Dataset) — robust
# ============================

try:
    data = pd.read_excel('perthWeather.xlsx')
except Exception as e:
    print("❌ Could not read 'perthWeather.xlsx' — ensure the file is in the same folder and 'openpyxl' is installed.")
    print("Error:", e)
    sys.exit(1)

# Normalize headers for flexible matching
original_cols = data.columns.copy()
data.columns = (
    data.columns.str.strip().str.lower().str.replace(r'[^a-z0-9]+', '', regex=True)
)

# Define target + core numeric features (normalized keys)
TARGET_KEY = 'raintomorrow'
REQUIRED_KEYS = [
    'mintemp', 'maxtemp', 'rainfall',
    'windspeed3pm',
    'humidity9am', 'humidity3pm',
    'temp9am', 'temp3pm', 'raintoday'
]

ALIASES = {
    'mintemp':        ['mintemp','min_temp','minimumtemperature'],
    'maxtemp':        ['maxtemp','max_temp','maximumtemperature'],
    'rainfall':       ['rainfall','rainmm','rain(mm)'],
    'windspeed3pm':   ['windspeed3pm','wind3pm','windspeedat3pm','windspeed_3pm'],
    'humidity9am':    ['humidity9am','relativehumidity9am','humid9am'],
    'humidity3pm':    ['humidity3pm','relativehumidity3pm','humid3pm'],
    'temp9am':        ['temp9am','temperature9am','t9am'],
    'temp3pm':        ['temp3pm','temperature3pm','t3pm'],
    'raintoday':      ['raintoday','rain_today'],
    'raintomorrow':   ['raintomorrow','rain_tomorrow']
}


def resolve_key(df_cols_norm, key):
    cands = set(ALIASES.get(key, [key]))
    # Exact match first
    for c in df_cols_norm:
        if c in cands:
            return c
    # Substring fallback
    for c in df_cols_norm:
        if any(cand in c for cand in cands):
            return c
    return None

resolved = {k: resolve_key(data.columns, k) for k in REQUIRED_KEYS + [TARGET_KEY]}

missing = [k for k, v in resolved.items() if v is None]
print("\n[Column resolution]")
for k, v in resolved.items():
    print(f"  {k:<14} -> {v}")
if missing:
    raise KeyError(f"Missing expected columns (after normalisation/aliases): {missing}\nOriginal columns: {list(original_cols)}")

# Map Yes/No to 1/0 for rain columns if they are object/string
def map_yes_no(col_series):
    if col_series.dtype == object:
        return col_series.astype(str).str.strip().str.title().map({'Yes':1,'No':0})
    return col_series

for key in ['raintoday','raintomorrow']:
    col = resolved[key]
    data[col] = map_yes_no(data[col])

# Use only the columns we need
used_cols = [resolved[k] for k in REQUIRED_KEYS] + [resolved[TARGET_KEY]]
# Drop rows with any NA among used columns (simple baseline)
data_used = data.dropna(subset=used_cols).copy()

X_df = data_used[[resolved[k] for k in REQUIRED_KEYS]]
y_ser = data_used[resolved[TARGET_KEY]].astype(int)

X = X_df.to_numpy(dtype=float)
y = y_ser.to_numpy(dtype=int).reshape(-1, 1)

print("\n[Dataset]")
print("Rows (after cleaning):", X.shape[0], "| Features:", X.shape[1])
print("Columns used:", [REQUIRED_KEYS[i] + '→' + X_df.columns[i] for i in range(len(REQUIRED_KEYS))])


# ============================
# 2) Decision Tree (from scratch)
# ============================
class Node:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None,
                 info_gain=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.info_gain = info_gain
        self.value = value


class DecisionTreeClassifier:
    def __init__(self, criterion="entropy", min_samples_split=2, max_depth=5):
        self.root = None
        self.criterion = criterion
        self.min_samples_split = int(min_samples_split)
        self.max_depth = int(max_depth)

    # Public API
    def fit(self, X, y):
        ds = np.concatenate((X, y), axis=1)
        self.root = self._build(ds, curr_depth=0)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def print_tree(self):
        self._print(self.root)

    # Internal methods
    def _build(self, dataset, curr_depth=0):
        X, Y = dataset[:, :-1], dataset[:, -1]
        n, d = X.shape

        if (n >= self.min_samples_split) and (curr_depth < self.max_depth):
            best = self._best_split(dataset, d)
            if best and best["info_gain"] > 0:
                left = self._build(best["dataset_left"], curr_depth + 1)
                right = self._build(best["dataset_right"], curr_depth + 1)
                return Node(best["feature_index"], best["threshold"], left, right, best["info_gain"])

        return Node(value=self._leaf_value(Y))

    def _best_split(self, dataset, n_features):
        best = None
        max_gain = -np.inf
        parent_y = dataset[:, -1]
        for j in range(n_features):
            vals = dataset[:, j]
            thresholds = np.unique(vals)
            for t in thresholds:
                left_mask = vals <= t
                right_mask = ~left_mask
                if not left_mask.any() or not right_mask.any():
                    continue
                left_y = dataset[left_mask][:, -1]
                right_y = dataset[right_mask][:, -1]
                gain = self._info_gain(parent_y, left_y, right_y)
                if gain > max_gain:
                    max_gain = gain
                    best = {
                        "feature_index": j,
                        "threshold": float(t),
                        "dataset_left": dataset[left_mask],
                        "dataset_right": dataset[right_mask],
                        "info_gain": float(gain),
                    }
        return best

    def _info_gain(self, parent, l_child, r_child):
        w_l = len(l_child) / len(parent)
        w_r = 1.0 - w_l
        if self.criterion == "gini":
            I_p = self._gini(parent)
            I_c = w_l * self._gini(l_child) + w_r * self._gini(r_child)
        else:
            I_p = self._entropy(parent)
            I_c = w_l * self._entropy(l_child) + w_r * self._entropy(r_child)
        return I_p - I_c

    @staticmethod
    def _entropy(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))

    @staticmethod
    def _gini(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return float(1.0 - np.sum(p ** 2))

    @staticmethod
    def _leaf_value(Y):
        vals, cnts = np.unique(Y, return_counts=True)
        return vals[np.argmax(cnts)]

    def _print(self, node, indent=""):
        if node is None:
            print(indent + "∅")
            return
        if node.value is not None:
            print(indent + f"Leaf: class={node.value}")
        else:
            print(indent + f"[X[{node.feature_index}] <= {node.threshold}] (gain={node.info_gain:.4f})")
            print(indent + " ├─ Left:")
            self._print(node.left, indent + " │   ")
            print(indent + " └─ Right:")
            self._print(node.right, indent + "     ")

    def _predict_one(self, x, node):
        """Recursively traverse the tree to predict a single sample"""
        if node.value is not None:
            return node.value
        feature_val = x[node.feature_index]
        if feature_val <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

# ============================
# 3) Train / Evaluate
# ============================
X_train, X_test, y_train, y_test = train_test_split_np(X, y, test_size=0.2, random_state=41)

clf = DecisionTreeClassifier(criterion="entropy", min_samples_split=2, max_depth=5)
clf.fit(X_train, y_train)

print("\n--- Tree Structure ---")
clf.print_tree()
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.3f}")

# Confusion matrix
classes, C = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix (rows=true, cols=pred):")
print("classes:", classes)
print(C)
