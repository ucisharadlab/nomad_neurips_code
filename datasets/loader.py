"""
Unified dataset loader for NOMAD experiments.

Each loader returns: (X_train, y_train, X_val, y_val, X_test, y_test, class_names)

Usage:
    from datasets.loader import load_dataset
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset("banking77")
"""

import os
import numpy as np
from pathlib import Path

RANDOM_SEED = 42
DATA_DIR = Path(__file__).parent / "data"


def _hf_load_dataset():
    """Load HuggingFace datasets.load_dataset, bypassing local package shadowing."""
    import sys
    # Save and remove any currently loaded `datasets` module (our local one)
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "datasets" or k.startswith("datasets.")}
    saved_path = sys.path[:]
    # Remove the code dir from sys.path so `import datasets` finds HF
    sys.path = [p for p in sys.path if p and not p.rstrip("/").endswith("nomad_neurips/code")]
    try:
        import datasets as _hf  # noqa
        return _hf.load_dataset
    finally:
        sys.path = saved_path
        # Restore local datasets module so future imports work
        for k, v in saved.items():
            sys.modules[k] = v

# Cache for vision dataset objects (keyed by name). Model wrappers use
# get_vision_dataset() to retrieve the actual dataset for image loading.
_VISION_DATASETS = {}


def get_vision_dataset(name: str):
    """Return a cached vision dataset object for use by model wrappers.

    Args:
        name: One of "imagenet", "food101", "cub200".

    Returns:
        The underlying dataset object (torchvision Dataset or HF Dataset).
    """
    if name not in _VISION_DATASETS:
        raise KeyError(
            f"Vision dataset '{name}' not loaded yet. "
            f"Call load_dataset('{name}') first. Available: {sorted(_VISION_DATASETS.keys())}"
        )
    return _VISION_DATASETS[name]


def _split_train_val(X, y, val_fraction=0.1, seed=RANDOM_SEED):
    """Split arrays into train and validation sets."""
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=val_fraction, random_state=seed, stratify=y)


# ---------------------------------------------------------------------------
# Text datasets (HuggingFace)
# ---------------------------------------------------------------------------

def load_banking77():
    hf_load = _hf_load_dataset()
    ds = hf_load("mteb/banking77")
    train_ds = ds["train"]
    test_ds = ds["test"]

    X_all = np.array(train_ds["text"])
    y_all = np.array(train_ds["label"])
    X_test = np.array(test_ds["text"])
    y_test = np.array(test_ds["label"])

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    # Build class names from label_text if available
    if "label_text" in train_ds.features:
        label_to_name = {}
        for lbl, name in zip(train_ds["label"], train_ds["label_text"]):
            label_to_name[int(lbl)] = name
        class_names = [label_to_name[i] for i in sorted(label_to_name)]
    else:
        class_names = [str(i) for i in range(int(y_all.max()) + 1)]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_clinc150():
    hf_load = _hf_load_dataset()
    ds = hf_load("clinc_oos", "plus")
    train_ds = ds["train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]

    X_train = np.array(train_ds["text"])
    y_train = np.array(train_ds["intent"])
    X_val = np.array(val_ds["text"])
    y_val = np.array(val_ds["intent"])
    X_test = np.array(test_ds["text"])
    y_test = np.array(test_ds["intent"])

    class_names = train_ds.features["intent"].names
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_ag_news():
    hf_load = _hf_load_dataset()
    ds = hf_load("ag_news")
    train_ds = ds["train"]
    test_ds = ds["test"]

    X_all = np.array(train_ds["text"])
    y_all = np.array(train_ds["label"])
    X_test = np.array(test_ds["text"])
    y_test = np.array(test_ds["label"])

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    class_names = ["World", "Sports", "Business", "Sci/Tech"]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_ag_news_bert():
    """Same data as AG News but explicitly for BERT-based models (raw text)."""
    return load_ag_news()


def load_headlines():
    hf_load = _hf_load_dataset()
    ds = hf_load("financial_phrasebank", "sentences_allagree")
    data = ds["train"]  # only split available

    X_all = np.array(data["sentence"])
    y_all = np.array(data["label"])

    # 80/10/10 split
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_all, y_all, test_size=0.2, random_state=RANDOM_SEED, stratify=y_all
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )

    class_names = ["negative", "neutral", "positive"]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_mmlu():
    hf_load = _hf_load_dataset()
    ds = hf_load("cais/mmlu", "all")
    train_ds = ds["auxiliary_train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]

    def _format_examples(split):
        texts = []
        for row in split:
            q = row["question"]
            c = row["choices"]
            texts.append(f"{q}\nA) {c[0]}\nB) {c[1]}\nC) {c[2]}\nD) {c[3]}")
        return texts

    X_train = np.array(_format_examples(train_ds))
    y_train = np.array(train_ds["answer"])
    X_val = np.array(_format_examples(val_ds))
    y_val = np.array(val_ds["answer"])
    X_test = np.array(_format_examples(test_ds))
    y_test = np.array(test_ds["answer"])

    class_names = ["A", "B", "C", "D"]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_dbpedia14():
    hf_load = _hf_load_dataset()
    ds = hf_load("fancyzhx/dbpedia_14")
    train_ds = ds["train"]
    test_ds = ds["test"]

    X_all = np.array(train_ds["content"])
    y_all = np.array(train_ds["label"])
    X_test = np.array(test_ds["content"])
    y_test = np.array(test_ds["label"])

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    class_names = [
        "Company", "EducationalInstitution", "Artist", "Athlete",
        "OfficeHolder", "MeanOfTransportation", "Building", "NaturalPlace",
        "Village", "Animal", "Plant", "Album", "Film", "WrittenWork",
    ]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


# ---------------------------------------------------------------------------
# Image datasets
# ---------------------------------------------------------------------------

def load_cifar100():
    from torchvision.datasets import CIFAR100

    data_dir = str(DATA_DIR / "cifar100")
    train_ds = CIFAR100(root=data_dir, train=True, download=True)
    test_ds = CIFAR100(root=data_dir, train=False, download=True)

    # Flatten images to (N, 3072) numpy arrays
    X_all = np.array(train_ds.data).reshape(len(train_ds.data), -1).astype(np.float32) / 255.0
    y_all = np.array(train_ds.targets)
    X_test = np.array(test_ds.data).reshape(len(test_ds.data), -1).astype(np.float32) / 255.0
    y_test = np.array(test_ds.targets)

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    class_names = train_ds.classes
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_imagenet():
    """Load ImageNet-1K (ILSVRC2012).

    ImageNet requires manual download. Returns integer indices as X; the
    actual dataset objects are cached in _VISION_DATASETS["imagenet"] so model
    wrappers can load images on the fly via get_vision_dataset("imagenet").
    """
    from torchvision.datasets import ImageNet

    imagenet_dir = DATA_DIR / "imagenet"
    if not imagenet_dir.exists() or not (imagenet_dir / "train").exists():
        raise FileNotFoundError(
            f"ImageNet data not found at {imagenet_dir}. "
            "Download ILSVRC2012 (train + val) from https://image-net.org/ "
            "and extract into that directory with 'train/' and 'val/' subdirectories."
        )

    train_ds = ImageNet(root=str(imagenet_dir), split="train")
    val_ds = ImageNet(root=str(imagenet_dir), split="val")

    # Cache dataset objects for image access by model wrappers
    _VISION_DATASETS["imagenet"] = {"train": train_ds, "val": val_ds}

    # X = integer indices into the dataset, y = class labels
    y_train_all = np.array([label for _, label in train_ds.imgs])
    y_val_all = np.array([label for _, label in val_ds.imgs])

    X_train_all = np.arange(len(train_ds))
    X_val_all = np.arange(len(val_ds))

    # Split original train into train/val; use original val as test
    X_train, X_val, y_train, y_val = _split_train_val(X_train_all, y_train_all)
    X_test = X_val_all
    y_test = y_val_all

    class_names = [cls[0] for cls in train_ds.classes]  # Each entry is (name, wnid)
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_food101():
    """Load Food-101 (101 food categories).

    Returns integer indices as X; the actual dataset objects are cached in
    _VISION_DATASETS["food101"] for image loading by model wrappers.
    """
    from torchvision.datasets import Food101

    data_dir = str(DATA_DIR / "food101")
    train_ds = Food101(root=data_dir, split="train", download=True)
    test_ds = Food101(root=data_dir, split="test", download=True)

    _VISION_DATASETS["food101"] = {"train": train_ds, "test": test_ds}

    y_all = np.array(train_ds._labels)
    X_all = np.arange(len(train_ds))

    y_test = np.array(test_ds._labels)
    X_test = np.arange(len(test_ds))

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    class_names = train_ds.classes
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_cub200():
    """Load CUB-200-2011 (200 bird species) via HuggingFace datasets.

    Returns integer indices as X; the actual dataset objects are cached in
    _VISION_DATASETS["cub200"] for image loading by model wrappers.
    """
    hf_load = _hf_load_dataset()

    try:
        ds = hf_load("Donghyun99/CUB-200-2011")
    except Exception as e:
        raise FileNotFoundError(
            "CUB-200-2011 dataset could not be loaded from HuggingFace. "
            "Install the datasets library (`pip install datasets`) and ensure "
            "you have internet access. Tried: load_dataset('Donghyun99/CUB-200-2011'). "
            f"Original error: {e}"
        ) from e

    train_ds = ds["train"]
    test_ds = ds["test"]

    _VISION_DATASETS["cub200"] = {"train": train_ds, "test": test_ds}

    y_all = np.array(train_ds["label"])
    X_all = np.arange(len(train_ds))

    y_test = np.array(test_ds["label"])
    X_test = np.arange(len(test_ds))

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    class_names = train_ds.features["label"].names
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


# ---------------------------------------------------------------------------
# Tabular datasets
# ---------------------------------------------------------------------------

_NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

_NSL_KDD_ATTACK_MAP = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "processtable": "DoS",
    "udpstorm": "DoS", "apache2": "DoS", "worm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "xterm": "U2R", "ps": "U2R", "sqlattack": "U2R",
}


def load_nsl_kdd():
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    data_dir = DATA_DIR / "nsl_kdd"
    train_path = data_dir / "KDDTrain+.txt"
    test_path = data_dir / "KDDTest+.txt"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"NSL-KDD data not found at {data_dir}. "
            "Download KDDTrain+.txt and KDDTest+.txt from "
            "https://www.unb.ca/cic/datasets/nsl.html and place them there."
        )

    train_df = pd.read_csv(train_path, header=None, names=_NSL_KDD_COLUMNS)
    test_df = pd.read_csv(test_path, header=None, names=_NSL_KDD_COLUMNS)

    # Map attack names to 5 classes
    class_names = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    for df in [train_df, test_df]:
        df["label"] = df["label"].str.strip().str.lower().map(_NSL_KDD_ATTACK_MAP)
        df.dropna(subset=["label"], inplace=True)
        df["label"] = df["label"].map(class_to_idx)

    train_df.drop(columns=["difficulty"], inplace=True)
    test_df.drop(columns=["difficulty"], inplace=True)

    # Encode categorical columns
    cat_cols = ["protocol_type", "service", "flag"]
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]])
        le.fit(combined)
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        le_dict[col] = le

    feature_cols = [c for c in train_df.columns if c != "label"]
    X_all = train_df[feature_cols].values.astype(np.float32)
    y_all = train_df["label"].values.astype(np.int64)
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["label"].values.astype(np.int64)

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_unsw_nb15():
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    data_dir = DATA_DIR / "unsw_nb15"
    train_path = data_dir / "UNSW_NB15_training-set.csv"
    test_path = data_dir / "UNSW_NB15_testing-set.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"UNSW-NB15 data not found at {data_dir}. "
            "Download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv "
            "from https://research.unsw.edu.au/projects/unsw-nb15-dataset and place them there."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Use 'attack_cat' as label column (10 classes including Normal)
    label_col = "attack_cat"
    if "id" in train_df.columns:
        train_df.drop(columns=["id"], inplace=True)
        test_df.drop(columns=["id"], inplace=True)
    if "label" in train_df.columns:
        train_df.drop(columns=["label"], inplace=True)
        test_df.drop(columns=["label"], inplace=True)

    # Clean label column
    for df in [train_df, test_df]:
        df[label_col] = df[label_col].str.strip()

    le_label = LabelEncoder()
    combined_labels = pd.concat([train_df[label_col], test_df[label_col]])
    le_label.fit(combined_labels)
    class_names = list(le_label.classes_)

    train_df[label_col] = le_label.transform(train_df[label_col])
    test_df[label_col] = le_label.transform(test_df[label_col])

    # Encode categorical features
    feature_cols = [c for c in train_df.columns if c != label_col]
    cat_cols = train_df[feature_cols].select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]]).astype(str)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))

    X_all = train_df[feature_cols].values.astype(np.float32)
    y_all = train_df[label_col].values.astype(np.int64)
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df[label_col].values.astype(np.int64)

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_uci_har():
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    data_dir = DATA_DIR / "uci_har"
    train_X_path = data_dir / "train" / "X_train.txt"
    train_y_path = data_dir / "train" / "y_train.txt"
    test_X_path = data_dir / "test" / "X_test.txt"
    test_y_path = data_dir / "test" / "y_test.txt"

    if not train_X_path.exists():
        raise FileNotFoundError(
            f"UCI HAR data not found at {data_dir}. "
            "Download from https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones "
            "and extract into {data_dir}/ preserving the train/ and test/ subdirectories."
        )

    X_all = pd.read_csv(train_X_path, sep=r"\s+", header=None).values.astype(np.float32)
    y_all = pd.read_csv(train_y_path, sep=r"\s+", header=None).values.ravel() - 1  # 1-indexed to 0-indexed
    X_test = pd.read_csv(test_X_path, sep=r"\s+", header=None).values.astype(np.float32)
    y_test = pd.read_csv(test_y_path, sep=r"\s+", header=None).values.ravel() - 1

    X_train, X_val, y_train, y_val = _split_train_val(X_all, y_all)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    class_names = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def load_pendigits():
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import StandardScaler
    data = fetch_openml("pendigits", version=1, as_frame=False, parser="auto")
    X, y = data.data, data.target.astype(int)
    class_names = [str(i) for i in range(10)]
    X_train_full, X_test, y_train_full, y_test = _split_train_val(X, y, val_fraction=0.2)
    X_train, X_val, y_train, y_val = _split_train_val(X_train_full, y_train_full, val_fraction=0.125)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_letter():
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import StandardScaler
    data = fetch_openml("letter", version=1, as_frame=False, parser="auto")
    X = data.data
    # Targets are letters A-Z, convert to 0-25
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(data.target)
    class_names = list(le.classes_)
    X_train_full, X_test, y_train_full, y_test = _split_train_val(X, y, val_fraction=0.2)
    X_train, X_val, y_train, y_val = _split_train_val(X_train_full, y_train_full, val_fraction=0.125)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def load_satimage():
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import StandardScaler
    data = fetch_openml("satimage", version=1, as_frame=False, parser="auto")
    X = data.data
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(data.target)
    class_names = [f"class_{c}" for c in le.classes_]
    X_train_full, X_test, y_train_full, y_test = _split_train_val(X, y, val_fraction=0.2)
    X_train, X_val, y_train, y_val = _split_train_val(X_train_full, y_train_full, val_fraction=0.125)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


_LOADERS = {
    "banking77": load_banking77,
    "clinc150": load_clinc150,
    "ag_news": load_ag_news,
    "ag_news_bert": load_ag_news_bert,
    "headlines": load_headlines,
    "mmlu": load_mmlu,
    "dbpedia14": load_dbpedia14,
    "cifar100": load_cifar100,
    "imagenet": load_imagenet,
    "food101": load_food101,
    "cub200": load_cub200,
    "nsl_kdd": load_nsl_kdd,
    "unsw_nb15": load_unsw_nb15,
    "uci_har": load_uci_har,
    "pendigits": load_pendigits,
    "letter": load_letter,
    "satimage": load_satimage,
}


def load_dataset(name: str):
    """Load a dataset by name.

    Args:
        name: One of banking77, clinc150, ag_news, ag_news_bert, headlines,
              mmlu, dbpedia14, cifar100, imagenet, food101, cub200,
              nsl_kdd, unsw_nb15, uci_har.

    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test, class_names)
    """
    name = name.lower().strip()
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {sorted(_LOADERS.keys())}")
    return _LOADERS[name]()
