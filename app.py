"""
Case Study No. 112 - Ensemble Model Selector for Any Uploaded CSV
Module VIII: Dimensionality Reduction & Ensembles (CO5)

Upload a CSV with a category target, pick the target and an ensemble model,
and see accuracy, confusion matrix and feature importance.

Run with:  streamlit run app.py
"""

import csv
import hashlib
import io
import re

import matplotlib

matplotlib.use("Agg")  # draw charts without opening a desktop window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
TEST_SIZE = 0.20       # 80:20 train-test split
MIN_ROWS = 20          # fewest rows (with a target value) we will train on
MAX_CLASSES = 20       # more distinct values than this is not treated as a category
MAX_CATEGORIES = 30    # most one-hot columns created from one text column
PERMUTATION_ROWS = 1000      # most test rows used for permutation importance
PERMUTATION_COLUMNS = 50     # skip the optional cross-check above this many columns
# Text that means "no value". "None" is deliberately absent: it is often a real class.
MISSING_MARKERS = ["", "NA", "N/A", "n/a", "#N/A", "NaN", "nan", "NULL", "null", "?"]
TARGET_NAMES = ["left", "attrition", "churn", "target", "class", "label",
                "outcome", "species", "survived", "diagnosis", "y"]

MODEL_INFO = {
    "Random Forest": "Many deep trees, each trained on a random sample of rows and "
                     "choosing from a random subset of features at every split. "
                     "The trees vote.",
    "Bagging": "Many decision trees, each trained on a random sample of rows "
               "(with replacement). All features are available at every split. "
               "The trees vote.",
    "AdaBoost": "Very small trees (stumps) trained one after another. Each new stump "
                "pays more attention to the rows the earlier ones got wrong.",
    "Gradient Boosting": "Shallow trees trained one after another. Each new tree "
                         "corrects the remaining error of the trees before it.",
}
MODEL_NAMES = list(MODEL_INFO)


# ---------------------------------------------------------------------------
# 1. Reading the CSV
# ---------------------------------------------------------------------------
def unify_line_endings(text):
    """Windows and old Mac line endings become plain newlines."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def decode_text(raw):
    """Turn the uploaded bytes into text, rejecting binary files."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return unify_line_endings(raw.decode("utf-16"))
        except UnicodeDecodeError as error:
            raise ValueError("The file's text encoding could not be read.") from error

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # common Excel encoding

    control_chars = sum(ch < " " and ch not in "\t\r\n" for ch in text[:5000])
    if raw.startswith((b"PK\x03\x04", b"%PDF")) or b"\x00" in raw or control_chars > 5:
        raise ValueError(
            "This is not a CSV text file (it looks like Excel, PDF, an image or "
            "other binary data). In Excel, use 'Save As' and choose CSV."
        )
    return unify_line_endings(text)


def detect_delimiter(text):
    """Choose the delimiter that splits the header AND the rows the same way."""
    sample = [line for line in text.splitlines() if line.strip()][:50]

    def score(delimiter):
        widths = [len(row) for row in csv.reader(sample, delimiter=delimiter)]
        if not widths or widths[0] < 2:
            return (0.0, 0)
        return (sum(w == widths[0] for w in widths) / len(widths), widths[0])

    return max(",;\t|", key=score)


def clean_text_column(series):
    """Strip spaces, blank out missing markers and restore number columns."""
    def clean(value):
        if isinstance(value, str):
            value = value.strip()
            if value in MISSING_MARKERS:
                return np.nan
        return value

    series = series.map(clean)
    present = series.dropna()
    if present.empty or any(isinstance(v, (bool, np.bool_)) for v in present):
        return series
    # "None" means missing in a number column, but is a real category in a text one.
    is_none = series.astype(str).str.lower() == "none"
    others = series[~is_none].dropna()
    if len(others) and pd.to_numeric(others, errors="coerce").notna().all():
        try:
            return pd.to_numeric(series.mask(is_none))
        except (ValueError, OverflowError):
            pass  # too long for a 64-bit number (older pandas): keep it as text
    return series


def long_numbers_as_text(series):
    """Whole numbers too long for 64 bits (account or ID numbers) become text."""
    limit = 2 ** 63
    if series.dtype == object and any(
            isinstance(v, int) and not -limit <= v < limit for v in series):
        return series.map(str, na_action="ignore")
    return series


def load_csv(raw):
    """Read CSV bytes into a clean DataFrame. Raises ValueError with a clear message."""
    if not raw or not raw.strip():
        raise ValueError("The file is empty. Upload a CSV with a header row and data rows.")

    text = decode_text(raw)
    if not text.strip():
        raise ValueError("The file is empty. Upload a CSV with a header row and data rows.")

    try:
        delimiter = detect_delimiter(text)
        rows = (row for row in csv.reader(io.StringIO(text), delimiter=delimiter)
                if any(cell.strip() for cell in row))

        # A row with more values than the header would silently shift the columns.
        width = len(next(rows, []))
        number = 0
        for number, row in enumerate(rows, start=1):
            while len(row) > width and not row[-1].strip():
                row.pop()
            if len(row) > width:
                raise ValueError(
                    f"Badly formed CSV: data row {number} has {len(row)} values but "
                    f"the header has only {width} columns."
                )
        if number == 0:
            raise ValueError("The file has a header row but no data rows.")

        df = pd.read_csv(
            io.StringIO(text), sep=delimiter, index_col=False,
            skipinitialspace=True, keep_default_na=False,
            na_values=MISSING_MARKERS, low_memory=False,
        )
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"This file could not be read as a CSV: {error}") from error

    # Tidy column names and make sure they stay unique.
    names = []
    for column in df.columns:
        base = str(column).strip() or "unnamed"
        name, counter = base, 1
        while name in names:
            name, counter = f"{base}.{counter}", counter + 1
        names.append(name)
    df.columns = names

    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = long_numbers_as_text(clean_text_column(df[column]))

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("The file has a header row but no data rows.")
    return df


# ---------------------------------------------------------------------------
# 2. Understanding the columns
# ---------------------------------------------------------------------------
def is_numeric_column(series):
    """Numbers are numerical; text and True/False columns are categorical."""
    return (pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series))


def column_summary(df):
    """One row per column: type, how it will be treated, missing and unique counts."""
    return pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(df[c].dtype) for c in df.columns],
        "Detected as": ["Numerical" if is_numeric_column(df[c]) else "Categorical"
                        for c in df.columns],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique()) for c in df.columns],
    })


def find_column(columns, name):
    """Find a column by name, ignoring case and surrounding spaces."""
    name = name.strip()
    if name in columns:
        return name
    return next((c for c in columns if c.lower() == name.lower()), None)


def guess_target(columns):
    """Return a column with a typical target name, or None."""
    for wanted in TARGET_NAMES:
        match = find_column(columns, wanted)
        if match is not None:
            return match
    return None


def suggest_ignored_columns(df, target):
    """Columns that should not be used as features by default, with the reason."""
    ignored = {}
    for column in df.columns:
        if column == target:
            continue
        present = df[column].dropna()
        unique = present.nunique()
        id_name = re.search(r"(?i:^id$|^index$|^unnamed|[_\s-]id$)|[a-z]I[dD]$|ID$", column)
        if present.empty:
            ignored[column] = "completely empty"
        elif unique == 1:
            ignored[column] = "only one value"
        elif id_name and unique == len(present):
            ignored[column] = "looks like an ID"
        elif (not is_numeric_column(df[column]) and unique > 20
              and unique > 0.9 * len(present)):
            ignored[column] = "almost every row is different (name, ID or free text)"
    return ignored


def check_target(series, name):
    """Return a message explaining why the target is unsuitable, or None if it is fine."""
    present = series.dropna()
    unique = present.nunique()
    if present.empty:
        return f"Target column '{name}' is completely empty."
    if unique < 2:
        return (f"Target column '{name}' contains only one class "
                f"('{present.iloc[0]}'). A classifier needs at least two.")
    if len(present) < MIN_ROWS:
        return (f"Not enough data: only {len(present)} rows have a value in '{name}'. "
                f"At least {MIN_ROWS} are needed.")
    if is_numeric_column(present) and unique > 10 and (present % 1 != 0).any():
        return (f"Target column '{name}' looks like a continuous number ({unique} "
                "different decimal values). That is a regression problem; choose a "
                "category column.")
    if unique > MAX_CLASSES:
        return (f"Target column '{name}' has too many unique values ({unique}; the "
                f"limit is {MAX_CLASSES}). It looks like a number, ID or free text, "
                "not a category.")
    if unique > len(present) / 2:
        return (f"Target column '{name}' has {unique} classes in only {len(present)} "
                "rows, so there are too few examples of each class.")
    return None


# ---------------------------------------------------------------------------
# 3. Preparing the data
# ---------------------------------------------------------------------------
def to_labels(series):
    """Convert target values to text labels (1.0 becomes '1')."""
    if is_numeric_column(series) and (series % 1 == 0).all():
        series = series.astype("int64")
    return series.astype(str)


def sort_labels(labels):
    """Sort numerically when every label is a number, otherwise alphabetically."""
    try:
        return sorted(labels, key=float)
    except ValueError:
        return sorted(labels)


def prepare_data(df, target, features):
    """
    Build X and y. Only row-by-row operations happen here; anything that must be
    *learned* from the data (median, categories) is done later on training rows only.
    """
    notes = []
    data = df[df[target].notna()]
    if len(data) < len(df):
        notes.append(f"{len(df) - len(data)} row(s) with no target value were removed.")

    y = to_labels(data[target]).to_numpy(dtype=object)
    classes = set(y)
    if len({label.casefold() for label in classes}) < len(classes):
        notes.append("Some class labels differ only by capital letters (such as 'Yes' "
                     "and 'yes') and are treated as different classes. Correct the file "
                     "if they mean the same thing.")
    X = data[features].copy()
    numeric, categorical = [], []

    for column in features:
        series = X[column]
        if series.isna().all():
            notes.append(f"'{column}' is completely empty and was not used.")
            X = X.drop(columns=column)
            continue
        if not is_numeric_column(series) and not pd.api.types.is_bool_dtype(series):
            # A number column with a few typing mistakes ("abc" in Age).
            converted = pd.to_numeric(series, errors="coerce")
            present, valid = series.notna().sum(), converted.notna().sum()
            if valid >= 10 and 0 <= present - valid <= 0.05 * present:
                if present > valid:
                    notes.append(f"'{column}': {present - valid} non-numeric value(s) "
                                 "treated as missing.")
                series = converted
        if is_numeric_column(series):
            values = series.astype("float64")
            X[column] = values.where(values.abs() < 1e30)  # infinity -> missing
            numeric.append(column)
        else:
            X[column] = series.astype(object).map(str, na_action="ignore")
            categorical.append(column)

    if not numeric and not categorical:
        raise ValueError("None of the selected feature columns contains any data.")
    return X, y, numeric, categorical, notes


def one_hot_preview(X_train, numeric, categorical):
    """Show what filling and one-hot encoding do to the first five training rows."""
    preview = X_train.head().copy()
    for column in numeric:
        preview[column] = preview[column].fillna(X_train[column].median())
    for column in categorical:
        preview[column] = preview[column].fillna("Missing")
    encoded = pd.get_dummies(preview, columns=categorical, dtype=int, prefix_sep=" = ")
    names = []
    for name in encoded.columns:  # a table cannot show two columns with one name
        while name in names:
            name += " (2)"
        names.append(name)
    encoded.columns = names
    return encoded


def split_data(X, y):
    """80:20 split, stratified when every class has enough rows."""
    _, counts = np.unique(y, return_counts=True)
    n_test = int(np.ceil(TEST_SIZE * len(y)))
    stratified = bool(counts.min() >= 2 and n_test >= len(counts)
                      and len(y) - n_test >= len(counts))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y if stratified else None,
    )
    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "After the 80:20 split the training rows contain only one class. "
            "Add more examples of the rare class."
        )
    return X_train, X_test, y_train, y_test, stratified


def build_preprocessor(numeric, categorical):
    """Median for missing numbers; 'Missing' + one-hot encoding for text."""
    text_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 max_categories=MAX_CATEGORIES)),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("cat", text_steps, categorical),
    ])


# ---------------------------------------------------------------------------
# 4. Models, evaluation and feature importance
# ---------------------------------------------------------------------------
def make_model(name):
    """Create one of the four ensemble classifiers."""
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    if name == "Bagging":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            n_estimators=100, random_state=RANDOM_STATE,
        )
    if name == "AdaBoost":
        return AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE)
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}")


def column_owners(preprocessor, numeric, categorical):
    """For every encoded column, the name of the original column it came from."""
    owners = list(numeric)
    if categorical:
        encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        for index, column in enumerate(categorical):
            size = len(encoder.categories_[index])
            infrequent = encoder.infrequent_categories_[index]
            if infrequent is not None:  # rare categories share one column
                size = size - len(infrequent) + 1
            owners += [column] * size
    return owners


def native_importance(pipeline, numeric, categorical):
    """Built-in importance of the model, or (None, None) if it has none (Bagging)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None, None
    preprocessor = pipeline.named_steps["prep"]
    names = [re.sub(r"^(num|cat)__", "", n)
             for n in preprocessor.get_feature_names_out()]
    encoded = pd.DataFrame({
        "Encoded column": names,
        "Original column": column_owners(preprocessor, numeric, categorical),
        "Importance": model.feature_importances_,
    })
    # Add the one-hot columns back together so 'Department' is one bar.
    grouped = (encoded.groupby("Original column", sort=False)["Importance"].sum()
               .sort_values(ascending=False).reset_index()
               .rename(columns={"Original column": "Feature"}))
    return grouped, encoded.sort_values("Importance", ascending=False)


def permutation_table(pipeline, X_test, y_test):
    """How much macro F1 drops when one original column is shuffled."""
    if len(X_test) > PERMUTATION_ROWS:  # keep large files responsive
        rows = np.random.RandomState(RANDOM_STATE).choice(
            len(X_test), PERMUTATION_ROWS, replace=False)
        X_test, y_test = X_test.iloc[rows], y_test[rows]
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="f1_macro", random_state=RANDOM_STATE,
        n_repeats=10 if X_test.shape[1] <= 30 else 3,
    )
    return pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean,
        "Std. dev.": result.importances_std,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)


def train_and_evaluate(name, split, numeric, categorical, balance=False,
                       with_importance=True):
    """Fit preprocessing + model on training rows and score on the test rows."""
    X_train, X_test, y_train, y_test = split
    pipeline = Pipeline([
        ("prep", build_preprocessor(numeric, categorical)),
        ("model", make_model(name)),
    ])
    fit_options = {}
    if balance:  # weights are computed from the training labels only
        fit_options["model__sample_weight"] = compute_sample_weight("balanced", y_train)
    pipeline.fit(X_train, y_train, **fit_options)
    predicted = pipeline.predict(X_test)

    # Classes that appear in the test rows or in the predictions.
    scored = sort_labels(set(y_test) | set(predicted))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, labels=scored, average="macro", zero_division=0)
    per_class = precision_recall_fscore_support(
        y_test, predicted, labels=scored, average=None, zero_division=0)
    weighted = precision_recall_fscore_support(
        y_test, predicted, labels=scored, average="weighted", zero_division=0)

    report = pd.DataFrame({
        "Class": scored, "Precision": per_class[0], "Recall": per_class[1],
        "F1-score": per_class[2], "Support": per_class[3].astype(int),
    })
    report.loc[len(report)] = ["macro average", precision, recall, f1, len(y_test)]
    report.loc[len(report)] = ["weighted average", *weighted[:3], len(y_test)]

    labels = sort_labels(set(y_train) | set(y_test))
    majority = pd.Series(y_train).mode().iloc[0]
    guesses = np.full(len(y_test), majority, dtype=object)
    baseline_f1 = precision_recall_fscore_support(
        y_test, guesses, average="macro", zero_division=0)[2]
    result = {
        "model": name,
        "pipeline": pipeline,
        "predicted": predicted,
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "train_accuracy": accuracy_score(y_train, pipeline.predict(X_train)),
        "majority": majority,
        "baseline": float(np.mean(y_test == majority)),
        "baseline_f1": baseline_f1,
        "labels": labels,
        "matrix": confusion_matrix(y_test, predicted, labels=labels),
        "report": report,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "balanced": balance,
    }
    if with_importance:
        result["native"], result["encoded"] = native_importance(
            pipeline, numeric, categorical)
        needed = result["native"] is None  # Bagging relies on it
        result["permutation"] = (
            permutation_table(pipeline, X_test, y_test)
            if needed or X_test.shape[1] <= PERMUTATION_COLUMNS else None)
    return result


# ---------------------------------------------------------------------------
# 5. Charts and text
# ---------------------------------------------------------------------------
def md(text):
    """Show user data literally inside Streamlit markdown."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", str(text))


def chart_label(text, limit=28):
    """Shorten long labels and stop '$' being read as a maths formula."""
    text = str(text)
    text = text if len(text) <= limit else text[: limit - 3] + "..."
    return text.replace("$", r"\$")


def plot_confusion_matrix(matrix, labels, title):
    size = max(4.0, 0.55 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(size + 0.8, size))
    ticks = [chart_label(label, 18) for label in labels]
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=ticks, yticklabels=ticks, linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45 if len(labels) > 4 else 0)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def plot_importance(table, title, xlabel):
    top = table.head(15).iloc[::-1]
    positions = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.4 * len(top) + 1.2)))
    ax.barh(positions, top["Importance"], color="#2a6fbb")
    ax.set_yticks(positions, [chart_label(name) for name in top["Feature"]])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_comparison(table):
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    positions = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for index, metric in enumerate(metrics):
        ax.bar(positions + (index - 1.5) * 0.2, table[metric], width=0.2, label=metric)
    ax.set_xticks(positions, table["Model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (precision, recall, F1 are macro averages)")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout()
    return fig


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


def number_text(value):
    return f"{value:,.2f}" if abs(value) >= 1 else f"{value:.3g}"


def eda_observations(X, y, numeric, categorical, target):
    """Short factual statements about the data, worked out from the file itself."""
    counts = pd.Series(y).value_counts()
    common, rare = counts.index[0], counts.index[-1]
    lines = [f"The most common value of {target} is '{common}': {counts.iloc[0]} of "
             f"{len(y)} rows ({counts.iloc[0] / len(y):.1%})."]

    missing = X.isna().sum()
    if missing.sum():
        lines.append(f"The features have {int(missing.sum())} missing values; "
                     f"'{missing.idxmax()}' has the most ({int(missing.max())}).")
    else:
        lines.append("The selected features have no missing values.")

    if len(counts) != 2:  # the comparisons below are only clear with two classes
        return lines
    is_rare = np.asarray(y == rare, dtype=bool)

    gaps = []
    for column in numeric:
        spread = X[column].std()
        first, second = X[column][is_rare].mean(), X[column][~is_rare].mean()
        if spread > 0 and np.isfinite(first) and np.isfinite(second):
            gaps.append((abs(first - second) / spread, column, first, second))
    for size, column, first, second in sorted(gaps, key=lambda g: -g[0])[:2]:
        if size >= 0.2:  # smaller gaps are not worth pointing out
            direction = "higher" if first > second else "lower"
            lines.append(f"Average {column} is {direction} when {target} = '{rare}' "
                         f"({number_text(first)}) than when it is '{common}' "
                         f"({number_text(second)}).")

    best = None
    for column in categorical:
        values = X[column].fillna("Missing").to_numpy()
        groups = pd.Series(is_rare).groupby(values).agg(["mean", "size"])
        groups = groups[groups["size"] >= 20]  # tiny groups give unreliable shares
        if len(groups) >= 2:
            difference = groups["mean"].max() - groups["mean"].min()
            if difference >= 0.05 and (best is None or difference > best[0]):
                best = (difference, column, groups)
    if best:
        _, column, groups = best
        high, low = groups["mean"].idxmax(), groups["mean"].idxmin()
        lines.append(
            f"In {column}, '{high}' has the highest share of {target} = '{rare}' "
            f"({groups.loc[high, 'mean']:.1%} of {int(groups.loc[high, 'size'])} rows) "
            f"and '{low}' the lowest ({groups.loc[low, 'mean']:.1%} of "
            f"{int(groups.loc[low, 'size'])} rows).")
    return lines


def plot_class_balance(y, labels, target):
    counts = pd.Series(y).value_counts().reindex(labels)
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(positions, counts.values, color="#2a6fbb")
    ax.bar_label(bars)
    ax.set_xticks(positions, [chart_label(label, 14) for label in labels],
                  rotation=45 if len(labels) > 4 else 0)
    ax.margins(y=0.12)
    ax.set_ylabel("Rows")
    ax.set_title(chart_label(f"Rows per value of {target}"))
    fig.tight_layout()
    return fig


def plot_numeric_feature(values, y, labels, column):
    """Compare how a number is spread in each class (percent within the class)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    values = values.to_numpy(dtype=float)
    present = values[~np.isnan(values)]
    if len(labels) <= 4:
        whole = bool(np.all(present == np.round(present)))
        discrete = whole and len(np.unique(present)) <= 15
        for_plot = pd.DataFrame({"value": values, "class": y}).dropna()
        sns.histplot(data=for_plot, x="value", hue="class", hue_order=labels,
                     stat="percent", common_norm=False, multiple="dodge",
                     discrete=discrete, shrink=0.85, ax=ax)
        ax.set_ylabel("Percent of that class")
        legend = ax.get_legend()
        if legend:
            legend.set_title("")
            for text in legend.get_texts():
                text.set_text(chart_label(text.get_text(), 18))
        ax.set_xlabel(chart_label(column))
    else:  # many classes: one box per class is easier to read
        groups = [values[(y == label) & ~np.isnan(values)] for label in labels]
        ax.boxplot(groups)
        ax.set_xticks(np.arange(1, len(labels) + 1),
                      [chart_label(label, 10) for label in labels], rotation=90)
        ax.set_ylabel(chart_label(column))
    ax.set_title(chart_label(column))
    fig.tight_layout()
    return fig


def plot_categorical_feature(values, y, labels, column, limit=10):
    """For each category, the share of rows in each class (10 largest categories)."""
    table = pd.crosstab(values.fillna("Missing").to_numpy(), y)
    table = table.reindex(columns=labels, fill_value=0)
    totals = table.sum(axis=1).sort_values(ascending=False).head(limit)
    table = table.loc[totals.index[::-1]]
    shares = table.div(table.sum(axis=1), axis=0) * 100
    positions = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(6, max(4, 0.4 * len(table) + 1.5)))
    left = np.zeros(len(table))
    for label in labels:
        ax.barh(positions, shares[label], left=left, label=chart_label(label, 18))
        left += shares[label].to_numpy()
    ax.set_yticks(positions, [f"{chart_label(name, 18)} ({int(totals[name])})"
                              for name in table.index])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percent of rows (row count in brackets)")
    ax.legend(ncols=min(4, len(labels)), loc="upper center",
              bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8)
    ax.set_title(chart_label(column))
    fig.tight_layout()
    return fig


def correlation_table(X, y, numeric, labels, target, limit=12):
    """Correlations of numerical columns; a two-class target joins in as 0/1."""
    columns = [X[c].reset_index(drop=True) for c in numeric[:limit]]
    names = list(numeric[:limit])
    if len(labels) == 2:
        rare = pd.Series(y).value_counts().index[-1]
        columns.append(pd.Series(np.asarray(y == rare, dtype=float)))
        names.append(f"{target} = {rare}")
    if len(columns) < 2:
        return None, names
    table = pd.concat(columns, axis=1, ignore_index=True)
    varying = [i for i in table.columns if table[i].nunique() > 1]
    if len(varying) < 2:
        return None, names
    return table[varying].corr(), [names[i] for i in varying]


def plot_correlation(table, names):
    size = max(4.0, 0.6 * len(names) + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    ticks = [chart_label(name, 16) for name in names]
    sns.heatmap(table, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                xticklabels=ticks, yticklabels=ticks, ax=ax,
                annot_kws={"fontsize": 8})
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    ax.set_title("Correlation (-1 to 1)")
    fig.tight_layout()
    return fig


def show_eda(X, y, numeric, categorical, target):
    """Exploratory Data Analysis. It only describes the data; it trains nothing."""
    labels = sort_labels(set(y))
    st.caption("These charts describe the whole file (rows without a target removed). "
               "The model still learns only from the training rows.")
    st.subheader("Key observations")
    st.markdown("\n".join(
        "- " + md(line)
        for line in eda_observations(X, y, numeric, categorical, target)))
    st.caption("These are patterns in this file, not proof of cause.")

    if numeric:
        st.subheader("Summary of numerical columns")
        summary = X[numeric].describe().T[["count", "mean", "std", "min", "50%", "max"]]
        summary = summary.rename(columns={"count": "Values", "mean": "Mean",
                                          "std": "Std. dev.", "min": "Min",
                                          "50%": "Median", "max": "Max"})
        summary["Missing"] = X[numeric].isna().sum()
        st.dataframe(summary.round(2))

    table, names = correlation_table(X, y, numeric, labels, target)
    left, right = st.columns(2)
    with left:
        show_figure(plot_class_balance(y, labels, target))
    with right:
        if table is not None:
            show_figure(plot_correlation(table, names))
        else:
            st.info("A correlation chart needs at least two numerical values to compare.")

    st.subheader("Each feature compared with the target")
    everything = list(X.columns)
    chosen = st.multiselect("Columns to chart", everything, default=everything[:6])
    grid = st.columns(2)
    for position, column in enumerate(chosen):
        with grid[position % 2]:
            if column in numeric:
                show_figure(plot_numeric_feature(X[column], y, labels, column))
            else:
                show_figure(plot_categorical_feature(X[column], y, labels, column))


def explain_result(result):
    """Plain-language reading of one model's results."""
    matrix, labels = result["matrix"], result["labels"]
    correct, total = int(np.trace(matrix)), result["n_test"]
    gain = result["accuracy"] - result["baseline"]
    if gain > 0:
        verdict = f"the model is **{gain * 100:.1f} points better** than guessing."
    elif result["f1"] > result["baseline_f1"] + 0.05:
        verdict = ("on accuracy the model is **not better than guessing**. It does find "
                   "some of the other classes, which guessing never does, so judge it "
                   "by recall and F1-score.")
    else:
        verdict = "the model is **not better than guessing**. Treat it with caution."
    lines = [
        f"The model classified **{correct} of {total}** test rows correctly "
        f"({result['accuracy']:.1%}).",
        f"Always guessing **{md(result['majority'])}** would score "
        f"{result['baseline']:.1%}, so {verdict}",
    ]
    if len(labels) <= 5:
        for index, label in enumerate(labels):
            actual, predicted = int(matrix[index].sum()), int(matrix[:, index].sum())
            hits = int(matrix[index, index])
            if actual:
                text = (f"Class **{md(label)}**: it found {hits} of the {actual} real "
                        f"cases (recall {hits / actual:.0%})")
                text += (f", and {hits} of its {predicted} predictions were right "
                         f"(precision {hits / predicted:.0%})."
                         if predicted else ", and it never predicted this class.")
                lines.append(text)
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    if mistakes.max() > 0:
        row, col = np.unravel_index(mistakes.argmax(), mistakes.shape)
        lines.append(f"Most common mistake: {mistakes[row, col]} row(s) that were really "
                     f"**{md(labels[row])}** were predicted as **{md(labels[col])}**.")
    if result["train_accuracy"] - result["accuracy"] > 0.10:
        lines.append(f"Training accuracy ({result['train_accuracy']:.1%}) is much higher "
                     "than test accuracy, a sign of **overfitting**.")
    if result["accuracy"] == 1.0:
        lines.append("A perfect score is unusual. Check that no feature column gives "
                     "away the answer (data leakage).")
    return lines


def explain_comparison(table, baseline, baseline_f1, n_test):
    """Say which model looks best, without relying on accuracy alone."""
    best_f1 = table["F1-score"].max()
    leaders = table[table["F1-score"] >= best_f1 - 0.01]
    best = table.sort_values(["F1-score", "Recall", "Accuracy"], ascending=False).iloc[0]
    lines = []
    if len(leaders) > 1:
        lines.append(f"**{', '.join(leaders['Model'])}** are practically tied on macro F1 "
                     f"(within 0.01 of {best_f1:.3f}).")
    else:
        lines.append(f"**{best['Model']}** gives the best balance on this split: "
                     f"macro F1 {best['F1-score']:.3f}, precision {best['Precision']:.3f}, "
                     f"recall {best['Recall']:.3f}.")
    top_accuracy = table[table["Accuracy"] == table["Accuracy"].max()]
    if best["Model"] not in set(top_accuracy["Model"]):
        lines.append(f"{', '.join(top_accuracy['Model'])} has higher accuracy, but "
                     f"{best['Model']} treats the classes more evenly. Highest accuracy "
                     "does not automatically mean best model.")
    else:
        lines.append("Accuracy alone would not be enough to decide: check recall for the "
                     "class you care about in each confusion matrix.")
    if table["Accuracy"].max() <= baseline:
        if table["F1-score"].max() > baseline_f1 + 0.05:
            lines.append(f"No model is more accurate than always guessing the majority "
                         f"class ({baseline:.1%}), but they do find rare-class rows that "
                         "guessing misses. Compare their recall.")
        else:
            lines.append(f"No model does better than simple guessing ({baseline:.1%}). "
                         "The features may not contain enough information about the "
                         "target.")
    lines.append(f"There are only {n_test} test rows, so one row is worth "
                 f"{100 / n_test:.1f} accuracy points. Small gaps can change with a "
                 "different split.")
    return lines


def text_report(result, target):
    """A readable summary for the download button."""
    matrix = pd.DataFrame(result["matrix"],
                          index=[f"actual {x}" for x in result["labels"]],
                          columns=[f"predicted {x}" for x in result["labels"]])
    importance = result["native"]
    method = "built-in (impurity based)"
    if importance is None:
        importance, method = result["permutation"], "permutation"
    return "\n".join([
        "Ensemble Model Selector - Evaluation Report",
        f"Model: {result['model']}",
        f"Target: {target}",
        f"Train rows: {result['n_train']}   Test rows: {result['n_test']}",
        f"Class balancing: {'on' if result['balanced'] else 'off'}",
        "",
        f"Accuracy:          {result['accuracy']:.4f}",
        f"Precision (macro): {result['precision']:.4f}",
        f"Recall (macro):    {result['recall']:.4f}",
        f"F1-score (macro):  {result['f1']:.4f}",
        f"Training accuracy: {result['train_accuracy']:.4f}",
        f"Baseline accuracy: {result['baseline']:.4f}",
        "",
        "Confusion matrix",
        matrix.to_string(),
        "",
        "Classification report",
        result["report"].to_string(index=False, float_format="%.4f"),
        "",
        f"Feature importance ({method})",
        importance.head(20).to_string(index=False, float_format="%.4f"),
        "",
    ])


def download(label, content, filename, key):
    """Download button that does not rerun the app when clicked."""
    st.download_button(label, content, file_name=filename, key=key, on_click="ignore",
                       mime="text/csv" if filename.endswith(".csv") else "text/plain")


# ---------------------------------------------------------------------------
# 6. Page sections
# ---------------------------------------------------------------------------
def show_results(result, target):
    st.subheader(f"Results: {result['model']}")
    cards = st.columns(4)
    cards[0].metric("Accuracy", f"{result['accuracy']:.1%}")
    cards[1].metric("Precision (macro)", f"{result['precision']:.1%}")
    cards[2].metric("Recall (macro)", f"{result['recall']:.1%}")
    cards[3].metric("F1-score (macro)", f"{result['f1']:.1%}")
    st.caption(f"Baseline (always guess the majority class): {result['baseline']:.1%} · "
               f"Training accuracy: {result['train_accuracy']:.1%}")

    st.markdown("#### Confusion matrix")
    left, right = st.columns([3, 2])
    with left:
        show_figure(plot_confusion_matrix(result["matrix"], result["labels"],
                                          result["model"]))
    with right:
        st.markdown("\n".join(f"- {line}" for line in explain_result(result)))
        st.caption("Rows are the true classes, columns are the predictions. Numbers on "
                   "the diagonal are correct.")

    st.markdown("#### Classification report")
    st.dataframe(result["report"].round(3), hide_index=True)

    st.markdown("#### Feature importance")
    if result["native"] is not None:
        main_table = result["native"]
        show_figure(plot_importance(main_table, "Built-in feature importance",
                                    "Share of total importance"))
        st.caption("How much each column helped the trees split the training data. "
                   "Columns with many different values can look more important than "
                   "they are, so compare with the permutation check below.")
        with st.expander("Importance of each one-hot encoded column"):
            st.dataframe(result["encoded"].round(4), hide_index=True)
        if result["permutation"] is None:
            st.caption(f"The permutation cross-check is skipped above "
                       f"{PERMUTATION_COLUMNS} feature columns to keep the app fast.")
        else:
            with st.expander("Cross-check: permutation importance on test rows"):
                st.dataframe(result["permutation"].round(4), hide_index=True)
    else:
        main_table = result["permutation"]
        show_figure(plot_importance(main_table, "Permutation importance",
                                    "Drop in macro F1 when the column is shuffled"))
        st.caption("Bagging has no built-in importance, so each column is shuffled in "
                   "the test rows and the fall in macro F1 is measured. Zero or negative "
                   "means the column did not help on these rows.")
    top = main_table.iloc[0]
    if top["Importance"] > 0:
        st.write(f"The model relied most on **{md(top['Feature'])}**. This shows what "
                 "the model used, not what *causes* the outcome.")
    else:
        st.write("No column made a measurable difference on the test rows.")

    st.markdown("#### Download results")
    metrics = pd.DataFrame([{
        "Model": result["model"], "Accuracy": result["accuracy"],
        "Precision": result["precision"], "Recall": result["recall"],
        "F1-score": result["f1"],
    }])
    matrix = pd.DataFrame(result["matrix"], index=result["labels"],
                          columns=result["labels"])
    slug = result["model"].lower().replace(" ", "_")
    buttons = st.columns(5)
    with buttons[0]:
        download("Metrics (CSV)", metrics.to_csv(index=False),
                 f"{slug}_metrics.csv", "dl_metrics")
    with buttons[1]:
        download("Confusion matrix (CSV)", matrix.to_csv(index_label="actual \\ predicted"),
                 f"{slug}_confusion_matrix.csv", "dl_matrix")
    with buttons[2]:
        download("Class report (CSV)", result["report"].to_csv(index=False),
                 f"{slug}_classification_report.csv", "dl_report")
    with buttons[3]:
        download("Importance (CSV)", main_table.to_csv(index=False),
                 f"{slug}_feature_importance.csv", "dl_importance")
    with buttons[4]:
        download("Full report (TXT)", text_report(result, target),
                 f"{slug}_report.txt", "dl_full")


def show_comparison(results, failures):
    for name, message in failures.items():
        st.error(f"{name} could not be trained: {md(message)}")
    if not results:
        return
    table = pd.DataFrame([{
        "Model": r["model"], "Accuracy": r["accuracy"], "Precision": r["precision"],
        "Recall": r["recall"], "F1-score": r["f1"],
        "Training accuracy": r["train_accuracy"],
    } for r in results.values()])
    first = next(iter(results.values()))

    st.dataframe(table.round(4), hide_index=True)
    st.caption(f"Precision, recall and F1-score are macro averages (each class counts "
               f"equally). Baseline accuracy: {first['baseline']:.1%}.")
    show_figure(plot_comparison(table))
    st.markdown("\n".join(f"- {line}" for line in explain_comparison(
        table, first["baseline"], first["baseline_f1"], first["n_test"])))

    st.markdown("#### Confusion matrices")
    columns = st.columns(2)
    for index, result in enumerate(results.values()):
        with columns[index % 2]:
            show_figure(plot_confusion_matrix(result["matrix"], result["labels"],
                                              result["model"]))
    download("Download comparison (CSV)", table.to_csv(index=False),
             "model_comparison.csv", "dl_comparison")


def show_guide():
    st.markdown("""
**Accuracy** is the share of test rows predicted correctly. Always compare it with the
baseline: if 90% of rows are "No", guessing "No" every time already scores 90%.

**Confusion matrix:** rows are the true classes, columns are the predictions. The diagonal
holds correct answers; every other cell is a particular kind of mistake.

**Precision:** of the rows predicted as a class, how many really were that class.
**Recall:** of the rows that really are a class, how many were found.
**F1-score:** one number that balances precision and recall.

**Feature importance** shows which columns the model relied on. It does not prove cause.

**Why these choices?**
- *80:20 split:* most rows are used to learn, and enough unseen rows remain to test.
- *Missing values:* most scikit-learn steps need complete numbers. Numbers get the
  training median; text gets its own "Missing" category.
- *One-hot encoding:* models need numbers, and coding departments as 1, 2, 3 would
  invent an order that does not exist.
- *No data leakage:* the median and category list are learned from training rows only.
- *Ensembles:* combining many trees is usually more stable than relying on one.
""")


def main():
    st.set_page_config(page_title="Ensemble Model Selector", page_icon="🌳", layout="wide")
    st.title("🌳 Ensemble Model Selector for Any Uploaded CSV")
    st.caption("Case Study No. 112 · Machine Learning Fundamentals · Module VIII (CO5)")
    st.write("Upload a CSV with a category column you want to predict, choose an ensemble "
             "model, and see how well it does and which columns it relied on.")

    with st.sidebar:
        st.header("Upload data")
        uploaded = st.file_uploader("CSV file", type=["csv"])
        expected = st.text_input(
            "Expected target column (optional)", placeholder="for example: Left",
            help="If you type a name and the file has no such column, you get an error.")
        st.header("Options")
        balance = st.checkbox(
            "Balance classes",
            help="Give rare classes more weight while training. Uses training rows only.")

    if uploaded is None:
        st.info("Upload a CSV file in the sidebar to begin. You can try employee_data.csv.")
        with st.expander("How to read the results"):
            show_guide()
        return

    raw = uploaded.getvalue()
    file_id = hashlib.sha256(raw).hexdigest()[:12]
    try:
        df = st.cache_data(show_spinner=False, max_entries=3)(load_csv)(raw)
    except ValueError as error:
        st.error(md(error))
        return
    except Exception as error:  # last safety net: never show a traceback to the user
        st.error(f"This file could not be read: {md(error)}")
        return

    # --- Dataset preview and information ---
    st.header("1. Dataset")
    cards = st.columns(3)
    cards[0].metric("Rows", f"{len(df):,}")
    cards[1].metric("Columns", df.shape[1])
    cards[2].metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    st.subheader("First five rows")
    st.dataframe(df.head())
    st.subheader("Column names and data types")
    st.dataframe(column_summary(df), hide_index=True)
    with st.expander("View the uploaded dataset"):
        st.dataframe(df.head(5000))
        if len(df) > 5000:
            st.caption("Showing the first 5,000 rows.")
    if len(df) > 20000:
        st.warning("This is a large file, so training may take several minutes.")

    # --- Target selection ---
    st.header("2. Target column")
    columns = list(df.columns)
    if expected.strip():
        default = find_column(columns, expected)
        if default is None:
            st.error(f"Target column **{md(expected.strip())}** is missing from this file. "
                     f"Columns found: {md(', '.join(columns))}. Upload a file that has the "
                     "target column, or clear the 'Expected target column' box.")
            return
    else:
        default = guess_target(columns)
        if default is None:
            message = (
                "No target column was detected (no column is named Left, target, class, "
                "label or similar). If your file should contain a target such as "
                "**Left**, it is **missing**: upload the correct file. To predict one of "
                "the existing columns instead, choose it below.")
            has_two_value_column = any(df[c].nunique() == 2 for c in columns)
            (st.warning if has_two_value_column else st.error)(message)

    target = st.selectbox(
        "Target column (what you want to predict)", columns,
        index=columns.index(default) if default else None,
        placeholder="Choose a column", key=f"target_{file_id}_{default}")
    if target is None:
        return

    problem = check_target(df[target], target)
    if problem:
        st.error(md(problem))
        return

    ignored = suggest_ignored_columns(df, target)
    candidates = [c for c in columns if c != target]
    features = st.multiselect(
        "Feature columns used for prediction", candidates,
        default=[c for c in candidates if c not in ignored],
        key=f"features_{file_id}_{target}")
    if ignored:
        st.caption("Left out by default: "
                   + "; ".join(f"{md(c)} ({why})" for c, why in ignored.items()))
    if not features:
        st.error("Select at least one feature column.")
        return

    try:
        X, y, numeric, categorical, notes = prepare_data(df, target, features)
        X_train, X_test, y_train, y_test, stratified = split_data(X, y)
    except ValueError as error:
        st.error(md(error))
        return
    split = (X_train, X_test, y_train, y_test)

    for note in notes:
        st.warning(md(note))
    counts = pd.Series(y).value_counts()
    st.dataframe(pd.DataFrame({
        "Class": counts.index, "Rows": counts.values,
        "Share": [f"{v / len(y):.1%}" for v in counts.values],
    }), hide_index=True)
    st.caption(f"Training rows: {len(y_train)} · Test rows: {len(y_test)} · "
               f"Stratified split: {'yes' if stratified else 'no'} · "
               f"Numerical features: {len(numeric)} · Categorical features: {len(categorical)}")
    if not stratified:
        st.warning("Some classes have too few rows for a stratified split, so a plain "
                   "random split is used. Results may be unreliable.")
    if counts.min() / len(y) < min(0.20, 0.5 / len(counts)):
        st.warning("The classes are imbalanced. Look at recall and F1-score, not just "
                   "accuracy, and consider 'Balance classes' in the sidebar.")

    with st.expander("See missing-value filling and one-hot encoding (5 training rows)"):
        st.dataframe(one_hot_preview(X_train, numeric, categorical))
        st.caption("A Pandas illustration using only these five rows. The model itself "
                   "uses scikit-learn's OneHotEncoder fitted on all training rows.")

    # --- Exploratory data analysis ---
    st.header("3. Explore the data (EDA)")
    try:
        show_eda(X, y, numeric, categorical, target)
    except Exception as error:  # a chart problem must not block training
        st.warning(f"The EDA section could not be completed: {md(error)}")

    # --- Training and comparison ---
    st.header("4. Train and evaluate")
    settings = (file_id, target, tuple(features), balance)
    train_tab, compare_tab, guide_tab = st.tabs(
        ["Train one model", "Compare all four", "How to read the results"])

    with train_tab:
        model_name = st.selectbox("Ensemble model", MODEL_NAMES)
        st.caption(MODEL_INFO[model_name])
        if st.button("Train Model", type="primary"):
            st.session_state.pop("single", None)
            try:
                with st.spinner(f"Training {model_name}..."):
                    result = train_and_evaluate(model_name, split, numeric,
                                                categorical, balance)
                st.session_state["single"] = (settings + (model_name,), result)
            except Exception as error:  # show the reason instead of crashing
                st.error(f"{model_name} could not be trained: {md(error)}")
        saved = st.session_state.get("single")
        if saved and saved[0] == settings + (model_name,):
            show_results(saved[1], target)

    with compare_tab:
        st.write("Train all four ensembles on exactly the same training and test rows.")
        if st.button("Run all four models", type="primary"):
            results, failures = {}, {}
            progress = st.progress(0.0)
            for number, name in enumerate(MODEL_NAMES, start=1):
                try:
                    results[name] = train_and_evaluate(
                        name, split, numeric, categorical, balance,
                        with_importance=False)
                except Exception as error:  # one failure must not stop the others
                    failures[name] = str(error)
                progress.progress(number / len(MODEL_NAMES))
            progress.empty()
            st.session_state["comparison"] = (settings, results, failures)
        saved = st.session_state.get("comparison")
        if saved and saved[0] == settings:
            show_comparison(saved[1], saved[2])

    with guide_tab:
        show_guide()


if __name__ == "__main__":
    main()
