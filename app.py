from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename

import os
import io
import base64
import traceback

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    roc_curve,
    auc
)


# ---------------------------------------------------------
# FLASK CONFIGURATION
# ---------------------------------------------------------

app = Flask(__name__)

app.secret_key = "datamining_gui_secret_key_2026"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
GENERATED_FOLDER = os.path.join(BASE_DIR, "static", "generated")

# Create folders with error handling
try:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
except Exception as e:
    print(f"Warning: Could not create uploads folder: {e}")

try:
    os.makedirs(GENERATED_FOLDER, exist_ok=True)
except Exception as e:
    print(f"Warning: Could not create generated folder: {e}")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


ALLOWED_EXTENSIONS = {"csv", "arff"}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def read_arff(filepath):
    """
    Simple ARFF reader.
    Handles nominal and numeric attributes.
    """

    attributes = []
    data_started = False
    rows = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith("%"):
                continue

            lower = line.lower()

            if lower.startswith("@attribute"):

                parts = line.split(None, 2)

                if len(parts) >= 3:
                    attr_name = parts[1].strip("'\"")
                    attributes.append(attr_name)

            elif lower.startswith("@data"):

                data_started = True

            elif data_started:

                if not line.startswith("%"):
                    rows.append(line)

    if not attributes:
        raise ValueError("No attributes found in ARFF file.")

    parsed_rows = []

    for row in rows:

        # basic CSV-like ARFF parsing
        values = []

        current = ""
        inside_quotes = False

        for char in row:

            if char in ["'", '"']:
                inside_quotes = not inside_quotes

            if char == "," and not inside_quotes:
                values.append(current.strip())
                current = ""
            else:
                current += char

        values.append(current.strip())

        if len(values) == len(attributes):
            parsed_rows.append(values)

    df = pd.DataFrame(parsed_rows, columns=attributes)

    return df


def read_dataset(filepath):

    extension = filepath.rsplit(".", 1)[1].lower()

    if extension == "csv":

        df = pd.read_csv(filepath)

    elif extension == "arff":

        df = read_arff(filepath)

    else:

        raise ValueError("Only CSV and ARFF files are supported.")

    # remove completely empty columns
    df = df.dropna(axis=1, how="all")

    # remove completely empty rows
    df = df.dropna(axis=0, how="all")

    # strip column names
    df.columns = [str(c).strip() for c in df.columns]

    return df


def clean_dataframe(df):

    df = df.copy()

    # Convert '?' and empty strings to NaN
    df = df.replace(["?", "NA", "N/A", ""], np.nan)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Drop columns that contain no useful data
    df = df.dropna(axis=1, how="all")

    return df


def find_target_column(df):

    """
    No target field is requested from the user.

    The application automatically uses the LAST column
    as the class/target attribute.

    This is especially convenient for Weka-style datasets
    where the class is normally the final attribute.
    """

    if df.shape[1] < 2:
        raise ValueError(
            "Dataset must contain at least two columns."
        )

    return df.columns[-1]


def prepare_data(df, target_column):

    df = df.copy()

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Remove rows where target is missing
    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    # Convert target to string
    y = y.astype(str).str.strip()

    # Remove classes with zero/empty values
    valid = y != ""

    X = X.loc[valid]
    y = y.loc[valid]

    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(y)

    class_names = list(label_encoder.classes_)

    if len(class_names) < 2:
        raise ValueError(
            "The target column must contain at least 2 classes."
        )

    return X, y_encoded, class_names


def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number", "int64", "float64"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numeric_columns
    ]

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                )
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns
            )
        )

    if categorical_columns:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    if not transformers:

        raise ValueError(
            "No usable input attributes were found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


# ---------------------------------------------------------
# ALGORITHM CREATION
# ---------------------------------------------------------

def create_algorithm(name):

    if name == "J48":

        # J48-style decision tree
        return DecisionTreeClassifier(
            criterion="entropy",
            splitter="best",
            random_state=42,
            min_samples_leaf=1
        )

    elif name == "ID3":

        # ID3-style tree using entropy/information gain
        return DecisionTreeClassifier(
            criterion="entropy",
            splitter="best",
            random_state=42,
            min_samples_leaf=1
        )

    elif name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            n_jobs=-1
        )

    elif name == "Naive Bayes":

        return GaussianNB()

    elif name == "KNN":

        return KNeighborsClassifier(
            n_neighbors=5
        )

    else:

        raise ValueError(
            "Unknown algorithm selected."
        )


# ---------------------------------------------------------
# TREE GENERATION
# ---------------------------------------------------------

def get_feature_names(fitted_preprocessor):

    try:

        names = fitted_preprocessor.get_feature_names_out()

        cleaned = []

        for name in names:

            name = name.replace("numeric__", "")
            name = name.replace("categorical__", "")
            name = name.replace("onehot__", "")

            cleaned.append(name)

        return cleaned

    except Exception:

        return []


def generate_tree_image(
    model,
    algorithm_name,
    X_train_transformed,
    y_train,
    feature_names,
    class_names
):

    """
    Creates a compact tree image.

    J48 / ID3:
        actual decision tree

    Random Forest:
        one representative tree

    Naive Bayes / KNN:
        surrogate decision tree representing model predictions
    """

    tree_model = None

    title = ""

    # ---------------------------------------------
    # J48
    # ---------------------------------------------

    if algorithm_name == "J48":

        tree_model = model
        title = "J48 Decision Tree"

    # ---------------------------------------------
    # ID3
    # ---------------------------------------------

    elif algorithm_name == "ID3":

        tree_model = model
        title = "ID3 Decision Tree"

    # ---------------------------------------------
    # RANDOM FOREST
    # ---------------------------------------------

    elif algorithm_name == "Random Forest":

        tree_model = model.estimators_[0]
        title = "Random Forest - Representative Tree"

    # ---------------------------------------------
    # NAIVE BAYES / KNN
    # ---------------------------------------------

    else:

        predictions = model.predict(X_train_transformed)

        tree_model = DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )

        tree_model.fit(
            X_train_transformed,
            predictions
        )

        title = (
            algorithm_name
            + " - Surrogate Decision Tree"
        )

    # Limit very large trees
    max_depth_display = 5

    plt.figure(
        figsize=(10, 5),
        dpi=100
    )

    plot_tree(
        tree_model,
        feature_names=feature_names
        if feature_names else None,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=7,
        max_depth=max_depth_display
    )

    plt.title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    plt.tight_layout()

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close()

    buffer.seek(0)

    image_base64 = base64.b64encode(
        buffer.read()
    ).decode("utf-8")

    return image_base64


# ---------------------------------------------------------
# ROC CURVE
# ---------------------------------------------------------

def generate_roc_curve(
    model,
    X_test,
    y_test,
    class_names
):

    try:

        probabilities = model.predict_proba(X_test)

    except Exception:

        return None

    plt.figure(
        figsize=(7, 5),
        dpi=100
    )

    n_classes = len(class_names)

    if n_classes == 2:

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities[:, 1]
        )

        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"AUC = {roc_auc:.3f}"
        )

    else:

        y_test_binary = np.zeros(
            (len(y_test), n_classes)
        )

        for i, value in enumerate(y_test):

            y_test_binary[i, value] = 1

        for i in range(n_classes):

            if len(np.unique(y_test_binary[:, i])) < 2:
                continue

            fpr, tpr, _ = roc_curve(
                y_test_binary[:, i],
                probabilities[:, i]
            )

            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                linewidth=2,
                label=f"{class_names[i]} AUC={roc_auc:.3f}"
            )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend(
        loc="lower right",
        fontsize=8
    )

    plt.tight_layout()

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close()

    buffer.seek(0)

    return base64.b64encode(
        buffer.read()
    ).decode("utf-8")


# ---------------------------------------------------------
# WEKA-STYLE OUTPUT
# ---------------------------------------------------------

def create_weka_output(
    algorithm_name,
    df,
    target_column,
    model,
    y_test,
    predictions,
    accuracy,
    kappa,
    cm,
    class_names,
    train_size,
    test_size
):

    output = []

    output.append(
        "=== Classifier model (full training set) ==="
    )

    output.append("")

    output.append(
        f"Algorithm: {algorithm_name}"
    )

    output.append(
        f"Dataset: Uploaded Dataset"
    )

    output.append(
        f"Instances: {len(df)}"
    )

    output.append(
        f"Attributes: {df.shape[1]}"
    )

    output.append(
        f"Class attribute: {target_column}"
    )

    output.append("")

    output.append(
        "=== Training/Test Information ==="
    )

    output.append(
        f"Training instances: {train_size}"
    )

    output.append(
        f"Testing instances: {test_size}"
    )

    output.append("")

    output.append(
        "=== Classification Results ==="
    )

    output.append("")

    output.append(
        f"Correctly Classified Instances: "
        f"{int(accuracy * len(y_test))} "
        f"({accuracy * 100:.2f}%)"
    )

    output.append(
        f"Incorrectly Classified Instances: "
        f"{int((1 - accuracy) * len(y_test))} "
        f"({(1 - accuracy) * 100:.2f}%)"
    )

    output.append(
        f"Kappa statistic: {kappa:.4f}"
    )

    output.append("")

    output.append(
        "=== Confusion Matrix ==="
    )

    output.append("")

    for row in cm:

        output.append(
            " ".join(
                f"{int(value):5d}"
                for value in row
            )
        )

    output.append("")

    output.append(
        "=== Class Details ==="
    )

    output.append("")

    report = classification_report(
        y_test,
        predictions,
        target_names=class_names,
        zero_division=0
    )

    output.append(report)

    output.append(
        "=== End of Weka-style Output ==="
    )

    return "\n".join(output)


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

@app.route("/", methods=["GET"])
def index():

    uploaded_file = session.get("dataset_name")

    return render_template(
        "index.html",
        uploaded_file=uploaded_file
    )


# ---------------------------------------------------------
# UPLOAD DATASET
# ---------------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload():

    try:

        if "dataset" not in request.files:

            return render_template(
                "index.html",
                error="Please select a CSV or ARFF dataset."
            )

        file = request.files["dataset"]

        if file.filename == "":

            return render_template(
                "index.html",
                error="Please select a dataset."
            )

        if not allowed_file(file.filename):

            return render_template(
                "index.html",
                error="Only CSV and ARFF files are allowed."
            )

        filename = secure_filename(
            file.filename
        )

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        # Verify dataset immediately
        df = read_dataset(filepath)
        df = clean_dataframe(df)

        if df.shape[0] < 2:

            raise ValueError(
                "Dataset must contain at least 2 rows."
            )

        if df.shape[1] < 2:

            raise ValueError(
                "Dataset must contain at least 2 columns."
            )

        target_column = find_target_column(df)

        # Save information in session
        session["dataset_path"] = filepath
        session["dataset_name"] = filename
        session["target_column"] = target_column

        return redirect(
            url_for("algorithms")
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# ---------------------------------------------------------
# ALGORITHM SELECTION PAGE
# ---------------------------------------------------------

@app.route("/algorithms", methods=["GET"])
def algorithms():

    dataset_path = session.get("dataset_path")

    if not dataset_path or not os.path.exists(
        dataset_path
    ):

        return redirect(
            url_for("index")
        )

    try:

        df = clean_dataframe(
            read_dataset(dataset_path)
        )

        target_column = session.get(
            "target_column"
        )

        return render_template(
            "index.html",
            algorithm_page=True,
            uploaded_file=session.get(
                "dataset_name"
            ),
            target_column=target_column,
            rows=len(df),
            columns=len(df.columns)
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# ---------------------------------------------------------
# RUN ALGORITHM
# ---------------------------------------------------------

@app.route("/run", methods=["POST"])
def run_algorithm():

    try:

        dataset_path = session.get(
            "dataset_path"
        )

        if not dataset_path:

            return redirect(
                url_for("index")
            )

        algorithm_name = request.form.get(
            "algorithm"
        )

        if not algorithm_name:

            return redirect(
                url_for("algorithms")
            )

        # ---------------------------------------------
        # Load dataset from session
        # ---------------------------------------------

        df = clean_dataframe(
            read_dataset(dataset_path)
        )

        target_column = find_target_column(
            df
        )

        X, y, class_names = prepare_data(
            df,
            target_column
        )

        # ---------------------------------------------
        # Important:
        # stratify only when every class has enough
        # samples for a train/test split.
        # ---------------------------------------------

        class_counts = pd.Series(y).value_counts()

        if class_counts.min() < 2:

            raise ValueError(
                "Each class must contain at least 2 records. "
                "The dataset has too few records in class: "
                + str(
                    class_counts[class_counts < 2].to_dict()
                )
            )

        # Use 20% test internally.
        # User does NOT have to select it.
        test_size = 0.20

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y
        )

        # ---------------------------------------------
        # Preprocessing
        # ---------------------------------------------

        preprocessor = build_preprocessor(
            X_train
        )

        X_train_transformed = preprocessor.fit_transform(
            X_train
        )

        X_test_transformed = preprocessor.transform(
            X_test
        )

        # ---------------------------------------------
        # Create model
        # ---------------------------------------------

        model = create_algorithm(
            algorithm_name
        )

        # ---------------------------------------------
        # Train
        # ---------------------------------------------

        model.fit(
            X_train_transformed,
            y_train
        )

        # ---------------------------------------------
        # Prediction
        # ---------------------------------------------

        predictions = model.predict(
            X_test_transformed
        )

        # ---------------------------------------------
        # Metrics
        # ---------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        kappa = cohen_kappa_score(
            y_test,
            predictions
        )

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=np.arange(
                len(class_names)
            )
        )

        # ---------------------------------------------
        # Classification report
        # ---------------------------------------------

        report_dict = classification_report(
            y_test,
            predictions,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        report_text = classification_report(
            y_test,
            predictions,
            target_names=class_names,
            zero_division=0
        )

        # ---------------------------------------------
        # Feature names
        # ---------------------------------------------

        feature_names = get_feature_names(
            preprocessor
        )

        # ---------------------------------------------
        # TREE IMAGE
        # ---------------------------------------------

        tree_image = generate_tree_image(
            model,
            algorithm_name,
            X_train_transformed,
            y_train,
            feature_names,
            class_names
        )

        # ---------------------------------------------
        # ROC
        # ---------------------------------------------

        roc_image = generate_roc_curve(
            model,
            X_test_transformed,
            y_test,
            class_names
        )

        # ---------------------------------------------
        # WEKA STYLE OUTPUT
        # ---------------------------------------------

        weka_output = create_weka_output(
            algorithm_name,
            df,
            target_column,
            model,
            y_test,
            predictions,
            accuracy,
            kappa,
            cm,
            class_names,
            len(X_train),
            len(X_test)
        )

        # ---------------------------------------------
        # MODEL DESCRIPTION
        # ---------------------------------------------

        model_description = ""

        if algorithm_name in [
            "J48",
            "ID3"
        ]:

            model_description = (
                "Decision Tree Visualization"
            )

        elif algorithm_name == "Random Forest":

            model_description = (
                "Representative Tree from Random Forest"
            )

        elif algorithm_name == "Naive Bayes":

            model_description = (
                "Surrogate Decision Tree "
                "(Naive Bayes itself does not produce a decision tree)"
            )

        elif algorithm_name == "KNN":

            model_description = (
                "Surrogate Decision Tree "
                "(KNN itself does not produce a decision tree)"
            )

        return render_template(
            "results.html",

            algorithm=algorithm_name,

            dataset_name=session.get(
                "dataset_name"
            ),

            target_column=target_column,

            total_rows=len(df),

            total_columns=len(df.columns),

            accuracy=accuracy * 100,

            kappa=kappa,

            confusion_matrix=cm.tolist(),

            class_names=class_names,

            report_dict=report_dict,

            report_text=report_text,

            tree_image=tree_image,

            roc_image=roc_image,

            weka_output=weka_output,

            model_description=model_description
        )

    except Exception as e:

        traceback.print_exc()

        return render_template(
            "error.html"
            if os.path.exists(
                os.path.join(
                    BASE_DIR,
                    "templates",
                    "error.html"
                )
            )
            else "index.html",
            error=str(e)
        )


# ---------------------------------------------------------
# RESET
# ---------------------------------------------------------

@app.route("/reset")
def reset():

    session.clear()

    return redirect(
        url_for("index")
    )


# ---------------------------------------------------------
# START SERVER
# ---------------------------------------------------------

if __name__ == "__main__":

    print("")
    print("==========================================")
    print(" DATA MINING CLASSIFICATION GUI")
    print("==========================================")
    print("")
    print("Open browser:")
    print("http://127.0.0.1:5000")
    print("")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )