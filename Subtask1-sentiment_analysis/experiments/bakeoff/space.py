"""The configurations under comparison, and how each one becomes a Pipeline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from bakeoff.text import PREP_STEPS, TextPreprocessor

# scikit-learn's default token pattern keeps tokens of two or more characters. The relaxed
# one also keeps the single characters jieba cuts Chinese into.
RELAXED = dict(token_pattern=r"(?u)\b\w+\b")


def _word(ngram_range, **extra):
    return dict(analyzer="word", ngram_range=ngram_range, **extra)


def _char_wb(ngram_range):
    return dict(analyzer="char_wb", ngram_range=ngram_range, min_df=2)


def _char(ngram_range):
    return dict(analyzer="char", ngram_range=ngram_range, min_df=2)


FEATURES = {
    "w1": dict(vectorizers=[_word((1, 1))], jieba=False, label="word 1-gram"),
    "w12": dict(vectorizers=[_word((1, 2))], jieba=False, label="word 1-2 gram"),
    "w13": dict(vectorizers=[_word((1, 3), min_df=2)], jieba=False, label="word 1-3 gram, min_df 2"),
    "w1j": dict(vectorizers=[_word((1, 1))], jieba=True, label="jieba + word 1-gram, default pattern"),
    "w1jr": dict(vectorizers=[_word((1, 1), **RELAXED)], jieba=True, label="jieba + word 1-gram, relaxed pattern"),
    "w2jr": dict(vectorizers=[_word((1, 2), **RELAXED)], jieba=True, label="jieba + word 1-2 gram, relaxed pattern"),
    "c24": dict(vectorizers=[_char_wb((2, 4))], jieba=False, label="char_wb 2-4 gram"),
    "c25": dict(vectorizers=[_char_wb((2, 5))], jieba=False, label="char_wb 2-5 gram"),
    "k25": dict(vectorizers=[_char((2, 5))], jieba=False, label="char 2-5 gram"),
    "cj25": dict(vectorizers=[_char_wb((2, 5))], jieba=True, label="jieba + char_wb 2-5 gram"),
    "u12+c25": dict(
        vectorizers=[_word((1, 2)), _char_wb((2, 5))],
        jieba=False,
        label="word 1-2 gram + char_wb 2-5 gram",
    ),
    "u12jr+c25": dict(
        vectorizers=[_word((1, 2), **RELAXED), _char_wb((2, 5))],
        jieba=True,
        label="jieba + word 1-2 gram + char_wb 2-5 gram",
    ),
    "u12jr+c24": dict(
        vectorizers=[_word((1, 2), **RELAXED), _char_wb((2, 4))],
        jieba=True,
        label="jieba + word 1-2 gram + char_wb 2-4 gram",
    ),
}
WORD_ONLY = ("w1", "w12", "w13", "w1j", "w1jr", "w2jr")
CHAR_ONLY = ("c24", "c25", "k25", "cj25")
UNION = ("u12+c25", "u12jr+c25", "u12jr+c24")

NO_WEIGHT = "none"  # the value of class_weight that means no class weighting

TF_VARIANTS = {
    "default": {},
    "sublinear": dict(sublinear_tf=True),
    "binary": dict(binary=True),
    "noidf": dict(use_idf=False),
    "min_df2": dict(min_df=2),
    "case": dict(lowercase=False),  # lowercasing is the default; this measures leaving it out
}

# Stage C stacks the winning number treatment with a stemmer and runs these classifier
# settings on every arm: (family, param, class weight, tf variant).
COMBO_CLASSIFIERS = (
    ("svc", 0.3, NO_WEIGHT, "default"),
    ("svc", 0.3, "balanced", "default"),
    ("svc", 1, NO_WEIGHT, "default"),
    ("svc", 1, "balanced", "default"),
    ("lr", 3, "balanced", "default"),
    ("sgd", 1e-4, "balanced", "default"),
    ("svc", 1, NO_WEIGHT, "binary"),
)

# The regularization sweep for each classifier; `param` names what is swept.
CLASSIFIER_GRID = {
    "svc": (0.1, 0.3, 1, 3, 10),
    "lr": (0.1, 0.3, 1, 3, 10),
    "sgd": (1e-6, 1e-5, 1e-4, 1e-3),
    "cnb": (0.1, 0.3, 1),
}
CLASSIFIER_PARAM = {"svc": "C", "lr": "C", "sgd": "alpha", "cnb": "alpha"}
CLASSIFIER_LABEL = {
    "svc": "LinearSVC",
    "lr": "LogisticRegression",
    "sgd": "SGDClassifier(log_loss)",
    "cnb": "ComplementNB",
}
DEFAULT_PARAM = {"svc": 1, "lr": 1, "sgd": 1e-4, "cnb": 1}


def make_classifier(family, param, class_weight=None):
    if family == "svc":
        return LinearSVC(C=param, class_weight=class_weight, random_state=42)
    if family == "lr":
        return LogisticRegression(C=param, class_weight=class_weight, max_iter=1000)
    if family == "sgd":
        return SGDClassifier(
            loss="log_loss", alpha=param, class_weight=class_weight, random_state=42
        )
    if family == "cnb":  # has neither class_weight nor a probability-free decision path
        return ComplementNB(alpha=param)
    raise ValueError(family)


def build_pipeline(config):
    """config keys: prep, features, classifier, param, class_weight ("none" or "balanced"), tf."""
    spec = FEATURES[config["features"]]
    steps = tuple(PREP_STEPS[config["prep"]]) + (("jieba",) if spec["jieba"] else ())
    overrides = TF_VARIANTS[config.get("tf", "default")]
    vectorizers = [TfidfVectorizer(**{**v, **overrides}) for v in spec["vectorizers"]]
    if len(vectorizers) == 1:
        featurizer = vectorizers[0]
    else:
        featurizer = FeatureUnion([(f"v{i}", v) for i, v in enumerate(vectorizers)])
    weight = config.get("class_weight", NO_WEIGHT)
    return Pipeline(
        [
            ("prep", TextPreprocessor(steps)),
            ("tfidf", featurizer),
            (
                "clf",
                make_classifier(
                    config["classifier"], config["param"], None if weight == NO_WEIGHT else weight
                ),
            ),
        ]
    )


def count_features(pipeline):
    featurizer = pipeline.named_steps["tfidf"]
    fitted = (
        [v for _, v in featurizer.transformer_list]
        if isinstance(featurizer, FeatureUnion)
        else [featurizer]
    )
    return sum(len(v.vocabulary_) for v in fitted)


def describe(config):
    """One line a reader can recognize the configuration by."""
    parts = [config["prep"], FEATURES[config["features"]]["label"]]
    classifier = CLASSIFIER_LABEL[config["classifier"]]
    param = config["param"]
    shown = f"{param:g}" if isinstance(param, float) else str(param)
    parts.append(f"{classifier} {CLASSIFIER_PARAM[config['classifier']]}={shown}")
    if config.get("class_weight", NO_WEIGHT) != NO_WEIGHT:
        parts.append("balanced")
    if config.get("tf", "default") != "default":
        parts.append(f"tf:{config['tf']}")
    return ", ".join(parts)
