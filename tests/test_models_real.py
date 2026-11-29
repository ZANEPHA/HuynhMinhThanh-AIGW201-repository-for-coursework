import pathlib

import pytest

from src import models, pipeline

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="IBM HR dataset not present")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    df = pipeline.clean_data(pipeline.load_data(DATA))
    return models.train_all(df, tmp_path_factory.mktemp("models"))


def test_dataset_has_expected_shape():
    assert pipeline.load_data(DATA).shape == (1470, 35)


def test_classifier_quality(trained):
    clf = trained["classifier"]
    assert clf["metrics"][clf["best"]]["roc_auc"] >= 0.75


def test_regressor_quality(trained):
    reg = trained["regressor"]
    assert reg["metrics"][reg["best"]]["r2"] >= 0.80
