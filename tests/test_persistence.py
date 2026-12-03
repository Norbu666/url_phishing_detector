import sklearn

from url_model import code_signature, data_signature, load_model, save_model


def _bundle(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("URL,Domain,label\nhttps://a.example,a.example,1\n")
    bundle = {"info": {"scikit_learn_version": sklearn.__version__,
                       "data_signature": data_signature(data),
                       "code_signature": code_signature()}}
    return data, bundle


def test_save_and_load_roundtrip(tmp_path):
    data, bundle = _bundle(tmp_path)
    model_file = tmp_path / "m.joblib"
    save_model(bundle, model_file)
    assert load_model(model_file, data) == bundle


def test_load_model_rejects_missing_file(tmp_path):
    data, _ = _bundle(tmp_path)
    assert load_model(tmp_path / "absent.joblib", data) is None


def test_load_model_rejects_damaged_file(tmp_path):
    data, _ = _bundle(tmp_path)
    model_file = tmp_path / "m.joblib"
    model_file.write_text("not a pickle")
    assert load_model(model_file, data) is None


def test_load_model_rejects_stale_code_signature(tmp_path):
    data, bundle = _bundle(tmp_path)
    stale = {"info": dict(bundle["info"], code_signature="0" * 16)}
    model_file = tmp_path / "m.joblib"
    save_model(stale, model_file)
    assert load_model(model_file, data) is None


def test_load_model_rejects_changed_dataset(tmp_path):
    data, bundle = _bundle(tmp_path)
    model_file = tmp_path / "m.joblib"
    save_model(bundle, model_file)
    other = tmp_path / "other.csv"
    other.write_text("URL,Domain,label\nhttps://b.example,b.example,0\n")
    assert load_model(model_file, other) is None


def test_data_signature_reflects_file_content(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("a\n")
    before = data_signature(path)
    path.write_text("b\n")
    assert data_signature(path) != before
