from minicpm_eval.config import load_config


def test_fixes_are_off_unless_asked_for():
    plain, fixed = load_config(), load_config(fixes=True)
    assert "top_k" not in plain["engine"] and "reference_chunk_end" not in plain["session"]
    assert fixed["engine"]["top_k"] == 20 and fixed["session"]["reference_chunk_end"]
    assert "fixes" not in plain
