from GreatExpec_Validation import run_covtype_ge_validation

def test_great_expectations():
    result = run_covtype_ge_validation()
    assert result["success"] is True
    assert result["statistics"]["evaluated_expectations"] > 0
