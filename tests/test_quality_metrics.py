from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics


def prediction(task="routing", predicted="BILLING", gold="BILLING", review=False, predicted_review=False, valid=True):
    return Prediction(
        scenario_id="scenario_01", surface_id="surface_01", script="egyptian_arabic",
        task=task, predicted_label=predicted, gold_label=gold,
        needs_review=review, predicted_needs_review=predicted_review,
        review_reason="multiple_intents" if review else "",
        predicted_review_reason=None, valid=valid,
    )


def test_macro_f1_includes_absent_route_predictions_and_support():
    predictions = [
        prediction(predicted="BILLING", gold="BILLING"),
        prediction(predicted="BILLING", gold="DELIVERY"),
    ]
    metrics = quality_metrics(predictions)
    assert metrics["support"] == 2
    assert metrics["macro_f1"]["numerator"] == 0.6666666666666666
    assert metrics["macro_f1"]["denominator"] == 5
    assert abs(metrics["macro_f1"]["value"] - (2 / 15)) < 1e-12
    assert metrics["per_class"]["OTHER"]["f1"] == 0


def test_high_recall_and_zero_denominator_are_explicit():
    predictions = [
        prediction(task="urgency", predicted="HIGH", gold="HIGH"),
        prediction(task="urgency", predicted="LOW", gold="HIGH"),
    ]
    metrics = quality_metrics(predictions)
    assert metrics["high_recall"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert quality_metrics([prediction(task="urgency", gold="LOW")])["high_recall"] == {
        "numerator": 0, "denominator": 0, "value": None,
    }


def test_invalid_predictions_remain_in_quality_denominator():
    predictions = [
        prediction(predicted=None, gold="BILLING", valid=False),
        prediction(predicted="BILLING", gold="BILLING"),
    ]
    metrics = quality_metrics(predictions)
    assert metrics["valid_predictions"] == 1
    assert metrics["support"] == 2
    assert metrics["conditional_accuracy"] == {"numerator": 1, "denominator": 2, "value": 0.5}


def test_review_metrics_use_gold_and_predicted_denominators():
    predictions = [
        prediction(task="review", review=True, predicted_review=True),
        prediction(task="review", review=True, predicted_review=False),
        prediction(task="review", review=False, predicted_review=True),
    ]
    metrics = quality_metrics(predictions)
    assert metrics["review_coverage"] == {"numerator": 2, "denominator": 3, "value": 2 / 3}
    assert metrics["review_recall"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert metrics["review_precision"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert metrics["review_macro_f1"]["denominator"] == 2
    assert metrics["macro_f1"] is None
    assert metrics["review_reason_accuracy"] is None


def test_review_macro_f1_uses_boolean_true_and_false_classes():
    metrics = quality_metrics([
        prediction(task="review", predicted="true", gold="true", review=True, predicted_review=True),
        prediction(task="review", predicted="false", gold="false", review=False, predicted_review=False),
    ])
    assert metrics["review_macro_f1"] == {"numerator": 2, "denominator": 2, "value": 1.0}



def test_conditional_accuracy_uses_gold_no_review_not_prediction_filter():
    predictions = [
        prediction(gold="BILLING", predicted="BILLING", review=False, predicted_review=True),
        prediction(gold="DELIVERY", predicted="BILLING", review=True, predicted_review=True),
    ]
    assert quality_metrics(predictions)["conditional_accuracy"] == {
        "numerator": 1, "denominator": 1, "value": 1.0,
    }


def test_per_script_counts_and_empty_support_are_explicit():
    metrics = quality_metrics([prediction()])
    assert metrics["per_script"]["egyptian_arabic"]["support"] == 1
    assert quality_metrics([]) == {"support": 0}
