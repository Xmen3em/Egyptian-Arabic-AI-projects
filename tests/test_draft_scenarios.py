"""Model-assisted candidate drafting: a separate file, always unreviewed, quota-checked."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from egy_ticket_serving.contracts.dataset import CandidateRecord, Script, Split
from egy_ticket_serving.contracts.policy import ReviewReason, ReviewStatus, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import load_records
from evaluation.draft_scenarios import (
    DRAFTED_SPLITS,
    SOURCE_DIR,
    detect_constructions,
    duplicate_report,
    main,
    quota_errors,
    read_all_sources,
    read_source,
    write_candidates,
)


ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "development-v1.draft.json"
SINGLE = "route|urgency|reason|topic|tags|script|text|note"
MATCHED = "route|urgency|reason|topic|tags|egyptian_arabic|msa|code_switch|arabizi|note"
DUPLICATE_CHARGE = (
    "BILLING|HIGH||duplicate_charge|typo@arabizi|البنك سحب مني تمن الخلاط مرتين|سُحب ثمن الخلاط من حسابي مرتين"
    "|البنك عمل charge للخلاط مرتين|el bank sa7ab taman el khalat maretin|Reported duplicate charge is HIGH."
)


def write_source(tmp_path, header, *rows, name="source.psv"):
    path = tmp_path / name
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def single(script, text, *, route="PRODUCT", urgency="LOW", reason="", topic="specification", tags=""):
    return f"{route}|{urgency}|{reason}|{topic}|{tags}|{script}|{text}|Policy justification."


def drafts(tmp_path, *rows, split=Split.TRAIN):
    return read_source(write_source(tmp_path, SINGLE, *rows), split)


def test_test_row_becomes_four_matched_drafts_in_one_group(tmp_path):
    records = read_source(write_source(tmp_path, MATCHED, DUPLICATE_CHARGE), Split.TEST)

    assert {record.script for record in records} == set(Script)
    assert len({record.surface_id for record in records}) == 4
    assert {record.group_id for record in records} == {"v2_test_001"}
    assert {record.split for record in records} == {Split.TEST}
    assert {(record.routing, record.urgency) for record in records} == {(RoutingLabel.BILLING, UrgencyLabel.HIGH)}
    assert [record.script for record in records if "typo" in record.constructions] == [Script.ARABIZI]


def test_test_row_missing_a_variant_is_rejected(tmp_path):
    row = DUPLICATE_CHARGE.replace("سُحب ثمن الخلاط من حسابي مرتين", "")
    with pytest.raises(ValueError, match="msa"):
        read_source(write_source(tmp_path, MATCHED, row), Split.TEST)


def test_test_split_refuses_single_surface_rows(tmp_path):
    with pytest.raises(ValueError, match="four"):
        drafts(tmp_path, single("egyptian_arabic", "الخلاط ده كام سرعة؟"), split=Split.TEST)


def test_every_record_is_an_unreviewed_model_assisted_draft(tmp_path):
    record, = drafts(tmp_path, single("egyptian_arabic", "الخلاط ده كام سرعة؟"))

    assert record.label_source == "model_assisted"
    assert record.reviewer_status is ReviewStatus.DRAFT
    assert record.reviewer_id is None
    assert record.notes == "Policy justification."


def test_row_without_a_policy_justification_is_rejected(tmp_path):
    row = single("egyptian_arabic", "الخلاط ده كام سرعة؟").replace("Policy justification.", "")
    with pytest.raises(ValidationError, match="notes"):
        drafts(tmp_path, row)


def test_gold_loader_refuses_the_candidate_file(tmp_path):
    output = tmp_path / "candidates.json"
    write_candidates(drafts(tmp_path, single("egyptian_arabic", "الخلاط ده كام سرعة؟")), output)

    assert len(load_records(output, CandidateRecord)) == 1
    with pytest.raises(ValidationError, match="label_source"):
        load_records(output)


def test_writer_never_replaces_an_existing_file(tmp_path):
    records = drafts(tmp_path, single("egyptian_arabic", "الخلاط ده كام سرعة؟"))
    output = tmp_path / "candidates.json"
    output.write_text("reviewed work", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_candidates(records, output)
    assert output.read_text(encoding="utf-8") == "reviewed work"


@pytest.mark.parametrize("script, text", [
    ("msa", "أنا مش عارف طريقة التشغيل"),
    ("msa", "هل يعمل مع iPhone؟"),
    ("egyptian_arabic", "بيشتغل مع iPhone؟"),
    ("code_switch", "بيشتغل مع الموبايل؟"),
    ("arabizi", "beyshtaghal ma3 الموبايل?"),
])
def test_text_that_contradicts_its_script_label_is_rejected(tmp_path, script, text):
    with pytest.raises(ValueError, match=script):
        drafts(tmp_path, single(script, text))


@pytest.mark.parametrize("text, expected", [
    ("الطرد ماوصلش", {"negation_ma_sh"}),
    ("el tard mawaslsh", {"negation_ma_sh"}),
    ("معلش عايز مفرش", set()),
    ("ده مش مقاسي", {"negation_mish"}),
    ("lessa mesh 3aref", {"negation_mish", "lessa"}),
    ("خلاص وصل", {"khalas"}),
    ("خلااااص وصل", {"khalas", "repeated_letters"}),
    ("فاضل ٣ أيام", {"arabic_digits"}),
    ("فاضل 3 أيام", {"latin_digits"}),
    ("3ayez a3raf", set()),
    ("متأخررررر", {"repeated_letters"}),
    ("دفعت 1000 جنيه", {"latin_digits"}),
    ("عايز ألغي الطلب", {"wants_cancel"}),
    ("مش عايز ألغي الطلب", {"negation_mish", "rejects_cancel"}),
    ("3ayza alghi el order", {"wants_cancel"}),
    ("ana mesh 3ayez alghi el order", {"negation_mish", "rejects_cancel"}),
])
def test_constructions_are_read_from_the_text(text, expected):
    assert detect_constructions(text) == expected


def test_quotas_count_scenarios_not_surface_forms(tmp_path):
    records = read_source(write_source(tmp_path, MATCHED, DUPLICATE_CHARGE), Split.TEST)
    errors = quota_errors(records)

    assert "test: 1 scenarios, need 100" in errors
    assert "test: urgency HIGH has 1 scenarios, need 20" in errors
    assert "test: route BILLING has 1 scenarios, need 15" in errors
    assert "test: review reason safety_hazard has 0 scenarios, need 10" in errors
    assert "train: 0 scenarios, need 200" in errors


def test_duplicate_report_separates_exact_normalized_and_near_matches(tmp_path):
    gold = {record.scenario_id: record.text for record in load_records(GOLD)}
    exact = gold["dev_validation_012"]
    records = drafts(
        tmp_path,
        single("egyptian_arabic", exact),
        single("egyptian_arabic", exact.replace(" ", "  ")),
        single("egyptian_arabic", exact.replace("الجاكت", "البلوفر")),
        single("egyptian_arabic", "الخلاط ده كام سرعة؟"),
    )
    report = duplicate_report(records, {"development-v1": gold})
    against_gold = {
        kind: [(pair["candidate"], pair["match"]) for pair in pairs if pair["reference"] == "development-v1"]
        for kind, pairs in report.items()
    }

    assert against_gold == {
        "exact": [("v2_train_001_egyptian_arabic", "dev_validation_012")],
        "normalized": [("v2_train_002_egyptian_arabic", "dev_validation_012")],
        "near": [("v2_train_003_egyptian_arabic", "dev_validation_012")],
    }


def test_near_duplicates_are_reported_between_groups_but_not_inside_one(tmp_path):
    test_records = read_source(write_source(tmp_path, MATCHED, DUPLICATE_CHARGE), Split.TEST)
    leaked = drafts(tmp_path, single("egyptian_arabic", "البنك سحب مني تمن الخلاط مرتين!"))
    pairs = duplicate_report([*test_records, *leaked], {})["near"]

    assert "v2_test_001_egyptian_arabic" in {pair["candidate"] for pair in pairs}
    assert {(pair["match"], pair["cross_split"]) for pair in pairs} == {("v2_train_001_egyptian_arabic", True)}


def test_command_writes_nothing_when_quotas_are_missed(tmp_path):
    write_source(tmp_path, SINGLE, single("egyptian_arabic", "الخلاط ده كام سرعة؟"), name="train.psv")
    write_source(tmp_path, SINGLE, single("egyptian_arabic", "المكنسة دي كام وات؟"), name="validation.psv")
    write_source(tmp_path, MATCHED, DUPLICATE_CHARGE, name="test.psv")
    output, report = tmp_path / "candidates.json", tmp_path / "report.json"

    with pytest.raises(SystemExit) as stopped:
        main(["--source-dir", str(tmp_path), "--output", str(output), "--report", str(report)])
    assert stopped.value.code == 1
    assert not output.exists() and not report.exists()


@pytest.mark.skipif(not (SOURCE_DIR / "test.psv").exists(), reason="private test drafts are not in this checkout")
def test_authored_tickets_meet_every_quota_without_copying_known_text():
    records = read_all_sources(SOURCE_DIR)
    gold = {record.scenario_id: record.text for record in load_records(GOLD)}
    report = duplicate_report(records, {"development-v1": gold})

    assert quota_errors(records) == []
    assert report["exact"] == [] and report["normalized"] == []
    for split in DRAFTED_SPLITS:
        reasons = {record.review_reason for record in records if record.split is split}
        assert reasons == set(ReviewReason)
