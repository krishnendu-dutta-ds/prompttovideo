"""Duration planning, validation/repair and crossfade timeline tests."""

import pytest

from app import planning


def test_scene_count_scales_with_duration():
    assert planning.plan_scene_count(10) == 3
    assert 6 <= planning.plan_scene_count(30) <= 8
    assert 10 <= planning.plan_scene_count(60) <= 14
    long_count = planning.plan_scene_count(300)
    assert 40 <= long_count <= 70


def test_plan_durations_sums_exactly():
    for total, count in ((10, 3), (30, 7), (60, 12), (300, 55), (7.5, 2)):
        durations = planning.plan_durations(total, count)
        assert len(durations) == count
        assert sum(durations) == pytest.approx(total, abs=0.02)
        assert all(d > 0 for d in durations)


@pytest.mark.parametrize("durations,total", [
    ([4.0, 3.0, 3.0], 10.0),
    ([5.0, 5.0, 4.5, 5.0], 20.0),
    ([10.0] * 12, 120.0),
])
def test_validate_durations_accepts_good_totals(durations, total):
    assert planning.validate_durations(durations, total)


def test_validate_durations_rejects_bad_totals():
    assert not planning.validate_durations([1, 1, 1], 30)
    assert not planning.validate_durations([], 30)


def test_validate_tolerance_is_ten_percent():
    assert planning.validate_durations([10.5], 10.0)      # +5%
    assert planning.validate_durations([9.1], 10.0)       # -9%
    assert not planning.validate_durations([11.5], 10.0)  # +15%


def test_repair_durations_hits_target():
    repaired = planning.repair_durations([1.0, 1.0, 1.0], 30.0)
    assert planning.validate_durations(repaired, 30.0)
    assert sum(repaired) == pytest.approx(30.0, abs=0.1)

    repaired = planning.repair_durations([40.0, 30.0, 25.0], 30.0)
    assert planning.validate_durations(repaired, 30.0)
    assert all(d >= planning.MIN_SCENE_SEC for d in repaired)


def test_repair_leaves_valid_plans_untouched():
    durations = [5.0, 5.0, 5.0]
    assert planning.repair_durations(durations, 15.0) == durations


def test_timeline_overlaps_by_transition():
    durations = [4.0, 4.0, 4.0]
    timeline = planning.compute_timeline(durations, transition=0.5)
    assert [t["start"] for t in timeline] == [0.0, 3.5, 7.0]
    assert planning.timeline_total(durations, 0.5) == pytest.approx(11.0)


def test_zero_transition_is_plain_concat():
    durations = [2.0, 3.0]
    timeline = planning.compute_timeline(durations, transition=0.0)
    assert timeline[1]["start"] == pytest.approx(2.0)
    assert planning.timeline_total(durations, 0.0) == pytest.approx(5.0)


def test_srt_timestamps_and_structure():
    scenes = [
        {"narration": "First line of the story.", "duration_sec": 3.0},
        {"narration": "Second line, still going.", "duration_sec": 3.0},
    ]
    srt = planning.build_srt(scenes, transition=0.5)
    assert "00:00:00,000 --> " in srt
    assert "First line of the story." in srt
    assert "00:00:02,500" in srt  # second scene starts after 3s - 0.5s overlap
    assert srt.startswith("1\n")
    assert "\n\n2\n" in srt


def test_srt_timestamp_formats_hours():
    assert planning.srt_timestamp(3661.5) == "01:01:01,500"
    assert planning.srt_timestamp(0) == "00:00:00,000"


def test_caption_split_respects_length():
    text = "This is a fairly long narration line that should wrap into more than one caption block for readability."
    lines = planning.split_caption(text, max_chars=40)
    assert len(lines) > 1
    assert all(len(line) <= 40 for line in lines)
    assert " ".join(lines) == text


def test_fit_audio_durations_grows_only_when_needed():
    scenes = [{"duration_sec": 3.0}, {"duration_sec": 5.0}]
    out = planning.fit_audio_durations(scenes, [2.0, 7.5], padding=0.35)
    assert out[0] == pytest.approx(3.0)          # narration shorter than slot
    assert out[1] == pytest.approx(7.85)         # narration + padding wins
