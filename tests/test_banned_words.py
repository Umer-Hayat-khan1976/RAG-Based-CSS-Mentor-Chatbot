import pytest

from security.banned_word_filter import BannedWordFilter, parse_banned_terms


@pytest.fixture
def banned(tmp_path):
    path = tmp_path / "banned.txt"
    path.write_text("# comment\n\nass\nbad phrase\nIdiot\n", encoding="utf-8")
    return BannedWordFilter(path)


def test_parse_ignores_comments_and_blanks():
    assert parse_banned_terms("# x\n\n Foo  Bar \nbaz\n") == ["foo bar", "baz"]


def test_case_insensitive(banned):
    assert banned.contains_banned("You are an IDIOT")


def test_whole_word_only(banned):
    assert not banned.contains_banned("This class is a classic assessment")
    assert banned.contains_banned("what an ass!")


def test_phrase_and_whitespace_and_punctuation(banned):
    assert banned.contains_banned("That is a BAD    phrase, really.")
    assert not banned.contains_banned("a bad day and a nice phrase")


def test_missing_file_means_nothing_banned(tmp_path):
    assert not BannedWordFilter(tmp_path / "nope.txt").contains_banned("anything idiot")


def test_file_changes_are_picked_up(tmp_path):
    path = tmp_path / "b.txt"
    path.write_text("alpha\n", encoding="utf-8")
    flt = BannedWordFilter(path)
    assert not flt.contains_banned("beta")
    import os, time

    path.write_text("alpha\nbeta\n", encoding="utf-8")
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert flt.contains_banned("beta")
