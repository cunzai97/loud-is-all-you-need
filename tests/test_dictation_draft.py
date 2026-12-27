"""Only a verified paste in the intended field can become a replacement."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dictation_draft import DraftRange


def change(text, start=4, kind="insert", path="/edit"):
    field = SimpleNamespace(app=SimpleNamespace(bus_name="app"), path=path)
    return SimpleNamespace(source=field, type="object:text-changed:" + kind,
                           detail1=start, detail2=len(text), any_data=text)


@pytest.mark.parametrize("other", [
    change("原"), change("其他"), change("原稿", kind="delete"), change("原稿", -1)
])
def test_bad_insertion_cannot_be_revalidated(other):
    draft = DraftRange(("app", "/edit"), "原稿", 1)
    draft._changed(other)
    draft._changed(change("原稿"))
    assert draft.invalid and draft.source is None


def test_same_field_change_invalidates_and_closing_releases_listener_once():
    draft = DraftRange(("app", "/edit"), "原稿", 1)
    listener = draft.listener = Mock()
    draft._changed(change("原稿", path="/other"))
    assert draft.source is None and not draft.invalid
    draft._changed(change("原稿"))
    assert (draft.start, draft.end) == (4, 6) and not draft.invalid
    draft._changed(change("新增", 6))
    assert draft.invalid
    draft.close()
    draft.close()
    listener.deregister.assert_called_once_with(draft.event)
    assert draft.expected == "" and draft.source is None


def test_only_replay_edits_confined_to_the_replaced_range():
    draft = DraftRange(("app", "/edit"), "原稿", 1)
    draft._changed(change("原稿"))
    draft.observed = draft.expected
    draft._changed(change("。", 6))
    assert draft.observed == "原稿。"
    draft._changed(change("原稿。", kind="delete"))
    draft._changed(change("修改"))
    draft._changed(change("稿", 6))
    assert draft.observed == "修改稿" and not draft.invalid
    draft._changed(change("前", 3, "delete"))
    assert draft.invalid
