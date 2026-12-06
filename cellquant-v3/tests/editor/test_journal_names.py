"""Which file names count as a login's journal of a mask (``journals_for``).

The Rust editor names a journal ``<mask file>.<login tag>.cqj``. A tag longer
than 64 characters is shortened to ``<prefix>~<16 hex digits>``
(``journal.rs`` ``login_tag``); both forms must be found.
"""
from __future__ import annotations

from cellquant.editor.stale import journals_for


def _touch(folder, name):
    (folder / name).write_bytes(b"")
    return folder / name


def test_plain_shortened_and_tagless_journals_are_found(tmp_path):
    mask = tmp_path / "A1_masks.npy"
    edits = tmp_path / ".edits"
    edits.mkdir()
    plain = _touch(edits, "A1_masks.npy.%42ob.cqj")
    tagless = _touch(edits, "A1_masks.npy.cqj")
    shortened = _touch(edits, "A1_masks.npy." + "%C3%96" * 7 + "~0123456789abcdef.cqj")
    assert journals_for(mask) == sorted([plain, tagless, shortened])


def test_other_masks_and_malformed_tags_are_not_journals(tmp_path):
    mask = tmp_path / "A1_masks.npy"
    edits = tmp_path / ".edits"
    edits.mkdir()
    _touch(edits, "A1_masks.npy.more.bob.cqj")        # another mask's journal
    _touch(edits, "A1_masks.npy.bob~12.cqj")          # hash too short
    _touch(edits, "A1_masks.npy.bob~0123456789ABCDEF.cqj")  # Rust writes lower case
    _touch(edits, "A1_masks.npy.~0123456789abcdef~0123456789abcdef.cqj")
    assert journals_for(mask) == []
