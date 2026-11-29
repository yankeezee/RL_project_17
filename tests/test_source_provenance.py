from provenance import file_sha256, source_sha256


def test_source_identity_survives_git_line_ending_conversion(tmp_path):
    a, b = tmp_path/"lf.py", tmp_path/"crlf.py"
    a.write_bytes(b"value = 1\nprint(value)\n")
    b.write_bytes(b"value = 1\r\nprint(value)\r\n")
    assert file_sha256(a) != file_sha256(b)
    assert source_sha256(a) == source_sha256(b)


def test_meaningful_source_change_changes_fingerprint(tmp_path):
    a, b = tmp_path/"a.py", tmp_path/"b.py"
    a.write_bytes(b"value = 1\n")
    b.write_bytes(b"value = 2\n")
    assert source_sha256(a) != source_sha256(b)
