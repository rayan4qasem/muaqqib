from muaqqib import arabic


def test_every_exported_name_exists() -> None:
    for name in arabic.__all__:
        assert hasattr(arabic, name), name
