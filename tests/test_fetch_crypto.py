from fetch_crypto import SOURCES, git_blob_sha1, scamferret_lists, scamweb_key, split_key


def test_blob_sha1_is_what_git_hash_object_prints():
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_split_keys_follow_the_fixed_split_file():
    assert split_key("scam/17") == "17"
    assert split_key("scam/16236_3") == "16236_3"
    assert split_key("benign/17") == "benign_17"


def test_scamweb_rows_key_by_scam_type_and_benign_by_category():
    assert scamweb_key("benign", None) == "benign"
    assert scamweb_key("scam", "Romance Scam") == "Romance Scam"
    assert ("scamweb", scamweb_key("scam", "Online Shopping Scam")) not in SOURCES


def test_scamferret_lists_are_the_eight_crypto_and_investment_folders():
    assert sorted(scamferret_lists()) == sorted(
        f"{s}/{kind}_websites/{category}"
        for s in ("dataset", "dataset_training")
        for kind in ("scam", "legitimate")
        for category in ("cryptocurrency", "investment")
    )
