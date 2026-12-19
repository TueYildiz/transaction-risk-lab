import pandas as pd
import pytest

from src.policy_diagnostic import split_policy_period


def test_policy_blocks_are_ordered_complete_and_preserve_timestamp_ties():
    rows = pd.DataFrame({
        "TransactionID": [7, 2, 5, 1, 8, 3, 4, 6, 9],
        "TransactionDT": [30, 10, 20, 10, 30, 10, 10, 20, 40],
    })
    blocks = split_policy_period(rows)
    assert {name: len(block) for name, block in blocks.items()} == {
        "early": 4, "middle": 4, "late": 1,
    }
    assert blocks["early"]["TransactionID"].tolist() == [1, 2, 3, 4]
    assert blocks["early"]["TransactionDT"].max() < blocks["middle"]["TransactionDT"].min()
    assert blocks["middle"]["TransactionDT"].max() < blocks["late"]["TransactionDT"].min()
    combined = pd.concat(blocks.values(), ignore_index=True)
    assert combined["TransactionID"].is_unique
    assert set(combined["TransactionID"]) == set(rows["TransactionID"])


def test_policy_blocks_reject_a_period_with_no_valid_time_separation():
    rows = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [10, 10, 10]})
    with pytest.raises(ValueError, match="three non-empty blocks"):
        split_policy_period(rows)
