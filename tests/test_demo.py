import pandas as pd

from freezedesk.demo import Bank, write


def test_demo_bank_matches_real_layout(tmp_path):
    raw = tmp_path / "raw"
    n_tx, n_mule, n_lab = write(Bank(300, 0.08, 1).build(), raw, 0.6, 1)
    assert n_tx > 10_000 and n_mule > 5 and 100 < n_lab < 300
    for f in ["accounts", "accounts-additional", "branch", "customer_account_linkage", "customers",
              "demographics", "product_details", "train_labels", "test_accounts"]:
        assert (raw / f"{f}.parquet").exists(), f
    tx = pd.read_parquet(raw / "transactions")
    assert list(tx.columns) == ["transaction_id", "account_id", "transaction_timestamp", "mcc_code",
                                "channel", "amount", "txn_type", "counterparty_id"]
    assert tx.transaction_id.is_unique and set(tx.txn_type) == {"C", "D"}
    lab = pd.read_parquet(raw / "train_labels.parquet")
    test = pd.read_parquet(raw / "test_accounts.parquet")
    assert not set(lab.account_id) & set(test.account_id)
    assert lab.loc[lab.is_mule == 1, "mule_flag_date"].notna().all()
