"""Column mapping for the RBIH NFPC tables.

The names below are placeholders until we see the real files
(run inspect_data). Only this file should need editing.
"""
TX_FILE = "transaction"          # filename stem (csv or parquet)
LABEL_FILE = "account"           # table holding the mule label

TX = {
    "account": "account_id",
    "counterparty": "counterparty_id",
    "amount": "amount",
    "time": "transaction_timestamp",
    "direction": "txn_type",       # C / D (confirmed)
    "channel": "channel",          # UPC, UPD, CHQ ... (codes being mapped)
    "mcc": "mcc_code",
}
CREDIT_VALUES = {"C", "CR", "CREDIT"}
CASH_CHANNELS = {"ATM", "CASH", "CASH_WITHDRAWAL"}

LABEL = {"account": "account_id", "target": "is_mule", "split_time": "account_open_date"}
