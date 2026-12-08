# PaymosPaymentTool & PaymosBalanceTool

Key-scoped CrewAI tools for the [Paymos](https://paymos.io) Merchant API:

- **`PaymosPaymentTool`** (`PAYMOS_PAYMENT_API_KEY` `pk_*` + `PAYMOS_PAYMENT_API_SECRET`): `create_invoice`, `get_invoice`, `list_invoices`, `cancel_invoice`, `create_payment_channel`, `list_payment_channel_deposits`.
- **`PaymosBalanceTool`** (`PAYMOS_PAYOUT_API_KEY` `rk_*` + `PAYMOS_PAYOUT_API_SECRET`, read-only): `get_balances`, `list_withdrawals`, `get_withdrawal`.

Documentation: https://paymos.io/docs/overview | https://paymos.io/docs/server-sdks
