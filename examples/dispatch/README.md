# A batch was refused

A dispatcher sees an ERR_QUOTA response after submitting jobs. Find the check that rejected the request and the definition of the account it examined.

## Insufficient allowance

Inspect the function named `check_quota` before retrying a smaller batch. A positive amount must fit the remaining allowance.

## Empty batch

If `send_batch` received no jobs, correct the input before retrying.
