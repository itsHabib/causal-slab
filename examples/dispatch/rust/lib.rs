mod account;
use account::Balance;

/// Reserve a batch without underflow.
pub fn reserve_batch(account: &Balance, count: usize) -> Result<usize, &'static str> {
    account.remaining.checked_sub(count).ok_or("ERR_RESERVE")
}
