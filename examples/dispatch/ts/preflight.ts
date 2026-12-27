import type { Account } from "./account";

/** Preview a debit before sending the batch. */
export function previewDebit(account: Account, count: number): number {
  if (count > account.remaining) throw new Error("ERR_PREVIEW_QUOTA");
  return account.remaining - count;
}
