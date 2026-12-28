import { complete as exact, retry } from "./rules.ts"

export function accept(written, expected) {
  return exact(written, expected)
}

export const later = (attempt) => retry(attempt)
