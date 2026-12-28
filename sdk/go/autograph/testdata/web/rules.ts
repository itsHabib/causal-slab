export function complete(written: number, expected: number): boolean {
  return written === expected
}

export const retry = (attempt: number): boolean => attempt < 3
