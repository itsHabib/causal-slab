import assert from "node:assert/strict"
import { describe, it } from "node:test"
import * as gate from "../gate.mjs"

describe("gate", () => {
  it("short reply", () => assert.equal(gate.accept(5, 20), false))
  it("retry limit", () => assert.equal(gate.later(3), false))
})
