import { describe, expect, it } from "vitest";
import { readMinutes } from "./content";

describe("lesson content", () => {
  it("computes reading time at 220 words a minute, never below 1, without code blocks", () => {
    expect(readMinutes("")).toBe(1);
    expect(readMinutes("word ".repeat(220))).toBe(1);
    expect(readMinutes("word ".repeat(221))).toBe(2);
    expect(readMinutes("word ".repeat(10) + "\n```py\n" + "x = 1\n".repeat(500) + "```\n")).toBe(1);
  });
});
