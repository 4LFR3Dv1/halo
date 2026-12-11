/* Fingerprint JavaScript syntax independent of whitespace, comments and source positions. */
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const acorn = require(process.argv[2]);

const omitted = new Set(["start", "end", "range", "loc", "raw"]);
const rows = JSON.parse(fs.readFileSync(0, "utf8"));
const output = {};
for (const row of rows) {
  try {
    const tree = acorn.parse(row.code, {ecmaVersion: "latest", sourceType: "module"});
    const canonical = JSON.stringify(tree, (key, value) => omitted.has(key)
      ? undefined
      : typeof value === "bigint" ? {bigint: value.toString()} : value);
    output[row.key] = createHash("sha256").update(canonical).digest("hex");
  } catch (error) {
    if (error.name !== "SyntaxError") throw error;
    output[row.key] = null;
  }
}
process.stdout.write(JSON.stringify(output));
