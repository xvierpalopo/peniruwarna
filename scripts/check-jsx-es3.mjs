// ES3 gate for ExtendScript: parse with acorn ecmaVersion 3, then ban ES5+ built-ins
// that ExtendScript (AE 2025) does not provide. Exit 1 on any finding.
import { readFileSync } from "node:fs";
import * as acorn from "acorn";

const RESERVED = "class|default|delete|enum|export|extends|import|super|const|in|new|return|switch|throw|typeof|var|void|while|with|do|if|for|function|null|true|false|catch|finally|case|break|continue|debugger|instanceof|this|try|else";
const BANNED = [
  [/\.(forEach|map|filter|reduce|reduceRight|some|every|lastIndexOf)\s*\(/, "Array ES5 method"],
  [/\bArray\.isArray\b/, "Array.isArray (ES5)"],
  [/\bObject\.(keys|create|defineProperty|freeze|assign|entries|values|getPrototypeOf)\b/, "Object ES5+ API"],
  [/\bJSON\./, "JSON object (absent in AE ExtendScript)"],
  [/\.trim\s*\(/, "String#trim (ES5)"],
  [/\bDate\.now\b/, "Date.now (ES5)"],
  [/\.bind\s*\(/, "Function#bind (ES5)"],
  [/\b(Promise|Symbol|Map|Set|WeakMap|Proxy|Reflect)\b/, "ES6 built-in"],
  [/`/, "template literal"],
  [/\[\s*\w+\s*\]\.indexOf|\w+s\.indexOf\(/, "probable Array#indexOf (ES5)"],
  [new RegExp(`\\.(${RESERVED})\\b`), "reserved word used as property name (ES3)"],
  [new RegExp(`[{,]\\s*(${RESERVED})\\s*:`), "reserved word used as object key (ES3)"],
];

let failed = 0;
for (const file of process.argv.slice(2)) {
  const src = readFileSync(file, "utf8");
  try {
    acorn.parse(src, { ecmaVersion: 3, allowReserved: false, sourceType: "script" });
  } catch (e) {
    console.error(`${file}: ES3 syntax error: ${e.message}`);
    failed++;
    continue;
  }
  // Strip comments and string literals before the built-in scan.
  const code = src
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, " "))
    .replace(/\/\/[^\n]*/g, "")
    .replace(/"(?:[^"\\\n]|\\.)*"/g, '""');
  code.split("\n").forEach((line, i) => {
    for (const [re, why] of BANNED) {
      if (re.test(line)) {
        console.error(`${file}:${i + 1}: ${why}: ${line.trim()}`);
        failed++;
      }
    }
  });
  if (!failed) console.log(`${file}: ES3-safe (acorn ecmaVersion 3 + built-in scan)`);
}
process.exit(failed ? 1 : 0);
