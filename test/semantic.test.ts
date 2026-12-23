import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, test } from "node:test";
import { main } from "../src/cli.ts";
import { Config, makeRoots, Settings } from "../src/config.ts";
import { formatText, loadDocs, parseQuery, search } from "../src/search.ts";
import * as semantic from "../src/semantic.ts";
import { startServer, warmUp } from "../src/server.ts";
import { capture } from "./cli-helpers.ts";
import { text, tmpDir, write } from "./helpers.ts";

// A stand-in for the model: a vector counts how often a text names each topic, whatever word it uses for it.
const TOPICS = [
  ["trial", "experiment"],
  ["compare", "versus"],
  ["ferry", "boat"],
  ["bread", "loaf"],
];
const { dims, unrelated, same } = semantic.MODEL;

function vectorOf(s: string): Float32Array {
  const counts = TOPICS.map((words) => words.reduce((n, w) => n + s.toLowerCase().split(w).length - 1, 0));
  const length = Math.hypot(...counts) || 1;
  const v = new Float32Array(dims);
  // similarities of the model run from about 0.8 to 0.92: a shared part, and one part for each topic
  const own = Math.sqrt(1 - unrelated);
  v[0] = Math.sqrt(unrelated);
  counts.forEach((n, i) => {
    v[i + 1] = (own * n) / length;
  });
  // a text about none of them is about something of its own
  if (!counts.some(Boolean))
    v[10 + (crypto.createHash("sha256").update(s).digest().readUInt32LE() % (dims - 10))] = own;
  return v;
}

let embedded: string[] = [];
let vault: string;
let config: string;
const real = { ...semantic.plugin };

beforeEach(() => {
  const tmp = tmpDir();
  process.env.XDG_CACHE_HOME = path.join(tmp, "cache");
  vault = path.join(tmp, "vault");
  config = write(path.join(tmp, "config.toml"), `[[roots]]\nname = "vault"\npath = "${vault}"\n`);
  process.env.KURA_CONFIG = config;
  write(
    path.join(vault, "ferry-trial.mdk"),
    "# Ferry trial\n\nIntro.\n\n## Result\n\nThe small boat versus the big one.\n",
  );
  write(path.join(vault, "bread.mdk"), "# Bread\n\nHow long a loaf keeps.\n");
  write(path.join(vault, "words.mdk"), "# Words\n\nA list: ferry, experiment, compare, bread and loaf, versus.\n");
  write(
    path.join(vault, "ticket.mdk"),
    '---\nmeta: "Ticket [ABC-123](https://example.com/abc) / phase 1"\n---\n\n# Plans\n\nNothing yet.\n',
  );
  embedded = [];
  semantic.reset();
  semantic.plugin.installed = () => true;
  semantic.plugin.load = async () => ({
    embed: async (s) => {
      embedded.push(s);
      return vectorOf(s);
    },
  });
});
afterEach(() => {
  Object.assign(semantic.plugin, real);
  semantic.reset();
});

const docs = () => loadDocs(new Config(makeRoots([vault])));
async function find(q: string, limit = 10) {
  const pages = docs();
  const query = parseQuery(q);
  return search(pages, query, limit, await semantic.closeness(pages, query, 100));
}
const listed = async (q: string) => (await find(q)).hits.map((h) => `${h.page.rel}${h.close ? " (close)" : ""}`);

test("a page that says it in other words is found, and marked close", async () => {
  const words = search(docs(), parseQuery("ferry experiment compare"), 10);
  assert.deepEqual(
    words.hits.map((h) => h.page.rel),
    ["words.mdk"],
  );
  const result = await find("ferry experiment compare");
  assert.deepEqual([result.sections, result.pages, result.close], [1, 1, 1]);
  const close = result.hits.find((h) => h.close);
  assert.equal(close?.page.rel, "ferry-trial.mdk");
  assert.deepEqual(close?.section.heading, ["Result"]); // the closest section
  assert.match(close?.snippet ?? "", /The small boat/);
});

test("results rank by words and meaning together", async () => {
  // A page that has the words and is about them comes before one that is only about them.
  write(path.join(vault, "crossing.mdk"), "# Crossing\n\nAn experiment with a boat.\n");
  // A page that has the words but is about something else comes after it.
  write(path.join(vault, "words.mdk"), "# Words\n\nbread loaf bread loaf bread loaf, experiment, boat.\n");
  assert.deepEqual(await listed("boat experiment"), ["crossing.mdk", "ferry-trial.mdk (close)", "words.mdk"]);
  assert.deepEqual(
    search(docs(), parseQuery("boat experiment")).hits.map((h) => h.page.rel),
    ["crossing.mdk", "words.mdk"],
  );
});

test("in an order other than best first, close pages come last", async () => {
  write(path.join(vault, "20200101_words.mdk"), "# Old words\n\nferry experiment compare\n");
  const order = await listed("ferry experiment compare sort:date");
  assert.deepEqual(order, ["words.mdk", "20200101_words.mdk", "ferry-trial.mdk (close)"]);
});

test("filters, phrases, identifiers and -words hold for close pages too", async () => {
  assert.ok((await listed("ferry experiment")).includes("ferry-trial.mdk (close)"));
  assert.ok(!(await listed("ferry experiment tag:x")).length);
  assert.ok(!(await listed('ferry "experiment"')).includes("ferry-trial.mdk (close)"));
  assert.ok(!(await listed("ferry experiment ABC-123")).length); // no page has all three, none is close enough
  assert.ok(!(await listed("ferry experiment -intro")).some((p) => p.startsWith("words.mdk (close)")));
  assert.ok(!(await listed("ferry experiment -trial")).includes("ferry-trial.mdk (close)")); // in its title
  assert.deepEqual(await listed("qwerty"), []); // close to nothing
});

test("parseQuery keeps the words as written, and those that count only as written", () => {
  const q = parseQuery('Cache "Cold Start" useHook ABC-123 -Old tag:x sort:date');
  assert.equal(q.text, "Cache Cold Start useHook ABC-123");
  assert.deepEqual(q.exact, ["cold start", "usehook", "abc-123"]);
});

test("the meta line of a report is searched, and shown when only it matches", async () => {
  semantic.plugin.installed = () => false;
  const { hits } = await find("abc-123");
  assert.deepEqual(
    hits.map((h) => [h.page.rel, h.snippet]),
    [["ticket.mdk", "Ticket ABC-123 / phase 1"]],
  );
  assert.deepEqual(await listed("plans -phase"), []);
});

test("vectors are made once, kept on disk, and made again only for changed sections", async () => {
  await find("ferry experiment");
  const passages = () => embedded.filter((s) => s.startsWith(semantic.MODEL.passage)).length;
  assert.equal(passages(), 5);
  semantic.reset(); // as a new process
  embedded = [];
  await find("ferry experiment");
  assert.equal(passages(), 0);
  write(path.join(vault, "bread.mdk"), "# Bread\n\nHow long a loaf keeps in summer.\n");
  await find("ferry experiment");
  assert.equal(passages(), 1);
  // a record cut short by a crash is made again, the others stay
  const dir = path.join(semantic.dir(), "vectors");
  const file = path.join(dir, fs.readdirSync(dir)[0]);
  fs.truncateSync(file, fs.statSync(file).size - 10);
  semantic.reset();
  embedded = [];
  await find("ferry experiment");
  assert.equal(passages(), 1);
});

test("vectors of texts that are gone are dropped once they are most of the file", async () => {
  const pages = docs();
  await semantic.index(pages);
  const dir = path.join(semantic.dir(), "vectors");
  const file = path.join(dir, fs.readdirSync(dir)[0]);
  const size = fs.statSync(file).size;
  const before = await listed("ferry experiment");
  fs.appendFileSync(file, crypto.randomBytes((size / 5) * 1100));
  // by a run that has read the vectors already, and by a new one
  for (const fresh of [false, true]) {
    if (fresh) semantic.reset();
    write(path.join(vault, "new.mdk"), `# New\n\n${fresh}\n`);
    embedded = [];
    await semantic.index(docs());
    assert.equal(embedded.length, 1);
    assert.equal(fs.statSync(file).size, (size / 5) * (fresh ? 7 : 6));
    assert.deepEqual(await listed("ferry experiment"), before);
  }
});

test("with too many sections to prepare, the search goes by words and says so", async () => {
  const pages = docs();
  let missing = 0;
  const near = await semantic.closeness(pages, parseQuery("ferry"), 2, (n) => {
    missing = n;
  });
  assert.equal(near, null);
  assert.equal(missing, 5);
  assert.deepEqual(semantic.progress(pages), [0, 5]);
  await semantic.index(pages);
  assert.deepEqual(semantic.progress(pages), [5, 5]);
  assert.notEqual(await semantic.closeness(pages, parseQuery("ferry"), 0), null);
});

test("no meaning is looked for in filters alone or in the first letters of a word", async () => {
  await semantic.index(docs());
  for (const q of ["tag:x", "fe", "船"]) assert.equal(await semantic.closeness(docs(), parseQuery(q), 9), null, q);
  for (const q of ["fer", "渡船"]) assert.notEqual(await semantic.closeness(docs(), parseQuery(q), 9), null, q);
});

test("kura search marks close pages, and exits with 0 when only those are listed", async () => {
  const [code, out] = await capture(() => main(["search", "boat", "experiment", "compare"]));
  assert.equal(code, 0);
  assert.match(out, /vault\/ferry-trial\.mdk:5-7 {2}Ferry trial › Result\n {2}[\d-]+ · close · The small boat/);
  assert.match(out, /of 2: 0 sections in 0 pages with every word, 2 pages close in meaning/);
  const [, json] = await capture(() => main(["search", "--json", "ferry experiment compare"]));
  const data = JSON.parse(json);
  assert.equal(data.close, 1);
  assert.deepEqual(data.results.map((r: { path: string; close?: boolean }) => [r.path, r.close]).sort(), [
    ["vault/ferry-trial.mdk", true],
    ["vault/words.mdk", undefined],
  ]);
  const [none] = await capture(() => main(["search", "qwerty"]));
  assert.equal(none, 1);
});

test("a plugin that does not work leaves the search by words", async () => {
  semantic.plugin.load = async () => {
    throw new Error("broken");
  };
  const [code, out, err] = await capture(() => main(["search", "ferry experiment compare"]));
  assert.equal(code, 0);
  assert.match(err, /searching by words only: broken/);
  assert.match(out, /1 of 1 section in 1 page\./);
  assert.equal(
    formatText(search(docs(), parseQuery("qwerty")), 10, new Map())
      .split("\n")[0]
      .slice(0, 6),
    "0 of 0",
  );
});

test("kura semantic says what is prepared, and prepares it", async () => {
  const [, before] = await capture(() => main(["semantic", "status"]));
  assert.match(before, /… vault +0 of 5 sections prepared/);
  const [code, out] = await capture(() => main(["semantic", "index"]));
  assert.equal(code, 0);
  assert.match(out, /preparing the pages: 5 of 5 sections\n {2}✓ vault +5 of 5 sections prepared/);
  const [, removed] = await capture(() => main(["semantic", "remove"]));
  assert.match(removed, /^removed /);
  assert.ok(!fs.existsSync(semantic.dir()));
  semantic.plugin.installed = real.installed;
  const [status, not] = await capture(() => main(["semantic", "status"]));
  assert.equal(status, 1);
  assert.match(not, /not installed/);
});

test("the server searches by meaning once the pages are prepared", async () => {
  const settings = new Settings(config);
  const server = await startServer(settings, "127.0.0.1", 0);
  try {
    const ask = async (q: string) =>
      JSON.parse((await text(server, `/_kura/api/search?q=${encodeURIComponent(q)}`))[1]);
    await warmUp(settings.get());
    const found = await ask("ferry experiment compare");
    assert.equal(found.close, 1);
    assert.deepEqual(found.results.map((r: { path: string; close: boolean }) => [r.path, r.close]).sort(), [
      ["vault/ferry-trial.mdk", true],
      ["vault/words.mdk", false],
    ]);
    // the score, and how much of it is for the meaning: all of it on a close page, the rest is for the words
    for (const r of found.results) {
      assert.ok(r.close ? r.score === r.meaning : r.score > r.meaning, JSON.stringify(r));
      assert.ok(r.meaning > 0);
    }
    assert.equal((await ask("in:vault")).results[0].score, 0); // only filters
    semantic.plugin.installed = () => false;
    const words = await ask("ferry experiment compare");
    assert.equal(words.close, 0);
    assert.ok(words.results[0].score > 0);
    assert.equal(words.results[0].meaning, undefined);
  } finally {
    await server.close();
  }
});

test("a downloaded file is checked, and corrected where the published one is wrong", () => {
  const hash = (b: Uint8Array) => crypto.createHash("sha256").update(b).digest("hex");
  const published = Uint8Array.from([7, 1, 1, 9]);
  const wanted = Uint8Array.from([7, 10, 1, 9]);
  const file = { name: "m", url: "https://example.com/m", size: 4, sha256: hash(published) };
  assert.deepEqual(semantic.checked(file, published), published);
  const fix = { at: [1], from: 1, to: 10, sha256: hash(wanted) };
  assert.deepEqual(semantic.checked({ ...file, fix }, published), wanted);
  assert.throws(() => semantic.checked(file, wanted), /not the file kura expects/);
  assert.throws(() => semantic.checked({ ...file, fix: { ...fix, at: [2] } }, published), /could not be corrected/);
});

test("the stand-in behaves like the model", () => {
  const dot = (a: string, b: string) => vectorOf(a).reduce((s, x, i) => s + x * vectorOf(b)[i], 0);
  assert.ok(Math.abs(dot("ferry", "bread") - unrelated) < 1e-6);
  assert.ok(dot("ferry", "a boat") > same);
});
