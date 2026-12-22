// Semantic search, an optional plugin: `kura semantic install` puts a small Japanese language model (it knows some
// English too) on this machine, and kura search and kura serve then also find pages that say the same thing in other words.
//
// The model turns a text into a vector; texts close in meaning have vectors that point the same way. Every section
// gets one, made once and kept until its text changes. A search makes one for the query and compares it with all of
// them; assets/rank.js puts that together with the words (closeness in search()).
//
//     ~/.cache/kura/semantic/runtime/    onnxruntime-node and the tokenizer (npm ci, pinned by plugins/semantic)
//     ~/.cache/kura/semantic/model/      the model and its vocabulary, checked against the hashes below
//     ~/.cache/kura/semantic/vectors/    one file per root: records of a text's hash and its vector
//     ~/.cache/kura/semantic/ready.json  written last: without it the plugin counts as not installed
//
// Only the install uses the network. The texts and the queries never leave this machine.

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { type Closeness, charsAfter, type Query, type RankPage, type RankSection } from "../assets/rank.js";
import { expand, isFile, tilde, writeText } from "./util.ts";

/** The plugin cannot be installed or used on this machine. */
export class SemanticError extends Error {}

const HUB = "https://huggingface.co";
const ORIGINAL = `${HUB}/cl-nagoya/ruri-v3-30m/resolve/24899e5de370b56d179604a007c0d727bf144504`;
const CONVERTED = `${HUB}/onnx-community/ruri-v3-30m-ONNX/resolve/1b41a27f31213fc55a9c4653c067770e39406408`;

interface ModelFile {
  name: string;
  url: string;
  /** Of the file as published. */
  sha256: string;
  size: number;
  /** Bytes to correct after the download, and the hash of the result. */
  fix?: { at: number[]; from: number; to: number; sha256: string };
}

/** ruri-v3-30m (Apache-2.0) in half precision, which gives the vectors of the original model. */
export const MODEL = {
  /** Names the vector files too: vectors of different models cannot be compared. */
  id: "ruri-v3-30m-fp16",
  files: [
    {
      name: "model.onnx",
      url: `${CONVERTED}/onnx/model_fp16.onnx`,
      sha256: "6473afcb5a2a31c0b55a0817014371ad594a2b0ec642fa31e79f0f8480ea34ac",
      size: 73_685_007,
      // As published the file does not load: 31 Cast nodes say they cast to float (1), while the graph declares their
      // results as float16 (10). With the nodes corrected, the vectors equal those of the original model.
      fix: {
        at: [
          2985, 10734, 11173, 11311, 11451, 12947, 13086, 21484, 21906, 33011, 33149, 34645, 34784, 43182, 43604, 60015,
          60437, 76849, 77271, 93684, 94106, 110519, 110941, 127358, 127780, 144197, 144619, 161036, 161458, 177875,
          178297,
        ],
        from: 1,
        to: 10,
        sha256: "87d95ddea594b6d81056256c1a669c73c3654457eace17d82dd74eaeddc98ad6",
      },
    },
    {
      name: "tokenizer.json",
      url: `${ORIGINAL}/tokenizer.json`,
      sha256: "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062",
      size: 6_724_873,
    },
    {
      name: "tokenizer_config.json",
      url: `${ORIGINAL}/tokenizer_config.json`,
      sha256: "34004511993472f15c7202074284c57788c161fb6567de164b8e0c0266f155e4",
      size: 3_779,
    },
  ] as ModelFile[],
  /** What the model was trained to see before a query and before a text to find. */
  query: "検索クエリ: ",
  passage: "検索文書: ",
  dims: 256,
  maxTokens: 512,
  maxChars: 3000,
  /** The similarity of texts that have nothing in common, and of a query and a text that answers it. */
  unrelated: 0.8,
  same: 0.92,
};

export function dir(): string {
  return path.join(expand(process.env.XDG_CACHE_HOME || "~/.cache"), "kura", "semantic");
}
const at = (...parts: string[]) => path.join(dir(), ...parts);

// ---------------------------------------------------------------- the model

export interface Embedder {
  /** The vector of a text, of length 1. */
  embed(text: string): Promise<Float32Array>;
}

interface Tensor {
  data: Float32Array;
}
interface Ort {
  Tensor: new (type: "int64", data: BigInt64Array, dims: number[]) => Tensor;
  InferenceSession: {
    create(file: string): Promise<{ run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>> }>;
  };
}
interface Tokenizers {
  Tokenizer: new (vocabulary: unknown, config: unknown) => { encode(text: string): { ids: number[] } };
}

function isInstalled(): boolean {
  try {
    return JSON.parse(fs.readFileSync(at("ready.json"), "utf8")).model === MODEL.id;
  } catch {
    return false;
  }
}

async function loadModel(): Promise<Embedder> {
  const load = createRequire(at("runtime", "package.json"));
  const ort = load("onnxruntime-node") as Ort;
  const { Tokenizer } = load("@huggingface/tokenizers") as Tokenizers;
  const json = (name: string) => JSON.parse(fs.readFileSync(at("model", name), "utf8"));
  const tokenizer = new Tokenizer(json("tokenizer.json"), json("tokenizer_config.json"));
  const session = await ort.InferenceSession.create(at("model", "model.onnx"));
  return {
    async embed(text) {
      let { ids } = tokenizer.encode(text);
      // the last token marks the end of the text
      if (ids.length > MODEL.maxTokens) ids = [...ids.slice(0, MODEL.maxTokens - 1), ids[ids.length - 1]];
      const shape = [1, ids.length];
      const { last_hidden_state: out } = await session.run({
        input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
        attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
      });
      // the mean of the vectors of all tokens
      const v = new Float32Array(MODEL.dims);
      for (let i = 0; i < out.data.length; i++) v[i % MODEL.dims] += out.data[i];
      const length = Math.hypot(...v) || 1;
      return v.map((x) => x / length);
    },
  };
}

/** The installed model. Tests swap these for one of their own. */
export const plugin = { installed: isInstalled, load: loadModel };

let model: Promise<Embedder> | null = null;
let turn: Promise<unknown> = Promise.resolve();

/** Forget the loaded model and the vectors read so far. */
export function reset(): void {
  model = null;
  stores.clear();
  queries.clear();
  prepared = new WeakMap();
}

/** Run fn when what was asked before is done: one text at a time keeps the memory low and the machine usable. */
function inTurn<T>(fn: (m: Embedder) => Promise<T>): Promise<T> {
  const next = turn.then(async () => {
    model ??= plugin.load();
    try {
      return await fn(await model);
    } catch (e) {
      model = null; // try again next time: the plugin may have been installed anew
      throw e;
    }
  });
  turn = next.catch(() => {});
  return next;
}

// ---------------------------------------------------------------- vectors on disk

const KEY_BYTES = 16;
const RECORD = KEY_BYTES + MODEL.dims * 4;

/** Where a vector is: many share the numbers read from the file at once, so each is in memory only once. */
interface Vector {
  numbers: Float32Array;
  start: number;
}

/**
 * The vectors of a root, by the hash of the text they were made of. New ones are appended, so an interrupted run loses
 * nothing, and kura serve and kura search can add to the same file: each reads what the other wrote.
 */
class Store {
  /** Another map once the file was replaced: pages that point at the vectors of the old one look them up again. */
  vectors = new Map<string, Vector>();
  private readonly file: string;
  private read = 0;
  private inode = 0;

  constructor(root: string) {
    const id = crypto.createHash("sha256").update(root).digest("hex").slice(0, 16);
    this.file = at("vectors", `${id}-${MODEL.id}.bin`);
  }

  /** Read the records added since the last call (all of them if the file was replaced). */
  refresh(): void {
    let fd: number;
    try {
      fd = fs.openSync(this.file, "r");
    } catch {
      if (this.read) this.vectors = new Map(); // the plugin was removed
      this.read = 0;
      return;
    }
    try {
      const st = fs.fstatSync(fd);
      if (st.ino !== this.inode || st.size < this.read) {
        if (this.read) this.vectors = new Map();
        this.read = 0;
        this.inode = st.ino;
      }
      const size = Math.floor((st.size - this.read) / RECORD) * RECORD; // a record may be half written
      if (!size) return;
      const data = Buffer.from(new ArrayBuffer(size));
      const numbers = new Float32Array(data.buffer); // the hashes too: a record is a whole number of floats
      fs.readSync(fd, data, 0, size, this.read);
      this.read += size;
      for (let i = 0; i < size; i += RECORD) {
        const key = data.toString("latin1", i, i + KEY_BYTES);
        if (!this.vectors.has(key)) this.vectors.set(key, { numbers, start: (i + KEY_BYTES) / 4 });
      }
    } finally {
      fs.closeSync(fd);
    }
  }

  add(key: string, numbers: Float32Array): void {
    const vector = { numbers, start: 0 };
    this.vectors.set(key, vector);
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    fs.appendFileSync(this.file, Store.record(key, vector));
  }

  private static record(key: string, { numbers, start }: Vector): Buffer {
    const bytes = Buffer.from(numbers.buffer, numbers.byteOffset + start * 4, MODEL.dims * 4);
    return Buffer.concat([Buffer.from(key, "latin1"), bytes]);
  }

  /** Drop the vectors of texts that are gone, once they are most of the file. */
  tidy(alive: Set<string>): void {
    if (this.vectors.size < 2 * alive.size + 1000) return;
    const kept = [...this.vectors].filter(([key]) => alive.has(key));
    const tmp = `${this.file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, Buffer.concat(kept.map(([key, v]) => Store.record(key, v))));
    fs.renameSync(tmp, this.file);
    this.refresh();
  }
}

const stores = new Map<string, Store>();

function storeOf(root: string): Store {
  let s = stores.get(root);
  if (!s) {
    s = new Store(root);
    stores.set(root, s);
  }
  return s;
}

// ---------------------------------------------------------------- pages

/** A page to search: a Doc of search.ts. */
export interface SemanticPage extends RankPage {
  root: { path: string };
}

interface Prepared {
  title: string;
  /** For each section the hash of its text, or "" if it has neither text nor heading. */
  keys: string[];
  /** The vector of each section (null where the key is ""), once all of them are there. */
  vectors: (Vector | null)[] | null;
  /** The map of the store they came from. */
  from: Map<string, Vector> | null;
}

/** By the sections of a page, which are the same array until the file changes. */
let prepared = new WeakMap<RankSection[], Prepared>();

function textOf(title: string, s: RankSection): string {
  const text = `${title} › ${s.heading.join(" › ")}\n${s.text}`;
  return text.slice(0, charsAfter(text, 0, MODEL.maxChars));
}

function prepare(page: SemanticPage): Prepared {
  let p = prepared.get(page.sections);
  if (!p || p.title !== page.title) {
    const keys = page.sections.map((s) => {
      if (!s.text && !s.heading.length) return "";
      return crypto.createHash("sha256").update(textOf(page.title, s)).digest().toString("latin1", 0, KEY_BYTES);
    });
    p = { title: page.title, keys, vectors: null, from: null };
    prepared.set(page.sections, p);
  }
  return p;
}

interface Missing {
  store: Store;
  key: string;
  text: () => string;
}

/** The sections without a vector. Looks up the vectors of the pages that have all of theirs. */
function missingOf(pages: SemanticPage[]): Missing[] {
  const missing: Missing[] = [];
  const refreshed = new Set<Store>();
  for (const page of pages) {
    const p = prepare(page);
    const store = storeOf(page.root.path);
    if (p.vectors && p.from === store.vectors) continue;
    if (!refreshed.has(store)) {
      store.refresh();
      refreshed.add(store);
    }
    const before = missing.length;
    p.keys.forEach((key, i) => {
      if (key && !store.vectors.has(key)) {
        missing.push({ store, key, text: () => MODEL.passage + textOf(page.title, page.sections[i]) });
      }
    });
    p.vectors = missing.length > before ? null : p.keys.map((key) => store.vectors.get(key) ?? null);
    p.from = store.vectors;
  }
  return missing;
}

/** Make the vectors that are missing. onProgress gets how many are done, of how many. */
async function fill(missing: Missing[], onProgress?: (done: number, total: number) => void): Promise<void> {
  let done = 0;
  for (const { store, key, text } of missing) {
    await inTurn(async (m) => {
      if (!store.vectors.has(key)) store.add(key, await m.embed(text())); // another search may have made it meanwhile
    });
    onProgress?.(++done, missing.length);
  }
}

let filling: Promise<void> | null = null;

/** Make every missing vector of the pages. While a run is going on, further calls wait for that one. */
export function index(pages: SemanticPage[], onProgress?: (done: number, total: number) => void): Promise<void> {
  filling ??= (async () => {
    await fill(missingOf(pages), onProgress);
    missingOf(pages);
    const alive = new Map<Store, Set<string>>();
    for (const page of pages) {
      const store = storeOf(page.root.path);
      if (!alive.has(store)) alive.set(store, new Set());
      for (const key of prepare(page).keys) alive.get(store)?.add(key);
    }
    for (const [store, keys] of alive) store.tidy(keys);
    missingOf(pages); // look up the vectors of tidied stores again, so the old ones are let go
  })().finally(() => {
    filling = null;
  });
  return filling;
}

/** How many sections of the pages have a vector, of how many. */
export function progress(pages: SemanticPage[]): [ready: number, total: number] {
  const total = pages.reduce((n, p) => n + prepare(p).keys.filter(Boolean).length, 0);
  return [total - missingOf(pages).length, total];
}

// ---------------------------------------------------------------- searching

const queries = new Map<string, Float32Array>();
const QUERIES_KEPT = 200;

async function queryVector(text: string): Promise<Float32Array> {
  let v = queries.get(text);
  if (!v) {
    v = await inTurn((m) => m.embed(MODEL.query + text));
    if (queries.size >= QUERIES_KEPT) queries.clear();
    queries.set(text, v);
  }
  return v;
}

/** Whether a text says enough to have a meaning: not the first letters of a word still being typed. */
function meansSomething(text: string): boolean {
  return Array.from(text).length >= (/[^\0-\x7f]/.test(text) ? 2 : 3);
}

/** How close each vector is to the query's, from 0 (unrelated) to about 1. The hot loop of a search: keep it plain. */
function similarities(vectors: (Vector | null)[], query: Float32Array): Float64Array {
  const dims = MODEL.dims;
  const scale = 1 / (MODEL.same - MODEL.unrelated);
  const out = new Float64Array(vectors.length).fill(Number.NaN);
  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i];
    if (!v) continue;
    const numbers = v.numbers;
    let dot = 0;
    for (let k = 0, j = v.start; k < dims; k += 4, j += 4) {
      dot +=
        numbers[j] * query[k] +
        numbers[j + 1] * query[k + 1] +
        numbers[j + 2] * query[k + 2] +
        numbers[j + 3] * query[k + 3];
    }
    out[i] = Math.max(0, (dot - MODEL.unrelated) * scale);
  }
  return out;
}

/**
 * How close the sections of the pages are to the query in meaning, for search() in rank.js. null: search by words
 * alone, because the plugin is not installed or too many sections have no vector yet. Up to budget missing vectors are
 * made first; above that, onMissing gets their number.
 */
export async function closeness(
  pages: SemanticPage[],
  q: Query,
  budget: number,
  onMissing: (n: number) => void = () => {},
): Promise<Closeness<SemanticPage> | null> {
  if (!q.terms.length || !meansSomething(q.text) || !plugin.installed()) return null;
  const missing = missingOf(pages);
  if (missing.length > budget) {
    onMissing(missing.length);
    return null;
  }
  if (missing.length) {
    await fill(missing);
    if (missingOf(pages).length) return null; // the plugin was removed meanwhile
  }
  const query = await queryVector(q.text);
  return (page) => {
    const p = prepare(page as SemanticPage);
    return p.vectors && similarities(p.vectors, query);
  };
}

// ---------------------------------------------------------------- install and remove

/** package.json and package-lock.json of the runtime, next to src/ (a clone) or dist/ (the npm package). */
const RUNTIME = fileURLToPath(new URL("../plugins/semantic/", import.meta.url));
const MB = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;
const sha256 = (data: Uint8Array) => crypto.createHash("sha256").update(data).digest("hex");

/** Install the packages the lock file pins, and drop the builds for other systems (most of their size). */
function installRuntime(say: (line: string) => void): void {
  const target = at("runtime");
  const builds = path.join(target, "node_modules", "onnxruntime-node", "bin");
  const mine = path.join(process.platform, process.arch);
  const build = () =>
    (fs.existsSync(builds) ? fs.readdirSync(builds) : []).some((v) => fs.existsSync(path.join(builds, v, mine)));
  const same = (name: string) =>
    isFile(path.join(target, name)) &&
    fs.readFileSync(path.join(target, name)).equals(fs.readFileSync(path.join(RUNTIME, name)));
  const names = ["package.json", "package-lock.json"];
  if (names.every(same) && build()) return;

  say("installing onnxruntime-node, which runs the model (npm)");
  fs.rmSync(target, { recursive: true, force: true });
  fs.mkdirSync(target, { recursive: true });
  for (const name of names) fs.copyFileSync(path.join(RUNTIME, name), path.join(target, name));
  const windows = process.platform === "win32";
  const npm = spawnSync("npm", ["ci", "--ignore-scripts", "--no-audit", "--no-fund"], {
    cwd: target,
    encoding: "utf8",
    shell: windows, // npm is a .cmd file there
  });
  if (npm.error || npm.status !== 0) {
    fs.rmSync(target, { recursive: true, force: true });
    throw new SemanticError(`npm ci failed: ${npm.error?.message ?? npm.stderr.trim()}`);
  }
  if (!build()) {
    fs.rmSync(target, { recursive: true, force: true });
    throw new SemanticError(`onnxruntime-node has no build for ${process.platform} ${process.arch}`);
  }
  for (const v of fs.readdirSync(builds)) {
    for (const platform of fs.readdirSync(path.join(builds, v))) {
      for (const arch of fs.readdirSync(path.join(builds, v, platform))) {
        if (path.join(platform, arch) !== mine) fs.rmSync(path.join(builds, v, platform, arch), { recursive: true });
      }
    }
  }
}

/** The file as kura uses it: checked against its hash, and corrected if it needs that. */
export function checked(file: ModelFile, data: Uint8Array): Uint8Array {
  if (sha256(data) !== file.sha256) throw new SemanticError(`${file.url}: not the file kura expects`);
  if (!file.fix) return data;
  const { at: places, from, to, sha256: wanted } = file.fix;
  const fixed = Uint8Array.from(data);
  for (const i of places) if (fixed[i] === from) fixed[i] = to;
  if (sha256(fixed) !== wanted) throw new SemanticError(`${file.name}: could not be corrected`);
  return fixed;
}

async function downloadModel(say: (line: string) => void): Promise<void> {
  for (const file of MODEL.files) {
    const target = at("model", file.name);
    if (isFile(target) && sha256(fs.readFileSync(target)) === (file.fix?.sha256 ?? file.sha256)) continue;
    say(`downloading ${file.name} (${file.size < 1e6 ? "small" : MB(file.size)}) from huggingface.co`);
    let data: Uint8Array;
    try {
      const res = await fetch(file.url);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      data = new Uint8Array(await res.arrayBuffer());
    } catch (e) {
      throw new SemanticError(`${file.url}: ${(e as Error).message}`);
    }
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(`${target}.tmp`, checked(file, data));
    fs.renameSync(`${target}.tmp`, target);
  }
}

/** Install the runtime and the model, or what is missing of them, and try them. */
export async function install(say: (line: string) => void): Promise<void> {
  fs.mkdirSync(dir(), { recursive: true });
  installRuntime(say);
  await downloadModel(say);
  try {
    await (await loadModel()).embed("test");
  } catch (e) {
    throw new SemanticError(`the model does not run on this machine: ${(e as Error).message}`);
  }
  writeText(at("ready.json"), `${JSON.stringify({ model: MODEL.id })}\n`);
}

/** Remove the plugin with everything it wrote. */
export function remove(): string {
  if (!fs.existsSync(dir())) return "semantic search is not installed";
  fs.rmSync(dir(), { recursive: true, force: true });
  return `removed ${tilde(dir())}`;
}
