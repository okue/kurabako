// Search: the pages to search, and what is printed or sent of the results.
//
// Matching and ranking live in assets/rank.js, which the browser runs too (a static build has no server).
// `kura search` keeps the sections of every page in a cache file per root (~/.cache/kura/search), with the mtime
// and size of each file, so a search reads only the files that changed since the last one. kura serve keeps them in
// memory (pageSections through cached()).

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
  anchor,
  type Hit,
  PER_PAGE,
  parseQuery as parse,
  type Query,
  QueryError,
  type Result,
  search,
} from "../assets/rank.js";
import type { Config, Root } from "./config.ts";
import { cached, datesText, files, pageInfo, pageKind } from "./scan.ts";
import { type PageSections, pageSections } from "./sections.ts";
import * as urls from "./urls.ts";
import { expand, isDir, UserError } from "./util.ts";

export { isEmpty } from "../assets/rank.js";
export type { Query, Result };
export { PER_PAGE, search };

// ---------------------------------------------------------------- the pages, cached on disk

/** A page in a root, split into sections. */
export interface Doc extends PageSections {
  root: Root;
  rel: string;
  file: string;
  /** root/rel */
  path: string;
}

/** Bump when pageSections() changes what it returns, so old cache files are read again. */
const CACHE_VERSION = 3;

type Packed = [
  stamp: string,
  kind: PageSections["kind"],
  title: string,
  created: string,
  updated: string,
  mtime: number,
  type: string,
  tags: string[],
  meta: string,
  sections: [number, string[], string, number, number, string][],
];

function pack(stamp: string, d: PageSections): Packed {
  const secs = d.sections.map((s) => [s.level, s.heading, s.id, s.start, s.end, s.text] as Packed[9][number]);
  return [stamp, d.kind, d.title, d.created, d.updated, d.mtime, d.type, d.tags, d.meta, secs];
}

function unpack(p: Packed): PageSections {
  const [, kind, title, created, updated, mtime, type, tags, meta, secs] = p;
  const sections = secs.map(([level, heading, id, start, end, text]) => ({ level, heading, id, start, end, text }));
  return { kind, title, created, updated, mtime, type, tags, meta, sections };
}

export function cacheDir(): string {
  return path.join(expand(process.env.XDG_CACHE_HOME || "~/.cache"), "kura", "search");
}

function cacheFile(root: Root): string {
  const id = crypto.createHash("sha256").update(root.path).digest("hex").slice(0, 16);
  return path.join(cacheDir(), `${id}.json`);
}

function readCache(file: string, root: Root): Map<string, Packed> {
  try {
    const data = JSON.parse(fs.readFileSync(file, "utf8"));
    if (data.version === CACHE_VERSION && data.root === root.path) return new Map(Object.entries(data.files));
  } catch {
    // no cache yet, or a broken one: start over
  }
  return new Map();
}

function writeCache(file: string, root: Root, entries: Map<string, Packed>): void {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(
      tmp,
      JSON.stringify({ version: CACHE_VERSION, root: root.path, files: Object.fromEntries(entries) }),
    );
    fs.renameSync(tmp, file); // another kura reading the cache sees the old file or the new one, never half of it
  } catch {
    // a cache that cannot be written only makes the next search slower
  }
}

/** Every page in the roots, split into sections. Files changed since the last call are read again. */
export function loadDocs(cfg: Config): Doc[] {
  const docs: Doc[] = [];
  for (const root of cfg.roots) {
    const file = cacheFile(root);
    const old = readCache(file, root);
    const fresh = new Map<string, Packed>();
    let changed = false;
    let list: ReturnType<typeof files>;
    try {
      list = files(root);
    } catch {
      continue;
    }
    for (const [p, rel] of list) {
      if (!pageKind(p)) continue;
      try {
        const st = fs.statSync(p, { bigint: true });
        const stamp = `${st.mtimeNs}:${st.size}`;
        let packed = old.get(rel);
        if (!packed || packed[0] !== stamp) {
          packed = pack(stamp, pageSections(p));
          changed = true;
        }
        fresh.set(rel, packed);
        docs.push({ ...unpack(packed), root, rel, file: p, path: `${root.name}/${rel}` });
      } catch {
        // deleted while scanning, or unreadable
      }
    }
    if (changed || fresh.size !== old.size) writeCache(file, root, fresh);
  }
  return docs;
}

/** Every page in the roots, split into sections, from memory: for kura serve. */
export function serverDocs(cfg: Config): Doc[] {
  const docs: Doc[] = [];
  for (const root of cfg.roots) {
    if (!isDir(root.path)) continue;
    for (const [p, rel] of files(root)) {
      if (!pageKind(p)) continue;
      try {
        docs.push({ ...cached("sections", p, pageSections), root, rel, file: p, path: `${root.name}/${rel}` });
      } catch {
        // deleted while scanning
      }
    }
  }
  return docs;
}

/** Read every page once in the background, so the first index and search do not wait and requests are not held up. */
export async function warm(cfg: Config): Promise<void> {
  const pause = () => new Promise((r) => setImmediate(r));
  for (const root of cfg.roots) {
    if (!isDir(root.path)) continue;
    let n = 0;
    for (const [p] of files(root)) {
      if (!pageKind(p)) continue;
      try {
        cached("info", p, pageInfo);
        cached("sections", p, pageSections);
      } catch {
        // deleted meanwhile
      }
      if (++n % 50 === 0) await pause();
    }
  }
}

/** The query, with a mistake in it as a UserError. */
export function parseQuery(q: string): Query {
  try {
    return parse(q);
  } catch (e) {
    if (e instanceof QueryError) throw new UserError(e.message);
    throw e;
  }
}

// ---------------------------------------------------------------- output

const LABEL_MAX = 100;

/** How a page is named in the output: root/path, or a path from here for folders given with --root. */
export function where(doc: Doc, prefixes: Map<Root, string>): string {
  const prefix = prefixes.get(doc.root) ?? doc.root.name;
  return `${prefix}/${doc.rel}`;
}

function label(h: Hit<Doc>): string {
  const parts = Array.from([h.page.title, ...h.section.heading].join(" › "));
  return parts.length > LABEL_MAX ? `${parts.slice(0, LABEL_MAX - 1).join("")}…` : parts.join("");
}

/** Two lines a hit: where it is and its headings, then its dates and a snippet. close: it lacks a word of the query. */
export function formatText(result: Result<Doc>, limit: number, prefixes: Map<Root, string>): string {
  const out: string[] = [];
  for (const h of result.hits) {
    out.push(`${where(h.page, prefixes)}:${h.section.start}-${h.section.end}  ${label(h)}`);
    out.push(`  ${[datesText(h.page), h.close ? "close" : "", h.snippet].filter(Boolean).join(" · ")}`);
  }
  const shown = result.hits.length;
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const total = result.sections + result.close;
  let foot = `${shown} of ${plural(result.sections, "section")} in ${plural(result.pages, "page")}`;
  if (result.close) {
    const words = `${plural(result.sections, "section")} in ${plural(result.pages, "page")} with every word`;
    foot = `${shown} of ${total}: ${words}, ${plural(result.close, "page")} close in meaning`;
  }
  if (result.capped) foot += ` (${PER_PAGE} at most from one page)`;
  if (shown === limit && shown < total) foot += `; more: --limit ${limit * 2}`;
  out.push(`${foot}. Read one: kura show PATH:LINES`);
  return `${out.join("\n")}\n`;
}

export function formatJson(
  result: Result<Doc>,
  query: string,
  prefixes: Map<Root, string>,
  port: number | null,
): string {
  const results = result.hits.map((h) => ({
    path: where(h.page, prefixes),
    file: h.page.file,
    lines: [h.section.start, h.section.end],
    title: h.page.title,
    heading: h.section.heading,
    ...(port === null ? {} : { url: `http://127.0.0.1:${port}${h.page.root.url(h.page.rel)}${anchor(h.section)}` }),
    kind: h.page.kind,
    created: h.page.created,
    updated: h.page.updated,
    type: h.page.type,
    tags: h.page.tags,
    score: Math.round(h.score * 1000) / 1000,
    ...(h.close ? { close: true } : {}),
    snippet: h.snippet,
  }));
  const { sections, pages, close } = result;
  return `${JSON.stringify({ query, sections, pages, close, results })}\n`;
}

/** What the index page shows of a result: the server's search API sends this, and a static build makes it. */
export function apiResult(result: Result<Doc>, q: Query): unknown {
  return {
    terms: q.terms,
    sort: q.sort,
    sections: result.sections,
    pages: result.pages,
    close: result.close,
    capped: result.capped,
    perPage: PER_PAGE,
    results: result.hits.map((h) => ({
      path: h.page.path,
      href: h.page.root.url(h.page.rel) + anchor(h.section),
      title: h.page.title,
      heading: h.section.heading,
      kind: h.page.kind,
      created: h.page.created,
      updated: h.page.updated,
      type: h.page.type,
      tags: h.page.tags,
      score: Math.round(h.score * 1000) / 1000,
      ...(h.meaning === undefined ? {} : { meaning: Math.round(h.meaning * 1000) / 1000 }),
      close: Boolean(h.close),
      snippet: h.snippet,
    })),
  };
}

/**
 * The sections of every page for the search of a static build (_kura/sections.json). Sections are packed as
 * [level, heading, id, start, end, text]; index.js unpacks them for rank.js.
 */
export function staticIndex(cfg: Config): unknown[] {
  return serverDocs(cfg).map((d) => ({
    path: d.path,
    href: urls.url(d.path),
    title: d.title,
    created: d.created,
    updated: d.updated,
    mtime: d.mtime,
    kind: d.kind,
    type: d.type,
    tags: d.tags,
    meta: d.meta,
    sections: d.sections.map((s) => [s.level, s.heading, s.id, s.start, s.end, s.text]),
  }));
}
