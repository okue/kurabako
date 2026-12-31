// Matching and ranking sections: the same code for `kura search`, the server's search API and the search of a
// static build, which runs it in the browser. Plain JavaScript without Node: keep it that way. Types: rank.d.ts.
//
// Every section is matched as text: a word of the query must appear in the section (its body or its headings) or in
// its page (title, path, tags, type and the meta line of a report). Japanese and other text without spaces matches anywhere; a word that starts
// with a letter or digit must start a word in the text ("cach" finds "cache", not "ocache"). Sections that contain
// every word are ranked with BM25F: the title, headings, tags and path count more than the body, and only the body
// is weighed against its length, so a short section does not win on its title alone.
//
// With the semantic plugin (src/semantic.ts), search() also gets how close each section is to the query in meaning.
// It then ranks by both, and lists pages that are close in meaning without having every word.

/** The filters that take a date → their key in the query. after: and before: go by the day a page was written. */
const DATES = { after: "after", before: "before", "updated-after": "updatedAfter", "updated-before": "updatedBefore" };
const FILTERS = ["tag", "type", "in", ...Object.keys(DATES), "sort"];
/** The orders sort: takes. The first is the default; created and updated are newest first. */
export const SORTS = ["relevance", "created", "created-asc", "updated", "updated-asc", "title"];
const TOKEN = new RegExp(`(-?)(?:(${FILTERS.join("|")}):)?(?:"([^"]*)"?|(\\S+))`, "gu");
const DATE = /^\d{4}(?:-\d{2}(?:-\d{2})?)?$/;
/** Numbers and identifiers (ABC-123, cache_dir, useHook): only a page that has them as written can be meant. */
const IDENTIFIER = /[\p{Nd}_]|\p{Ll}\p{Lu}/u;
const SPACES = /\s+/gu;

/** NFKC, lower case, whitespace runs as one space: full-width and half-width letters and digits match alike. */
export function normalize(s) {
  return s.normalize("NFKC").toLowerCase().replace(SPACES, " ").trim();
}

export class QueryError extends Error {}

export function parseQuery(q) {
  const query = {
    terms: [],
    text: "", // the terms as written, for matching by meaning
    exact: [], // the terms that count only as written: phrases and identifiers
    not: [],
    tags: [],
    notTags: [],
    types: [],
    notTypes: [],
    within: [],
    notWithin: [],
    after: "",
    before: "",
    updatedAfter: "",
    updatedBefore: "",
    sort: SORTS[0],
  };
  const written = [];
  for (const m of q.matchAll(TOKEN)) {
    const [, minus, filter, quoted, bare] = m;
    const raw = quoted ?? bare ?? "";
    const value = normalize(raw);
    if (!value || value === "-") continue;
    const neg = minus === "-";
    if (filter in DATES) {
      if (!DATE.test(value)) throw new QueryError(`${filter}: wants a date like 2026-12-01, not ${value}`);
      query[DATES[filter]] = value;
    } else if (filter === "sort") {
      const sort = value.replace(/^date(?=$|-asc$)/, "created"); // its name before created and updated were told apart
      if (!SORTS.includes(sort)) throw new QueryError(`sort: wants one of ${SORTS.join(", ")}, not ${value}`);
      query.sort = sort; // the last one counts
    } else if (filter === "tag") {
      (neg ? query.notTags : query.tags).push(value.replace(/^#/, ""));
    } else if (filter === "type") {
      (neg ? query.notTypes : query.types).push(value);
    } else if (filter === "in") {
      (neg ? query.notWithin : query.within).push(value.replace(/^\/+/, ""));
    } else if (neg) {
      query.not.push(value);
    } else {
      query.terms.push(value);
      written.push(raw);
      if (quoted !== undefined || IDENTIFIER.test(raw)) query.exact.push(value);
    }
  }
  query.text = written.join(" ").normalize("NFKC").trim();
  return query;
}

/** Whether the query asks for anything: words, or a filter (sort: alone asks for nothing). */
export function isEmpty(q) {
  return ![
    q.terms,
    q.not,
    q.tags,
    q.notTags,
    q.types,
    q.notTypes,
    q.within,
    q.notWithin,
    [q.after, q.before, q.updatedAfter, q.updatedBefore].filter(Boolean),
  ].some((list) => list.length);
}

function hasTag(page, tag) {
  return page.tags.some((t) => {
    const n = normalize(t).replace(/^#/, "");
    return n === tag || n.startsWith(`${tag}/`);
  });
}

/** Whether the page is in the folder w: root/folder, or a folder of any root. */
function within(where, w) {
  const dir = w.endsWith("/") ? w : `${w}/`;
  const rel = where.slice(where.indexOf("/") + 1);
  return where === w || where.startsWith(dir) || rel.startsWith(dir);
}

function keep(page, q) {
  const where = normalize(page.path);
  const type = normalize(page.type);
  return (
    q.tags.every((t) => hasTag(page, t)) &&
    !q.notTags.some((t) => hasTag(page, t)) &&
    (!q.types.length || q.types.includes(type)) &&
    !q.notTypes.includes(type) &&
    (!q.within.length || q.within.some((w) => within(where, w))) &&
    !q.notWithin.some((w) => within(where, w)) &&
    (!q.after || page.created >= q.after) &&
    (!q.before || page.created < q.before) &&
    (!q.updatedAfter || page.updated >= q.updatedAfter) &&
    (!q.updatedBefore || page.updated < q.updatedBefore)
  );
}

// ---------------------------------------------------------------- text fields

const isAlnum = (c) => (c >= 0x30 && c <= 0x39) || (c >= 0x61 && c <= 0x7a); // after toLowerCase
const isUpper = (c) => c >= 0x41 && c <= 0x5a;
const isLower = (c) => c >= 0x61 && c <= 0x7a;

/** A field of a page or a section, as written (NFKC) and normalized. */
export class Field {
  constructor(text) {
    this.text = text.normalize("NFKC");
    this.norm = this.text.toLowerCase();
    /** Whether positions in norm are positions in text (lower case rarely changes the length). */
    this.aligned = this.norm.length === this.text.length;
  }

  /** Where term starts in the text, or -1. A term that starts with a letter or digit must start a word. */
  find(term, from = 0) {
    const word = isAlnum(term.charCodeAt(0));
    for (let i = this.norm.indexOf(term, from); i >= 0; i = this.norm.indexOf(term, i + 1)) {
      if (!word || i === 0 || !isAlnum(this.norm.charCodeAt(i - 1))) return i;
      // camelCase: "Hook" in "useHook" starts a word
      if (this.aligned && isLower(this.text.charCodeAt(i - 1)) && isUpper(this.text.charCodeAt(i))) return i;
    }
    return -1;
  }

  count(term, max = 50) {
    let n = 0;
    for (let i = this.find(term); i >= 0 && n < max; i = this.find(term, i + 1)) n++;
    return n;
  }
}

// A server searches the same pages again and again: their fields are made once. Sections are kept by the caller
// for as long as their file does not change, and every copy of a page shares its sections array.
const sectionFields = new WeakMap();
const pageFields = new WeakMap();

function fieldsOf(section) {
  let f = sectionFields.get(section);
  if (!f) {
    f = { heading: new Field(section.heading.join(" › ")), body: new Field(section.text) };
    sectionFields.set(section, f);
  }
  return f;
}

function fieldsOfPage(page) {
  const from = { title: page.title, path: page.path, tags: [...page.tags, page.type].join(" "), meta: page.meta ?? "" };
  let f = pageFields.get(page.sections);
  if (!f || Object.keys(from).some((k) => f.from[k] !== from[k])) {
    f = { from };
    for (const k of Object.keys(from)) f[k] = new Field(from[k]);
    pageFields.set(page.sections, f);
  }
  return f;
}

// ---------------------------------------------------------------- ranking

/** How much a match counts in each field. */
const WEIGHTS = { title: 4, heading: 3, tags: 2, path: 2, meta: 2, body: 1 };
const K1 = 1.2;
const B = 0.75;
/** At most this many sections of one page are listed, so one long page does not fill the results. */
export const PER_PAGE = 3;

/**
 * Matching by meaning, tuned on a set of real queries. Closeness runs from 0 (unrelated) to about 1. A result ranks by
 * its page's closeness plus words × its share of the best word score. Pages without every word are listed from min on,
 * at most pages of them.
 */
const CLOSE = { min: 0.325, pages: 10, words: 0.5, top: 3 };

const isHigh = (c) => c >= 0xd800 && c <= 0xdbff;
const isLow = (c) => c >= 0xdc00 && c <= 0xdfff;

/** The index n characters (code points) before i in s. */
export function charsBefore(s, i, n) {
  for (; n > 0 && i > 0; n--) i -= i >= 2 && isLow(s.charCodeAt(i - 1)) && isHigh(s.charCodeAt(i - 2)) ? 2 : 1;
  return i;
}

/** The index n characters (code points) after i in s. */
export function charsAfter(s, i, n) {
  for (; n > 0 && i < s.length; n--) i += isHigh(s.charCodeAt(i)) && isLow(s.charCodeAt(i + 1)) ? 2 : 1;
  return i;
}

const SNIPPET_BEFORE = 20;
const SNIPPET_AFTER = 60;

/** Up to 80 characters of the body around the first match of term (or its start), with … where it was cut. */
function snippet(body, term) {
  const text = body.aligned ? body.text : body.norm;
  const at = term === null ? -1 : body.find(term);
  const end = charsAfter(text, Math.max(at, 0), at < 0 ? SNIPPET_BEFORE + SNIPPET_AFTER : SNIPPET_AFTER);
  // near the end of the text, the characters not used after the match go before it
  const unused = at < 0 ? 0 : SNIPPET_AFTER - Array.from(text.slice(at, end)).length;
  let start = at < 0 ? 0 : charsBefore(text, at, SNIPPET_BEFORE + unused);
  // do not start in the middle of an English word
  if (start > 0 && /\w/.test(text[start - 1]) && /\w/.test(text[start])) {
    const space = text.indexOf(" ", start);
    if (space >= 0 && space < at) start = space + 1;
  }
  return (start ? "…" : "") + text.slice(start, end) + (end < text.length ? "…" : "");
}

const byText = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const newestBy = (day) => (a, b) => byText(b.page[day], a.page[day]) || b.page.mtime - a.page.mtime;
const newest = newestBy("created");
const latest = newestBy("updated");
const titles = new Intl.Collator(undefined, { numeric: true });
/** The orders of pages. Each ends with the path, so the sections of one page stay together. */
const PAGE_ORDERS = {
  created: (a, b) => newest(a, b) || byText(a.page.path, b.page.path),
  "created-asc": (a, b) => newest(b, a) || byText(a.page.path, b.page.path),
  updated: (a, b) => latest(a, b) || byText(a.page.path, b.page.path),
  "updated-asc": (a, b) => latest(b, a) || byText(a.page.path, b.page.path),
  title: (a, b) => titles.compare(a.page.title, b.page.title) || newest(a, b) || byText(a.page.path, b.page.path),
};

const PAGE_FIELDS = ["title", "path", "tags", "meta"];
const inPage = (pf, t) => PAGE_FIELDS.some((k) => pf[k].find(t) >= 0);
const inSection = ({ heading, body }, t) => heading.find(t) >= 0 || body.find(t) >= 0;

/** How close a page is: the mean of its closest sections, and the closest one, leaving out those with a -word. */
function closestOf(page, near, q) {
  if (q.not.some((t) => inPage(fieldsOfPage(page), t))) return null;
  const top = []; // the closest, best first: a page can have hundreds of sections, so they are not all sorted
  let section = null;
  let nearest = -1;
  for (let i = 0; i < near.length; i++) {
    const n = near[i];
    if (Number.isNaN(n) || (q.not.length && q.not.some((t) => inSection(fieldsOf(page.sections[i]), t)))) continue;
    if (n > nearest && page.sections[i].text) {
      nearest = n;
      section = page.sections[i];
    }
    if (top.length === CLOSE.top && n <= top[top.length - 1]) continue;
    let at = top.length;
    while (at > 0 && top[at - 1] < n) at--;
    top.splice(at, 0, n);
    top.length = Math.min(top.length, CLOSE.top);
  }
  return section && { score: top.reduce((sum, n) => sum + n, 0) / top.length, section };
}

/** The pages closest in meaning among those that have the terms that count only as written, one section of each. */
function closePages(closest, q) {
  const hits = [];
  const ordered = [...closest].filter(([, c]) => c.score >= CLOSE.min).sort((a, b) => b[1].score - a[1].score);
  for (const [page, { score, section }] of ordered) {
    if (hits.length === CLOSE.pages) break;
    const has = (t) => inPage(fieldsOfPage(page), t) || page.sections.some((s) => inSection(fieldsOf(s), t));
    if (!q.exact.every(has)) continue;
    const { body } = fieldsOf(section);
    const shown = q.terms.find((t) => body.find(t) >= 0) ?? null;
    hits.push({ page, section, score, meaning: score, snippet: snippet(body, shown), close: true });
  }
  return hits;
}

/**
 * The sections of pages that match q, in the order q.sort names (best first unless it says otherwise), at most limit
 * of them. In every order, the sections listed of one page are its best ones.
 *
 * closeness(page) gives how close each of its sections is to q in meaning (NaN: unknown), or null. With it, results
 * rank by words and meaning together, and pages close in meaning are listed too (hits with close: true). An order
 * other than best first says nothing about how well a page fits, so there they come last.
 */
export function search(pages, q, limit = 10, closeness = null) {
  const kept = pages.filter((p) => keep(p, q));
  const pageOrder = PAGE_ORDERS[q.sort];

  // Only filters: the pages, newest first unless q.sort says otherwise, each by its first section.
  if (!q.terms.length) {
    const hits = kept
      .filter((p) => p.sections.length)
      .map((page) => {
        const section = page.sections[0];
        return { page, section, score: 0, snippet: snippet(fieldsOf(section).body, null) };
      })
      .filter((h) => !q.not.some((t) => fieldsOf(h.section).body.find(t) >= 0))
      .sort(pageOrder ?? newest);
    return { hits: hits.slice(0, limit), sections: hits.length, pages: hits.length, capped: false, close: 0 };
  }

  // Count every term in every field of every section: BM25 needs, for each term, how many sections contain it.
  const df = new Array(q.terms.length).fill(0);
  let total = 0;
  let totalLength = 0;
  const matches = [];
  for (const page of kept) {
    const pf = fieldsOfPage(page);
    const pageTf = q.terms.map((t) => PAGE_FIELDS.reduce((sum, k) => sum + WEIGHTS[k] * pf[k].count(t), 0));
    const pageNot = q.not.some((t) => inPage(pf, t));
    for (const section of page.sections) {
      total += 1;
      totalLength += section.text.length;
      const { heading, body } = fieldsOf(section);
      let all = true;
      const around = [];
      const inBody = [];
      q.terms.forEach((t, i) => {
        const a = pageTf[i] + WEIGHTS.heading * heading.count(t);
        const b = body.count(t);
        if (a + b > 0) df[i] += 1;
        else all = false;
        around.push(a);
        inBody.push(b);
      });
      // A heading with nothing under it but more headings: its subsections carry its heading and are listed instead.
      if (!all || pageNot || !section.text) continue;
      if (q.not.some((t) => inSection({ heading, body }, t))) continue;
      matches.push({ page, section, body, heading, around, inBody });
    }
  }

  const average = totalLength / Math.max(total, 1) || 1;
  const idf = df.map((n) => Math.log(1 + (total - n + 0.5) / (n + 0.5)));
  const ranked = matches.map(({ page, section, body, heading, around, inBody }) => {
    const lengthNorm = 1 - B + (B * section.text.length) / average;
    const score = around.reduce((sum, a, i) => {
      const f = a + (WEIGHTS.body * inBody[i]) / lengthNorm;
      return sum + (idf[i] * f * (K1 + 1)) / (f + K1);
    }, 0);
    // The snippet shows the rarest term that is in the body.
    let best = null;
    inBody.forEach((n, i) => {
      if (n && (best === null || idf[i] > idf[best])) best = i;
    });
    const onlyPage = best === null && q.terms.every((t) => heading.find(t) < 0);
    // A word that is only in the meta line would not show anywhere else in the result.
    const { meta } = fieldsOfPage(page);
    const inMeta = onlyPage && q.terms.find((t) => meta.find(t) >= 0);
    const text = inMeta ? snippet(meta, inMeta) : snippet(body, best === null ? null : q.terms[best]);
    return { page, section, score, snippet: text, onlyPage };
  });

  let close = [];
  if (closeness) {
    const closest = new Map();
    for (const page of kept) {
      const near = closeness(page);
      const c = near && closestOf(page, near, q);
      if (c) closest.set(page, c);
    }
    const top = ranked.reduce((max, h) => Math.max(max, h.score), 0) || 1;
    for (const h of ranked) {
      h.meaning = closest.get(h.page)?.score ?? 0;
      h.score = h.meaning + (CLOSE.words * h.score) / top;
    }
    for (const h of ranked) closest.delete(h.page); // it is listed for its words
    close = closePages(closest, q);
  }
  const best = (a, b) => b.score - a.score || newest(a, b) || a.section.start - b.section.start;
  ranked.sort(pageOrder ? (a, b) => pageOrder(a, b) || best(a, b) : best);

  // Sections that match only through the page (its title, tags or path) are all alike: list the first one.
  const seen = new Set();
  const listed = ranked.filter((h) => {
    if (!h.onlyPage) return true;
    if (seen.has(h.page.sections)) return false;
    seen.add(h.page.sections);
    return true;
  });
  const perPage = new Map();
  const all = [];
  for (const { onlyPage: _, ...h } of listed) {
    const n = perPage.get(h.page.sections) ?? 0;
    perPage.set(h.page.sections, n + 1);
    if (n < PER_PAGE) all.push(h);
  }
  all.push(...close);
  if (close.length && !pageOrder) all.sort(best);
  const capped = [...perPage.values()].some((n) => n > PER_PAGE);
  return { hits: all.slice(0, limit), sections: listed.length, pages: perPage.size, capped, close: close.length };
}

/**
 * The part of a URL after the page that jumps to a section: #id, or for a heading without an id a text fragment
 * (#:~:text=...), which browsers scroll to. "" for the top of the page.
 */
export function anchor(section) {
  if (section.id) return `#${encodeURIComponent(section.id)}`;
  const heading = section.heading[section.heading.length - 1];
  if (!heading) return "";
  // in a text fragment, - , and & have a meaning of their own
  return `#:~:text=${encodeURIComponent(heading).replace(/-/g, "%2D").replace(/,/g, "%2C")}`;
}
