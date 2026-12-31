// Types of rank.js, for the TypeScript that imports it. Keep in step with rank.js.

export interface RankSection {
  level: number;
  heading: string[];
  id: string;
  start: number;
  end: number;
  text: string;
}

/** A page to search: what rank.js reads of it. Callers may add their own fields; hits hand the page back. */
export interface RankPage {
  /** root/path, for in: and for matching words in the path. */
  path: string;
  title: string;
  /** The days it was written and last changed, as YYYY-MM-DD. */
  created: string;
  updated: string;
  mtime: number;
  type: string;
  tags: string[];
  /** The line under a report's title, as text. */
  meta?: string;
  /** Shared by every copy of the page: fields made from them are kept (see fieldsOf in rank.js). */
  sections: RankSection[];
}

export type Sort = "relevance" | "created" | "created-asc" | "updated" | "updated-asc" | "title";

export interface Query {
  terms: string[];
  /** The terms as written, for matching by meaning. */
  text: string;
  /** The terms that count only as written: phrases and identifiers. */
  exact: string[];
  not: string[];
  tags: string[];
  notTags: string[];
  types: string[];
  notTypes: string[];
  within: string[];
  notWithin: string[];
  after: string;
  before: string;
  updatedAfter: string;
  updatedBefore: string;
  sort: Sort;
}

export interface Hit<P extends RankPage> {
  page: P;
  section: RankSection;
  /** What best first goes by: how well the words match, or with closeness, meaning and words together. */
  score: number;
  /** The part of the score that is for the meaning, with closeness. */
  meaning?: number;
  snippet: string;
  /** Listed because the page is close to the query in meaning: it does not have every word. */
  close?: boolean;
}

/** How close each section of a page is to a query in meaning: 0 (unrelated) to about 1, NaN where unknown. */
export type Closeness<P extends RankPage> = (page: P) => ArrayLike<number> | null;

export interface Result<P extends RankPage> {
  hits: Hit<P>[];
  sections: number;
  pages: number;
  capped: boolean;
  /** Pages listed for their meaning alone, not counted in sections and pages. */
  close: number;
}

export const PER_PAGE: number;
export const SORTS: Sort[];
export class QueryError extends Error {}
export function normalize(s: string): string;
export function parseQuery(q: string): Query;
export function isEmpty(q: Query): boolean;
export function search<P extends RankPage>(
  pages: P[],
  q: Query,
  limit?: number,
  closeness?: Closeness<P> | null,
): Result<P>;
export function anchor(section: RankSection): string;
export function charsBefore(s: string, i: number, n: number): number;
export function charsAfter(s: string, i: number, n: number): number;
export class Field {
  constructor(text: string);
  readonly text: string;
  readonly norm: string;
  readonly aligned: boolean;
  find(term: string, from?: number): number;
  count(term: string, max?: number): number;
}
