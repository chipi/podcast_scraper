/**
 * Title-case each word for display of person / show names that arrive from
 * slugs (e.g. ``first last`` → ``First Last``, ``o'name`` → ``O'Name``).
 * Idempotent for already-cased names ("First Last" stays "First Last").
 */
export function titleCaseWords(s: string | null | undefined): string {
  return (s ?? '').replace(/(^|[^\p{L}\p{N}])(\p{L})/gu, (_m, sep, ch) => sep + ch.toUpperCase())
}
