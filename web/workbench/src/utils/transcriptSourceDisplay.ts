/**
 * Build `/api/corpus/text-file` URL. ``shown`` asks for the body with its turn labels written as the
 * speakers are shown: for a plain tab, which uses no offsets. The viewer's own fetch stays stored,
 * since quote highlights are measured on the stored body.
 */
export function corpusTextFileViewUrl(
  corpusRoot: string,
  relpath: string,
  opts: { shown?: boolean } = {},
): string {
  const path = encodeURIComponent(corpusRoot.trim())
  const rel = encodeURIComponent(relpath.trim())
  return `/api/corpus/text-file?path=${path}&relpath=${rel}${opts.shown ? '&shown=1' : ''}`
}
