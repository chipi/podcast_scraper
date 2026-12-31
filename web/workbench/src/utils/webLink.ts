/** Only an http(s) address is offered as a link: the text comes from a file or another's data. */
export function web(url: string | null | undefined): string {
  return url && /^https?:\/\//i.test(url) ? url : ''
}
