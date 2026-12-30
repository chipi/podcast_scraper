/**
 * The registered content types the served corpus holds (health ``content_type_info``), present only
 * when an installed extension registers one of them. Podcasts and news are drawn as they always
 * were; every other type takes its names from here.
 */
import { shallowRef } from 'vue'

export interface ContentTypeInfo {
  name: string
  label: string
  card_kind: string
  catalogued: boolean
  searchable: boolean
}

export const BUILT_IN_CONTENT_TYPES: readonly string[] = ['podcast_episode', 'news_article']

export const contentTypeInfo = shallowRef<ContentTypeInfo[]>([])

export function parseContentTypeInfo(value: unknown): ContentTypeInfo[] {
  if (!Array.isArray(value)) return []
  return value.filter(
    (v): v is ContentTypeInfo =>
      !!v && typeof v === 'object' && typeof v.name === 'string' && typeof v.label === 'string',
  )
}

/** Whether ``contentType`` is one an extension adds (not a podcast, news, or unstated). */
export function isExtensionType(contentType: unknown): contentType is string {
  return typeof contentType === 'string' && !!contentType && !BUILT_IN_CONTENT_TYPES.includes(contentType)
}

/** What one item of an extension's type is called: its card kind, ``Item`` when none is known. */
export function itemKindLabel(contentType: string): string {
  const kind = contentTypeInfo.value.find((t) => t.name === contentType)?.card_kind.trim()
  return kind ? kind.charAt(0).toUpperCase() + kind.slice(1).replace(/_/g, ' ') : 'Item'
}

export function contentTypeLabel(contentType: string): string {
  return contentTypeInfo.value.find((t) => t.name === contentType)?.label ?? contentType
}

/** The longest joined type names the legend takes before it says ``Item``. */
const LEGEND_NAMES_MAX = 24

/** The legend's name for the group of extension items: their types' labels while they fit. */
export function itemGroupLabel(): string {
  const names = contentTypeInfo.value
    .filter((t) => isExtensionType(t.name) && t.catalogued)
    .map((t) => t.label)
    .join(', ')
  return names && names.length <= LEGEND_NAMES_MAX ? names : 'Item'
}

/** What a count of listed or drawn items is called: ``episodes`` while the corpus holds no other
 *  type than podcasts and news, else ``items``. */
export function itemNoun(count: number): string {
  const one = contentTypeInfo.value.some((t) => isExtensionType(t.name)) ? 'item' : 'episode'
  return count === 1 ? one : `${one}s`
}
