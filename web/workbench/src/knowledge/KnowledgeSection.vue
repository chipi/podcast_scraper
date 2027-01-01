<script setup lang="ts">
/** What the datasets say of a thing: its number, meaning, text, and each source with its release. */
import { computed } from 'vue'
import type { NodeDetailContext } from '../extensions'
import { useKnowledgeStore } from '../stores/knowledge'
import { web } from '../utils/webLink'
import { iconCreditOf } from './kinds'
import { sameShown, shownProperties, type ShownProperty } from './properties'

const props = defineProps<{ ctx: NodeDetailContext }>()
const store = useKnowledgeStore()

const thing = computed(() => store.nodes.get(props.ctx.nodeId) ?? null)
const kind = computed(() => (thing.value ? store.kinds[thing.value.entity_type] : undefined))

function text(key: string): string {
  const v = thing.value?.props[key]
  return typeof v === 'string' ? v : ''
}

/** What its sources say of it, by the properties its type declares. The number, its source and
 * the description stand above; a point, the words a statement rests on and ranges have their own places. */
const facts = computed(() =>
  thing.value
    ? shownProperties(store.propertiesOf(thing.value.entity_type), thing.value.props, ['number', 'url', 'description'])
    : [],
)

/**
 * What a statement says of versions. The ranges, the names they hold for and the single versions
 * belong together, and a finding tells them whole against an asset's version: a part of them
 * here would read as the whole.
 */
const OF_VERSIONS = ['versions', 'only_with', 'listed', 'truncated', 'listed_cut']

/** What its sources say of its relationships, for each one that says more than that it holds. */
const said = computed(() => {
  const id = props.ctx.nodeId
  const out: { key: string; words: string; other: string; facts: ShownProperty[] }[] = []
  for (const e of store.edges.values()) {
    if (e.from !== id && e.to !== id) continue
    const other = store.nodes.get(e.from === id ? e.to : e.from)
    const shown = shownProperties(store.propertiesOf(e.type), e.props, OF_VERSIONS)
    if (!other || !shown.length) continue
    out.push({ key: `${e.from} ${e.type} ${e.to}`, words: store.linkLabel(e.type, e.to === id), other: other.label, facts: shown })
  }
  return out
})

const stated = computed(() => store.facts(props.ctx.nodeId))

/** The entities of other datasets this one is joined with, each with the reason in words. */
const same = computed(() =>
  (thing.value?.same ?? []).map((one) => ({
    id: one.id,
    label: one.label,
    datasets: one.datasets.join(', '),
    // What that catalogue says of it and the entity shown above does not: its other catalogue's
    // description and source stand with that catalogue, so they are left out here.
    facts: shownProperties(store.propertiesOf(one.entity_type), one.props, ['number', 'url', 'description']).filter(
      (f) => !facts.value.some((held) => sameShown(held, f)),
    ),
    why: [
      ...new Set(
        one.why.map((w) =>
          w.rule === 'number' ? `the same number, ${w.basis}` : (JOINED_BY[w.rule] ?? `joined by ${w.rule}`),
        ),
      ),
    ].join('; '),
  })),
)

/** Why two entries are shown as one, by the rule that joined them; a number says which. */
const JOINED_BY: Record<string, string> = {
  name: 'the same name',
  person: 'a person joined them',
  declared: 'its module knows them to be one',
  checked: 'a language model read both and called them one',
}

/** Whose picture its icon is: the licence of some asks that it be said where the icon is shown. */
const iconCredit = computed(() => (thing.value ? iconCreditOf(thing.value.id, thing.value.entity_type) : null))

const heldBack = computed(() =>
  (store.left.get(props.ctx.nodeId) ?? []).map(
    (g) => `${g.count} more ${store.kindPlural(g.entity_type)} (${store.linkLabel(g.type, g.way === 'in')})`,
  ),
)
</script>

<template>
  <section v-if="thing" class="space-y-3 text-xs" data-testid="knowledge-section">
    <p class="flex flex-wrap items-center gap-x-2 gap-y-1">
      <span class="font-semibold text-surface-foreground">{{ store.kindLabel(thing.entity_type) }}</span>
      <a
        v-if="text('number') && web(text('url'))"
        :href="web(text('url'))"
        target="_blank"
        rel="noopener noreferrer"
        class="font-mono text-primary underline"
        >{{ text('number') }}</a
      >
      <span v-else-if="text('number')" class="font-mono">{{ text('number') }}</span>
      <span v-if="thing.retired" class="rounded border border-border px-1.5 text-muted">
        Retired by its publisher
      </span>
    </p>
    <p v-if="kind" class="text-muted">{{ kind.definition }}</p>
    <p v-if="text('description')" class="whitespace-pre-line leading-relaxed text-surface-foreground">
      {{ text('description') }}
    </p>
    <dl
      v-if="facts.length"
      class="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 gap-y-1"
      data-testid="knowledge-properties"
    >
      <template v-for="f in facts" :key="f.name">
        <dt class="text-muted">{{ f.label }}</dt>
        <dd class="break-words text-surface-foreground">
          {{ f.text }}
          <template v-for="(l, i) in f.links" :key="l.href">
            <template v-if="i">, </template>
            <a :href="l.href" target="_blank" rel="noopener noreferrer" class="text-primary underline">{{
              l.text
            }}</a>
          </template>
        </dd>
      </template>
    </dl>
    <div v-if="said.length" data-testid="knowledge-said">
      <h4 class="font-semibold text-surface-foreground">What is said of its relationships</h4>
      <ul class="mt-1 divide-y divide-border">
        <li v-for="one in said" :key="one.key" class="space-y-1 py-2">
          <p class="text-surface-foreground">
            {{ one.words }} <span class="font-semibold">{{ one.other }}</span>
          </p>
          <dl class="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 gap-y-0.5">
            <template v-for="f in one.facts" :key="f.name">
              <dt class="text-muted">{{ f.label }}</dt>
              <dd class="break-words text-surface-foreground">
                {{ f.text }}
                <template v-for="(l, i) in f.links" :key="l.href">
                  <template v-if="i">, </template>
                  <a :href="l.href" target="_blank" rel="noopener noreferrer" class="text-primary underline">{{
                    l.text
                  }}</a>
                </template>
              </dd>
            </template>
          </dl>
        </li>
      </ul>
    </div>
    <div v-if="stated.length" data-testid="knowledge-facts">
      <h4 class="font-semibold text-surface-foreground">Facts, and the words they rest on</h4>
      <ul class="mt-1 divide-y divide-border">
        <li v-for="f in stated" :key="f.link + f.other.id" class="space-y-1 py-2">
          <p class="text-surface-foreground">
            {{ f.link }} <span class="font-semibold">{{ f.other.label }}</span>
          </p>
          <figure v-for="p in f.proof" :key="p.document + p.quote" class="space-y-0.5">
            <blockquote class="leading-relaxed text-surface-foreground">“{{ p.quote }}”</blockquote>
            <figcaption class="text-muted">
              <a
                v-if="web(p.url)"
                :href="web(p.url)"
                target="_blank"
                rel="noopener noreferrer"
                class="text-primary underline"
                >{{ p.document }}</a
              >
              <template v-else>{{ p.document }}</template
              ><template v-if="p.date">, {{ p.date }}</template>
            </figcaption>
          </figure>
          <p v-if="f.checked" class="text-muted">{{ f.checked }}</p>
        </li>
      </ul>
    </div>
    <p v-if="heldBack.length" class="text-muted" data-testid="knowledge-held-back">
      Not drawn: {{ heldBack.join('; ') }}.
    </p>
    <div>
      <h4 class="font-semibold text-surface-foreground">According to</h4>
      <ul class="mt-1 space-y-2" data-testid="knowledge-sources">
        <li v-for="s in thing.sources" :key="s.dataset" class="text-muted">
          <a
            v-if="web(s.url)"
            :href="web(s.url)"
            target="_blank"
            rel="noopener noreferrer"
            class="text-primary underline"
            >{{ s.dataset }}</a
          >
          <span v-else class="text-surface-foreground">{{ s.dataset }}</span>
          <span class="block">
            Version {{ s.version }}{{ s.released_at ? `, ${s.released_at}` : '' }}
          </span>
          <span v-if="s.licence" class="block">
            Licence:
            <a
              v-if="web(s.licence_url)"
              :href="web(s.licence_url)"
              target="_blank"
              rel="noopener noreferrer"
              class="underline"
              >{{ s.licence }}</a
            >
            <template v-else>{{ s.licence }}</template>
          </span>
          <span class="block">{{ s.credit }}</span>
          <span v-if="s.condition" class="block font-semibold">{{ s.condition }}</span>
        </li>
      </ul>
    </div>
    <p v-if="iconCredit" class="text-muted" data-testid="knowledge-icon-credit">Icon: {{ iconCredit }}.</p>
    <div v-if="same.length" data-testid="knowledge-same">
      <h4 class="font-semibold text-surface-foreground">One entity in several catalogues</h4>
      <ul class="mt-1 space-y-1">
        <li v-for="one in same" :key="one.id" class="text-muted">
          <span class="text-surface-foreground">{{ one.label }}</span> in {{ one.datasets }}
          <span class="block">Joined by {{ one.why }}.</span>
          <dl v-if="one.facts.length" class="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3">
            <template v-for="f in one.facts" :key="f.name">
              <dt>{{ f.label }}</dt>
              <dd class="break-words text-surface-foreground">
                {{ f.text }}
                <template v-for="(l, i) in f.links" :key="l.href">
                  <template v-if="i">, </template>
                  <a :href="l.href" target="_blank" rel="noopener noreferrer" class="text-primary underline">{{
                    l.text
                  }}</a>
                </template>
              </dd>
            </template>
          </dl>
        </li>
      </ul>
    </div>
  </section>
</template>
