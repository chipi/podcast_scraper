<script setup lang="ts">
import { computed, ref } from 'vue'

/**
 * A translated episode's or show's source text, under its English (#2776; the operator
 * 2026-12-10: the original shows in Studio only, Player is English only). Nothing renders for an
 * English item, whose `*_original` fields the server leaves out. A description shows two lines
 * until "Show more", as the show rail's description does (Studio walk finding B, 2026-12-12).
 */
const props = defineProps<{
  title?: string | null
  show?: string | null
  description?: string | null
  showDescription?: string | null
}>()

// Two lines of 10 px text in the narrowest rail hold about this many characters, so a longer
// description may be cut and gets the toggle; a shorter one never is.
const CLAMP_CHARS = 80

const expanded = ref(false)

const parts = computed((): { label: string; text: string; clamp: boolean }[] => {
  const all: [string, string | null | undefined][] = [
    ['Original title', props.title],
    ['Original show name', props.show],
    ['Original description', props.description],
    ['Original show description', props.showDescription],
  ]
  return all
    .map(([label, text]) => ({ label, text: text?.trim() ?? '' }))
    .filter(({ text }) => text)
    .map(({ label, text }) => ({
      label,
      text,
      clamp: label.endsWith('description') && text.length > CLAMP_CHARS,
    }))
})

const clamped = computed(() => parts.value.some((p) => p.clamp))
</script>

<template>
  <p
    v-if="parts.length"
    data-testid="original-text"
    class="mt-0.5 min-w-0 break-words text-[10px] leading-snug text-muted"
  >
    <!-- line-clamp sets its own display; a `block` beside it won and the clamp never applied. -->
    <span
      v-for="({ label, text, clamp }, i) in parts"
      :key="label"
      data-testid="original-text-line"
      :class="clamp && !expanded ? 'line-clamp-2' : 'block'"
      :title="text"
      ><span class="font-medium">{{ label }}:</span> {{ text }}<span v-if="i < parts.length - 1" class="sr-only">;</span></span
    >
    <button
      v-if="clamped"
      type="button"
      class="text-primary hover:underline"
      data-testid="original-text-toggle"
      :aria-expanded="expanded"
      @click.stop="expanded = !expanded"
    >
      {{ expanded ? 'Show less' : 'Show more' }}
    </button>
  </p>
</template>
