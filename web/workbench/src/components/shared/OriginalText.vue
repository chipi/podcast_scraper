<script setup lang="ts">
import { computed } from 'vue'

/**
 * A translated episode's or show's source text, under its English (#2776; the operator
 * 2026-12-10: the original shows in Studio only, Player is English only). Nothing renders for an
 * English item, whose `*_original` fields the server leaves out.
 */
const props = defineProps<{
  title?: string | null
  show?: string | null
  description?: string | null
  showDescription?: string | null
}>()

const parts = computed((): [string, string][] => {
  const all: [string, string | null | undefined][] = [
    ['Original title', props.title],
    ['Original show name', props.show],
    ['Original description', props.description],
    ['Original show description', props.showDescription],
  ]
  return all.map(([label, text]): [string, string] => [label, text?.trim() ?? '']).filter(([, text]) => text)
})
</script>

<template>
  <p
    v-if="parts.length"
    data-testid="original-text"
    class="mt-0.5 min-w-0 break-words text-[10px] leading-snug text-muted"
  >
    <span v-for="([label, text], i) in parts" :key="label" class="block" :class="{ 'line-clamp-2': label.endsWith('description') }" :title="text"
      ><span class="font-medium">{{ label }}:</span> {{ text }}<span v-if="i < parts.length - 1" class="sr-only">;</span></span
    >
  </p>
</template>
