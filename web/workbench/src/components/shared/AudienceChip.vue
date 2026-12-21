<script setup lang="ts">
/**
 * Audience (RFC-138 §6.1 (d)): narrow a list or a search to the shows in review, or to the
 * published ones. The server narrows for an admin only and ignores the parameter for anyone else,
 * so the chip is the operator's alone: auth off (the tailnet operator serve, which reads as the
 * admin) or a signed-in admin, App.vue's operator gate.
 */
import { computed } from 'vue'
import type { AudienceFilter } from '../../api/corpusLibraryApi'
import { useAuthStore } from '../../stores/auth'

defineProps<{ modelValue: AudienceFilter; testid: string }>()
const emit = defineEmits<{ (e: 'update:modelValue', v: AudienceFilter): void }>()

const auth = useAuthStore()
const shown = computed(() => !auth.enabled || auth.isAdmin)

const OPTIONS: ReadonlyArray<{ value: AudienceFilter; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'review', label: 'In review' },
  { value: 'public', label: 'Published' },
]
</script>

<template>
  <div
    v-if="shown"
    role="group"
    aria-label="Audience"
    class="inline-flex h-6 items-stretch overflow-hidden rounded border border-border/70 text-[11px] leading-none"
    :data-testid="testid"
  >
    <button
      v-for="o in OPTIONS"
      :key="o.value"
      type="button"
      class="px-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
      :class="
        modelValue === o.value
          ? 'bg-primary/15 font-medium text-surface-foreground'
          : 'text-muted hover:bg-overlay'
      "
      :aria-pressed="modelValue === o.value"
      :data-testid="`audience-option-${o.value}`"
      @click="emit('update:modelValue', o.value)"
    >
      {{ o.label }}
    </button>
  </div>
</template>
