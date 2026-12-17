<script setup lang="ts">
/**
 * RFC-138 §6.1: an item of a show in review says so. The server sends `audience` to an admin only,
 * so the badge needs no role check of its own: anyone else's answer carries none.
 */
defineProps<{ audience?: string | null }>()
</script>

<template>
  <span
    v-if="audience === 'review'"
    data-testid="in-review-badge"
    title="This show is in review: only admins see it"
    class="inline-flex w-fit shrink-0 items-center rounded-[3px] border border-warning/60 px-1 text-[10px] font-semibold leading-4 text-warning"
  >In review</span>
</template>
