<script setup lang="ts">
/** Coverage by content type (#2852): what each type holds, and what was not counted. */
import type { CoverageTypeItem } from '../../api/corpusCoverageApi'

defineProps<{ rows: CoverageTypeItem[] }>()

function cell(expected: boolean, have: number, total: number): string {
  return expected ? `${have} of ${total}` : 'not run'
}
</script>

<template>
  <section data-testid="type-coverage">
    <h3 class="mb-1 text-xs font-semibold text-surface-foreground">Coverage by content type</h3>
    <table class="w-full text-left text-xs">
      <thead class="text-muted">
        <tr>
          <th class="py-1 pr-2 font-medium">Type</th>
          <th class="py-1 pr-2 font-medium">Items</th>
          <th class="py-1 pr-2 font-medium">KG</th>
          <th class="py-1 pr-2 font-medium">Insights</th>
          <th class="py-1 font-medium">Not listed</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in rows" :key="r.content_type" class="border-t border-border" data-testid="type-coverage-row">
          <td class="py-1 pr-2">{{ r.label }}</td>
          <td class="py-1 pr-2">{{ r.total }}</td>
          <template v-if="r.counted">
            <td class="py-1 pr-2" :class="r.missing_kg ? 'text-warning' : ''">
              {{ cell(r.expects_kg, r.with_kg, r.total) }}
            </td>
            <td class="py-1 pr-2" :class="r.missing_gi ? 'text-warning' : ''">
              {{ cell(r.expects_gi, r.with_gi, r.total) }}
            </td>
          </template>
          <td v-else class="py-1 pr-2 text-warning" colspan="2">
            not counted: no installed extension registers this type
          </td>
          <td class="py-1">{{ r.unlisted }}</td>
        </tr>
      </tbody>
    </table>
  </section>
</template>
