// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { useArtifactsStore } from '../../stores/artifacts'
import { useGraphExpansionStore } from '../../stores/graphExpansion'
import { useGraphExplorerStore } from '../../stores/graphExplorer'
import type { ArtifactData } from '../../types/artifact'
import { utcYmdDaysAgo } from '../../utils/localCalendarDate'
import { parseArtifact } from '../../utils/parsing'
import GraphStatusLine from './GraphStatusLine.vue'
import { graphTypeTraits } from '../../extensions'

// The traits a GI build registers (E04 step 8b), so the viewer's generic type mechanics are
// exercised with the types they were written for.
beforeEach(() => graphTypeTraits.register({ id: 'hidden', defaultHidden: ['Quote', 'Speaker'] }))
afterEach(() => graphTypeTraits.reset())

const SUMMARY = '[data-testid="graph-status-line"]'
const CONTROLS = '[data-testid="graph-status-line-controls"]'

/**
 * Push a single ``.kg.json`` artifact into the artifacts store so the
 * graphFilters ``filteredArtifact`` computed (and therefore the summary
 * counts) reflect real store state. A lone GI artifact passes through
 * ``buildDisplayArtifact`` unmodified (no id prefixing / dedup), so the
 * node set is predictable. Quote / Speaker types are hidden by the graph
 * default visibility; Episode / Topic survive.
 */
function loadGiArtifact(data: ArtifactData): void {
  const artifacts = useArtifactsStore()
  artifacts.corpusPath = '/corpus'
  artifacts.parsedList = [parseArtifact('ep1.kg.json', data)]
}

const mountSummary = (props: Record<string, unknown> = {}) =>
  mount(GraphStatusLine, {
    props: { variant: 'summary', ...props },
    attachTo: document.body,
  })

const mountControls = (props: Record<string, unknown> = {}) =>
  mount(GraphStatusLine, {
    props: { variant: 'controls', ...props },
    attachTo: document.body,
  })

describe('GraphStatusLine', () => {
  beforeEach(() => setActivePinia(createPinia()))

  describe('variant rendering', () => {
    it('summary variant renders the counts strip, not the controls', () => {
      const w = mountSummary()
      expect(w.find(SUMMARY).exists()).toBe(true)
      expect(w.find(CONTROLS).exists()).toBe(false)
      // Distinct summary content: lens label + the three count labels.
      expect(w.text()).toContain('Showing')
      expect(w.text()).toContain('episodes')
      expect(w.text()).toContain('nodes')
      expect(w.text()).toContain('components')
    })

    it('controls variant renders preset buttons + Since input, not the counts strip', () => {
      const w = mountControls()
      expect(w.find(CONTROLS).exists()).toBe(true)
      expect(w.find(SUMMARY).exists()).toBe(false)
      const labels = w.findAll('button').map((b) => b.text())
      expect(labels).toContain('7d')
      expect(labels).toContain('30d')
      expect(labels).toContain('90d')
      expect(labels).toContain('All')
      expect(w.find('[data-testid="graph-status-since-input"]').exists()).toBe(true)
    })
  })

  describe('summary counts reflect store state', () => {
    it('shows zeros when no artifact is loaded', () => {
      const w = mountSummary()
      expect(w.get('[data-testid="graph-status-episode-count"]').text()).toBe('0')
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('0')
      expect(w.get('[data-testid="graph-status-component-count"]').text()).toBe('0')
    })

    it('reflects episode / node / component counts from the filtered artifact', () => {
      loadGiArtifact({
        model_version: 'm',
        prompt_version: 'p',
        nodes: [
          { id: 'e1', type: 'ContentItem' },
          { id: 'e2', type: 'ContentItem' },
          { id: 't1', type: 'Topic' },
        ],
        // e1<->t1 connected; e2 isolated → 2 weak components.
        edges: [{ from: 'e1', to: 't1', type: 'mentions' }],
      })
      const w = mountSummary()
      expect(w.get('[data-testid="graph-status-episode-count"]').text()).toBe('2')
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('3')
      expect(w.get('[data-testid="graph-status-component-count"]').text()).toBe('2')
    })

    it('counts a GI Episode node as an episode too', () => {
      loadGiArtifact({
        model_version: 'm',
        prompt_version: 'p',
        nodes: [
          { id: 'e1', type: 'Episode' },
          { id: 't1', type: 'Topic' },
        ],
        edges: [{ from: 'e1', to: 't1', type: 'mentions' }],
      })
      const w = mountSummary()
      expect(w.get('[data-testid="graph-status-episode-count"]').text()).toBe('1')
    })

    it('counts what the canvas drew once it has drawn, not the whole artifact (S7, 2026-12-13)', async () => {
      // The Degree filter hides nodes on the canvas only; the artifact still holds them.
      loadGiArtifact({
        model_version: 'm',
        prompt_version: 'p',
        nodes: [
          { id: 'e1', type: 'ContentItem' },
          { id: 'e2', type: 'ContentItem' },
          { id: 't1', type: 'Topic' },
        ],
        edges: [{ from: 'e1', to: 't1', type: 'mentions' }],
      })
      const w = mountSummary()
      useGraphExplorerStore().setDrawnCounts({ nodes: 2, episodes: 1, components: 1 })
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-episode-count"]').text()).toBe('1')
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('2')
      expect(w.get('[data-testid="graph-status-component-count"]').text()).toBe('1')
      useGraphExplorerStore().setDrawnCounts(null)
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('3')
    })

    it("counts only the sibling merge's episodes as related; the rest are loaded", async () => {
      // Database's ruling (2026-12-13): "32 episodes (capped)" read as if 32 were the cap (22);
      // Studio's sibling merge had added 10. Its ruling of 2026-12-14: only those are related, and
      // an episode the operator asked for (the territory strip, Open in graph) is loaded.
      const ge = useGraphExplorerStore()
      const w = mountSummary()
      ge.setLastAutoLoad({ capped: true, episodes: 22 })
      ge.noteRelatedEpisodes(10)
      ge.setDrawnCounts({ nodes: 100, episodes: 35, components: 1 })
      await w.vm.$nextTick()
      expect(w.get(SUMMARY).text()).toContain('35 episodes (25 loaded + 10 related)')
      expect(w.find('[data-testid="graph-status-capped"]').exists()).toBe(false)
    })

    it('shows no split when the operator alone added episodes, and no "(capped)" beside a count above the cap', async () => {
      const ge = useGraphExplorerStore()
      const w = mountSummary()
      ge.setLastAutoLoad({ capped: true, episodes: 22 })
      ge.setDrawnCounts({ nodes: 100, episodes: 24, components: 1 })
      await w.vm.$nextTick()
      expect(w.find('[data-testid="graph-status-episode-split"]').exists()).toBe(false)
      expect(w.find('[data-testid="graph-status-capped"]').exists()).toBe(false)
      ge.setDrawnCounts({ nodes: 100, episodes: 22, components: 1 })
      await w.vm.$nextTick()
      expect(w.get(SUMMARY).text()).toContain('22 episodes (capped)')
    })

    it('a new auto-load starts with nothing related', async () => {
      const ge = useGraphExplorerStore()
      const w = mountSummary()
      ge.setLastAutoLoad({ capped: false, episodes: 20 })
      ge.noteRelatedEpisodes(5)
      ge.setLastAutoLoad({ capped: false, episodes: 20 })
      ge.setDrawnCounts({ nodes: 100, episodes: 25, components: 1 })
      await w.vm.$nextTick()
      expect(w.find('[data-testid="graph-status-episode-split"]').exists()).toBe(false)
    })

    it('says so when an explicit lens choice was widened to find episodes', async () => {
      const ge = useGraphExplorerStore()
      const w = mountSummary()
      ge.setLensWidenedNote('No episodes in the last 7 days; showing the last 30 days')
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-lens-label"]').text()).toBe(
        'No episodes in the last 7 days; showing the last 30 days',
      )
      ge.setLensWidenedNote(null)
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-lens-label"]').text()).toMatch(/^Showing /)
    })

    it('hidden-by-default Quote nodes are excluded from the node count', () => {
      loadGiArtifact({
        model_version: 'm',
        prompt_version: 'p',
        nodes: [
          { id: 'e1', type: 'ContentItem' },
          { id: 'q1', type: 'Quote' },
        ],
        edges: [],
      })
      const w = mountSummary()
      // Quote is off by default → only the Episode survives.
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('1')
      expect(w.get('[data-testid="graph-status-episode-count"]').text()).toBe('1')
    })

    it('formats large node counts with a k suffix', () => {
      const nodes = Array.from({ length: 1500 }, (_, i) => ({
        id: `t${i}`,
        type: 'Topic',
      }))
      loadGiArtifact({ model_version: 'm', prompt_version: 'p', nodes, edges: [] })
      const w = mountSummary()
      expect(w.get('[data-testid="graph-status-node-count"]').text()).toBe('1.5k')
    })
  })

  describe('lens label + capped flag', () => {
    it('shows "all time" by default and reacts to a preset since-date', async () => {
      const w = mountSummary()
      expect(w.get('[data-testid="graph-status-lens-label"]').text()).toContain('all time')

      const ge = useGraphExplorerStore()
      ge.setPresetDays(7)
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-lens-label"]').text()).toContain(
        'last 7 days',
      )
    })

    it('renders a custom "since" label for a non-preset date', async () => {
      const w = mountSummary()
      const ge = useGraphExplorerStore()
      ge.setSinceYmd('2020-01-15')
      await w.vm.$nextTick()
      expect(w.get('[data-testid="graph-status-lens-label"]').text()).toContain(
        'since 2020-01-15',
      )
    })

    it('renders the "(capped)" marker only when the store flags it', async () => {
      const w = mountSummary()
      expect(w.find('[data-testid="graph-status-capped"]').exists()).toBe(false)
      const ge = useGraphExplorerStore()
      ge.setLastAutoLoadCapped(true)
      await w.vm.$nextTick()
      expect(w.find('[data-testid="graph-status-capped"]').exists()).toBe(true)
    })
  })

  describe('embedded / bare flag branches', () => {
    it('summary "bare" omits the outer border/padding chrome class', () => {
      const plain = mountSummary({ bare: false })
      expect(plain.get(SUMMARY).classes()).toContain('border-b')

      const bare = mountSummary({ bare: true })
      expect(bare.get(SUMMARY).classes()).not.toContain('border-b')
      expect(bare.get(SUMMARY).classes()).toContain('text-muted')
    })

    it('controls "embedded" uses the smaller preset button class', () => {
      const normal = mountControls({ embedded: false })
      const normalBtn = normal.findAll('button')[0]!
      expect(normalBtn.classes()).toContain('text-[10px]')

      const embedded = mountControls({ embedded: true })
      const embeddedBtn = embedded.findAll('button')[0]!
      expect(embeddedBtn.classes()).toContain('text-[9px]')
    })
  })

  describe('controls preset buttons drive the store + emit request-reload', () => {
    const clickPreset = async (label: string) => {
      const w = mountControls()
      const btn = w.findAll('button').find((b) => b.text() === label)!
      await btn.trigger('click')
      return w
    }

    it('7d sets a 7-day since lower bound and emits request-reload', async () => {
      const w = await clickPreset('7d')
      const ge = useGraphExplorerStore()
      expect(ge.sinceYmd).toBe(utcYmdDaysAgo(7))
      expect(w.emitted('request-reload')).toHaveLength(1)
    })

    it('30d sets a 30-day since lower bound', async () => {
      await clickPreset('30d')
      expect(useGraphExplorerStore().sinceYmd).toBe(utcYmdDaysAgo(30))
    })

    it('90d sets a 90-day since lower bound', async () => {
      await clickPreset('90d')
      expect(useGraphExplorerStore().sinceYmd).toBe(utcYmdDaysAgo(90))
    })

    it('All clears the since lower bound (all time) and emits request-reload', async () => {
      const ge = useGraphExplorerStore()
      ge.setPresetDays(30)
      const w = mountControls()
      const all = w.findAll('button').find((b) => b.text() === 'All')!
      await all.trigger('click')
      expect(ge.sinceYmd).toBe('')
      expect(w.emitted('request-reload')).toHaveLength(1)
    })

    it('a preset or All marks the sync it asks for as an explicit lens choice, once', async () => {
      // The corpus sync shows the widened-lens note only for an explicit choice; a first visit,
      // which nothing here marks, widens silently (database's ruling, 2026-12-13).
      const ge = useGraphExplorerStore()
      expect(ge.takeExplicitLensChoice()).toBe(false)
      await clickPreset('7d')
      expect(ge.takeExplicitLensChoice()).toBe(true)
      expect(ge.takeExplicitLensChoice()).toBe(false)
      const w = mountControls()
      await w.findAll('button').find((b) => b.text() === 'All')!.trigger('click')
      expect(ge.takeExplicitLensChoice()).toBe(true)
    })

    it('the active preset gets a ring-2 highlight', async () => {
      const ge = useGraphExplorerStore()
      ge.setPresetDays(7)
      const w = mountControls()
      await w.vm.$nextTick()
      const btn7 = w.findAll('button').find((b) => b.text() === '7d')!
      expect(btn7.classes()).toContain('ring-2')
    })
  })

  describe('Since date input', () => {
    it('applies a valid YYYY-MM-DD value to the store and emits request-reload', async () => {
      const w = mountControls()
      const input = w.get('[data-testid="graph-status-since-input"]')
      // setValue writes the v-model and dispatches the change event the
      // template binds ``applySinceInput`` to.
      await input.setValue('2021-06-01')
      expect(useGraphExplorerStore().sinceYmd).toBe('2021-06-01')
      expect(w.emitted('request-reload')).toHaveLength(1)
      expect(useGraphExplorerStore().takeExplicitLensChoice()).toBe(true)
    })

    it('ignores a malformed date (no store write, no emit)', async () => {
      const w = mountControls()
      const input = w.get('[data-testid="graph-status-since-input"]')
      await input.setValue('not-a-date')
      await input.trigger('change')
      expect(useGraphExplorerStore().sinceYmd).toBe('')
      expect(w.emitted('request-reload')).toBeUndefined()
      expect(useGraphExplorerStore().takeExplicitLensChoice()).toBe(false)
    })
  })

  describe('graph-full Reset button', () => {
    it('is hidden until a cross-episode expansion is recorded', async () => {
      const w = mountControls()
      expect(w.find('[data-testid="graph-status-reset"]').exists()).toBe(false)

      const expansion = useGraphExpansionStore()
      expansion.recordExpand('seed-1', ['a.kg.json'])
      await w.vm.$nextTick()
      expect(w.find('[data-testid="graph-status-reset"]').exists()).toBe(true)
    })

    it('emits request-graph-full-reset on click when not loading', async () => {
      const expansion = useGraphExpansionStore()
      expansion.recordExpand('seed-1', ['a.kg.json'])
      const w = mountControls()
      await w.get('[data-testid="graph-status-reset"]').trigger('click')
      expect(w.emitted('request-graph-full-reset')).toHaveLength(1)
    })

    it('does not emit while artifacts are loading', async () => {
      const expansion = useGraphExpansionStore()
      expansion.recordExpand('seed-1', ['a.kg.json'])
      const artifacts = useArtifactsStore()
      artifacts.loading = true
      const w = mountControls()
      await w.get('[data-testid="graph-status-reset"]').trigger('click')
      expect(w.emitted('request-graph-full-reset')).toBeUndefined()
    })
  })
})
