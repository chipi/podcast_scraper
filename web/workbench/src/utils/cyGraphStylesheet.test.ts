import { describe, expect, it } from 'vitest'
import {
  buildGiKgCyStylesheet,
  estimateLabelHalfWidthPx,
  SELECTION_DIM_TRANSITION_MAX_NODES,
  sideLabelTextMarginX,
  topicDegreeHeatBorderWidthPx,
} from './cyGraphStylesheet'

function nodeRuleStyle(sheet: ReturnType<typeof buildGiKgCyStylesheet>): Record<string, unknown> {
  return (sheet.find((r) => (r as { selector?: string }).selector === 'node') as { style: Record<string, unknown> })
    .style
}

describe('topicDegreeHeatBorderWidthPx', () => {
  it('returns 0 when heat is missing, zero, or non-finite', () => {
    expect(topicDegreeHeatBorderWidthPx(undefined, false)).toBe(0)
    expect(topicDegreeHeatBorderWidthPx(0, false)).toBe(0)
    expect(topicDegreeHeatBorderWidthPx(Number.NaN, false)).toBe(0)
  })

  it('ramps from 1px once heat is positive (main profile)', () => {
    expect(topicDegreeHeatBorderWidthPx(0.25, false)).toBeCloseTo(1.75, 5)
    expect(topicDegreeHeatBorderWidthPx(1, false)).toBe(4)
  })

  it('uses compact scaling with a 1px floor when heat is positive', () => {
    expect(topicDegreeHeatBorderWidthPx(0.01, true)).toBeGreaterThanOrEqual(1)
    expect(topicDegreeHeatBorderWidthPx(0, true)).toBe(0)
  })
})

describe('estimateLabelHalfWidthPx', () => {
  it('grows with length up to half max wrap', () => {
    expect(estimateLabelHalfWidthPx('a', 140, 5.5)).toBe(10)
    const long = 'x'.repeat(200)
    expect(estimateLabelHalfWidthPx(long, 140, 5.5)).toBe(70)
  })

  it('treats multi-line-ish labels as full wrap width', () => {
    const wrapped = 'x'.repeat(120)
    expect(estimateLabelHalfWidthPx(wrapped, 140, 5.5)).toBe(70)
  })
})

describe('sideLabelTextMarginX', () => {
  it('is zero for empty label', () => {
    expect(sideLabelTextMarginX(18, '  ', 140, 3, 5.5)).toBe(0)
  })

  it('increases with label length then caps', () => {
    const short = sideLabelTextMarginX(18, 'hi', 140, 3, 5.5)
    const long = sideLabelTextMarginX(18, 'x'.repeat(200), 140, 3, 5.5)
    expect(long).toBeGreaterThan(short)
  })

  it('clears the background padding and outline the label bbox carries, not only the text', () => {
    // r 9 + estimated half 13.75 (5 chars × 5.5) + gap 3 + padding 3 + outline 2.75.
    expect(sideLabelTextMarginX(18, 'Casey', 140, 3, 5.5)).toBeGreaterThanOrEqual(9 + 13.75 + 3 + 3 + 2.75)
  })

  it('compact graph uses smaller body so margin can be smaller for same text', () => {
    const label = 'episode title here'
    const full = sideLabelTextMarginX(18, label, 140, 3, 5.5)
    const mini = sideLabelTextMarginX(14, label, 72, 2, 4.75)
    expect(mini).toBeLessThan(full)
  })
})

describe('buildGiKgCyStylesheet', () => {
  it('drops the dim transition above SELECTION_DIM_TRANSITION_MAX_NODES nodes', () => {
    // A select dims every node; with the 150 ms opacity transition each one animates and every
    // frame redraws the graph. The walk graph (1640 nodes) opened the rail at 1.6 to 2.6 s with it
    // and 0.8 to 1.1 s without; at 459 nodes the two were the same (S7, 2026-12-13).
    const edgeRule = (sheet: ReturnType<typeof buildGiKgCyStylesheet>) =>
      (sheet.find((r) => (r as { selector?: string }).selector === 'edge') as { style: Record<string, unknown> }).style
    const at = (nodeCount?: number) => buildGiKgCyStylesheet({ compact: false, nodeCount })
    const limit = SELECTION_DIM_TRANSITION_MAX_NODES
    expect(nodeRuleStyle(at(limit))['transition-property']).toBeDefined()
    expect(edgeRule(at(limit))['transition-property']).toBeDefined()
    expect(nodeRuleStyle(at())['transition-property']).toBeDefined()
    expect(nodeRuleStyle(at(limit + 1))['transition-property']).toBeUndefined()
    expect(edgeRule(at(limit + 1))['transition-property']).toBeUndefined()
  })

  it('default side: center halign, static margin-x 0 (dynamic callback supplies offset)', () => {
    const st = nodeRuleStyle(buildGiKgCyStylesheet({ compact: false }))
    expect(st['text-valign']).toBe('center')
    expect(st['text-halign']).toBe('center')
    expect(st['text-margin-y']).toBe(0)
    expect(st['text-margin-x']).toBe(0)
    expect(st['text-background-shape']).toBe('roundrectangle')
    expect(Number(st['text-outline-width'])).toBeGreaterThan(0)
  })

  it('search-hit adds ring only (tier sizes stay literal; margin comes from callback + width)', () => {
    const hitRule = buildGiKgCyStylesheet({ includeSearchHit: true, compact: false }).find(
      (r) => (r as { selector?: string }).selector === 'node.search-hit',
    ) as { style: Record<string, unknown> }
    expect(hitRule.style['text-margin-x']).toBeUndefined()
    expect(hitRule.style.width).toBeUndefined()
    expect(hitRule.style['border-color']).toBe('#fab005')
  })

  it('context-relevant emphasis rule is present only when enabled (FR5.1)', () => {
    const off = buildGiKgCyStylesheet({ compact: false }).find(
      (r) => (r as { selector?: string }).selector === 'node.context-relevant',
    )
    expect(off).toBeUndefined()

    const on = buildGiKgCyStylesheet({ includeContextEmphasis: true, compact: false }).find(
      (r) => (r as { selector?: string }).selector === 'node.context-relevant',
    ) as { style: Record<string, unknown> }
    expect(on).toBeTruthy()
    // Size bump + ring so relevant nodes pop over the per-type fixed sizes.
    expect(Number(on.style.width)).toBeGreaterThan(48)
    expect(Number(on.style.height)).toBeGreaterThan(48)
    expect(Number(on.style['border-width'])).toBeGreaterThan(0)
  })

  it('above placement: top center with negative margin-y', () => {
    const st = nodeRuleStyle(buildGiKgCyStylesheet({ nodeLabelPlacement: 'above', compact: false }))
    expect(st['text-valign']).toBe('top')
    expect(st['text-halign']).toBe('center')
    expect(st['text-margin-x']).toBe(0)
    expect(Number(st['text-margin-y'])).toBeLessThan(0)
  })

  it('below placement: bottom center with positive margin-y', () => {
    const st = nodeRuleStyle(buildGiKgCyStylesheet({ nodeLabelPlacement: 'below', compact: false }))
    expect(st['text-valign']).toBe('bottom')
    expect(st['text-halign']).toBe('center')
    expect(st['text-margin-x']).toBe(0)
    expect(Number(st['text-margin-y'])).toBeGreaterThan(0)
  })

  it('includes cross-episode expandable and expanded-seed ring rules (full graph)', () => {
    const sheet = buildGiKgCyStylesheet({ compact: false })
    const expandable = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node.graph-expand-eligible',
    ) as { style: Record<string, unknown> }
    const seed = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node.graph-expand-seed',
    ) as { style: Record<string, unknown> }
    expect(expandable.style['border-color']).toBe('#14b8a6')
    expect(expandable.style['border-width']).toBe(2)
    expect(seed.style['border-color']).toBe('#748ffc')
    expect(seed.style['border-width']).toBe(3)
  })

  it('includes cross-episode expand ring rules with thinner borders for compact/minimap', () => {
    const sheet = buildGiKgCyStylesheet({ compact: true })
    const expandable = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node.graph-expand-eligible',
    ) as { style: Record<string, unknown> }
    const seed = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node.graph-expand-seed',
    ) as { style: Record<string, unknown> }
    expect(expandable.style['border-width']).toBe(1.5)
    expect(seed.style['border-width']).toBe(2.25)
  })

  it('includes explicit edge fallback for (unknown) edgeType', () => {
    const sheet = buildGiKgCyStylesheet({ compact: false })
    const rule = sheet.find(
      (r) => (r as { selector?: string }).selector === 'edge[edgeType = "(unknown)"]',
    ) as { style: Record<string, unknown> }
    expect(rule).toBeTruthy()
    expect(rule.style['line-color']).toBe('#929cab')
  })

  // RFC-080 V5 — node-size-by-degree is opt-in via
  // enableNodeSizeByDegree. Default keeps fixed widths so the lens can
  // be staged on real corpora before promoting to default-on (per RFC
  // rollout).
  it('V5: width/height stay fixed by default for Topic + Episode', () => {
    const sheet = buildGiKgCyStylesheet({ compact: false })
    const topic = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Topic"]',
    ) as { style: Record<string, unknown> }
    const episode = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Episode"]',
    ) as { style: Record<string, unknown> }
    expect(typeof topic.style.width).toBe('number')
    expect(typeof episode.style.width).toBe('number')
  })

  it('V5: enableNodeSizeByDegree adds a [degreeHeat]-scoped mapData specialization for Topic + Episode', () => {
    // graph-v3 C-fix — mapData is now on a `[type][degreeHeat]` specialization,
    // not the base `[type]` rule. Nodes without degreeHeat fall through to the
    // fixed base size (silences per-element Cytoscape warnings).
    const sheet = buildGiKgCyStylesheet({ compact: false, enableNodeSizeByDegree: true })
    const topicBase = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Topic"]',
    ) as { style: Record<string, unknown> }
    const topicSized = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Topic"][degreeHeat]',
    ) as { style: Record<string, unknown> }
    const episodeSized = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Episode"][degreeHeat]',
    ) as { style: Record<string, unknown> }
    expect(typeof topicBase.style.width).toBe('number')
    expect(String(topicSized.style.width)).toMatch(/^mapData\(degreeHeat, 0, 1, \d+, \d+\)$/)
    expect(String(topicSized.style.height)).toMatch(/^mapData\(degreeHeat, 0, 1, \d+, \d+\)$/)
    expect(String(episodeSized.style.width)).toMatch(/^mapData\(degreeHeat, 0, 1, \d+, \d+\)$/)
  })

  it('V5 off: no [degreeHeat] specialization emitted', () => {
    const sheet = buildGiKgCyStylesheet({ compact: false, enableNodeSizeByDegree: false })
    const topicSized = sheet.find(
      (r) => (r as { selector?: string }).selector === 'node[type = "Topic"][degreeHeat]',
    )
    expect(topicSized).toBeUndefined()
  })

})

describe('RFC-097 v2 two-tier edge contract selectors', () => {
  function edgeRule(selector: string) {
    const sheet = buildGiKgCyStylesheet({ compact: false })
    return sheet.find((r) => (r as { selector?: string }).selector === selector) as
      | { style: Record<string, unknown> }
      | undefined
  }

  it('structural HAS_EPISODE renders with primary color + arrow', () => {
    const rule = edgeRule('edge[edgeType = "HAS_EPISODE"]')
    expect(rule).toBeTruthy()
    expect(rule!.style['line-color']).toBe('#4c90f0')
    expect(rule!.style['line-style']).toBe('solid')
    expect(rule!.style['target-arrow-shape']).toBe('triangle')
  })

})

/* graph-v3 tier 5C/5D — enricher-lens stylesheet coverage (harden follow-up). */

describe('Tier 5D — enricher-edge overlay selectors', () => {
  it('co-guest edges (edge.lens-coguest-edge) are amber, dotted, weight-scaled width', () => {
    const sheet = buildGiKgCyStylesheet({ compact: false })
    const rule = sheet.find(
      (r) => (r as { selector?: string }).selector === 'edge.lens-coguest-edge',
    ) as { style: Record<string, unknown> } | undefined
    expect(rule).toBeTruthy()
    expect(rule!.style['line-color']).toBe('#f59e0b')
    expect(rule!.style['line-style']).toBe('dotted')
    expect(String(rule!.style.width)).toMatch(/^mapData\(weight, \d+, \d+, [\d.]+, [\d.]+\)$/)
  })
})

describe('buildGiKgCyStylesheet registered rules', () => {
  it('puts base rules right after the generic node rule and end rules last', async () => {
    const { graphStylesheet } = await import('../extensions')
    graphStylesheet.register({ id: 'b', layer: 'base', rules: ({ compact }) => [{ selector: 'node.extra-base', style: { compact } }] })
    graphStylesheet.register({ id: 'e', layer: 'end', rules: () => [{ selector: 'node.extra-end', style: {} }] })
    const rules = buildGiKgCyStylesheet({ compact: true })
    expect(rules[0].selector).toBe('node')
    expect(rules[1]).toEqual({ selector: 'node.extra-base', style: { compact: true } })
    expect(rules.at(-1)!.selector).toBe('node.extra-end')
    graphStylesheet.reset()
    expect(buildGiKgCyStylesheet().some((r) => String(r.selector).startsWith('node.extra'))).toBe(false)
  })
})
