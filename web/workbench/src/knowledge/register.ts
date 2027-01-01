/** Registers how things datasets state are drawn, opened and described, on the viewer's own slots. */
import {
  artifactTransforms,
  graphCanvasPlugins,
  graphPanels,
  graphStylesheet,
  graphTypeTraits,
  nodeDetailExtensions,
} from '../extensions'
import { useKnowledgeStore } from '../stores/knowledge'
import type { GraphNeighborRow } from '../utils/graphNeighbors'
import { cytoscapeNodeLabelColorFromTheme } from '../utils/cyGraphStylesheet'
import { canonicalArtifactEdgeType } from '../utils/parsing'
import { BY_ID, CHROME, DERIVED, HINTS, iconOf, LINK_LAYOUT, LOOKS } from './kinds'
import KnowledgePanel from './KnowledgePanel.vue'
import KnowledgePossibly from './KnowledgePossibly.vue'
import KnowledgeSection from './KnowledgeSection.vue'

/** A STIX icon is a disc of its own: no second colour shows round it. */
const DISC = {
  shape: 'ellipse',
  'background-fit': 'cover',
  'background-width': 'auto',
  'background-height': 'auto',
  'background-clip': 'node',
  'background-opacity': 0,
}

graphTypeTraits.register({
  id: 'knowledge',
  edgeLayout: LINK_LAYOUT,
  chrome: CHROME,
  iconOf: (id) => iconOf(id),
})

graphStylesheet.register({
  id: 'knowledge',
  layer: 'end',
  // The looks come from the platform after the viewer has started.
  version: () => useKnowledgeStore().looksVersion,
  rules({ compact }) {
    const store = useKnowledgeStore()
    const scale = compact ? 0.6 : 1
    const nodes = Object.entries(LOOKS).map(([kind, k]) => ({
      selector: `node[type = "${kind}"]`,
      style: {
        width: Math.round(k.size * scale),
        height: Math.round(k.size * scale),
        shape: k.shape,
        'background-color': k.background,
        ...(k.glyph
          ? {
              'background-image': k.glyph,
              'background-fit': 'none',
              'background-width': '58%',
              'background-height': '58%',
            }
          : k.icon
            ? {
                ...DISC,
                'background-image': k.icon,
              }
            : {}),
      },
    }))
    // By what an id begins with, the shortest beginning first: the last rule that fits wins.
    const byId = [...BY_ID].reverse().map(({ prefix, icon, shape }) => ({
      selector: `node[id ^= "${prefix}"]`,
      style: { ...DISC, ...(shape ? { shape } : {}), 'background-image': icon },
    }))
    const edges = Object.keys(store.linkTypes).map((type) => ({
      selector: `edge[edgeType = "${canonicalArtifactEdgeType(type)}"]`,
      style: {
        label: store.linkLabel(type),
        // A link says what it is wherever a thing says its name.
        'font-size': compact ? 6 : 9,
        'min-zoomed-font-size': compact ? 5 : 6,
        color: cytoscapeNodeLabelColorFromTheme(),
        opacity: 0.85,
        'text-rotation': 'autorotate',
        ...(HINTS.has(type) ? { 'line-style': 'dashed', 'target-arrow-shape': 'none' } : {}),
        ...(DERIVED.has(type) ? { 'line-style': 'dotted' } : {}),
      },
    }))
    return [...nodes, ...byId, ...edges]
  },
})

artifactTransforms.register({
  id: 'knowledge',
  order: 100,
  transform: (art) => useKnowledgeStore().drawn(art),
})

graphPanels.register({ id: 'knowledge', region: 'notice', component: KnowledgePanel })

graphCanvasPlugins.register({
  id: 'knowledge',
  onNodeDblTap(node) {
    const store = useKnowledgeStore()
    if (!store.has(node.id())) return false
    void store.open(node.id(), { add: true })
    return true
  },
})

nodeDetailExtensions.register({
  id: 'knowledge',
  knowsNode: (id) => useKnowledgeStore().has(id),
  kindOf: (id) => useKnowledgeStore().nodes.get(id)?.entity_type ?? null,
  hiddenProperties: ({ nodeId }) => (useKnowledgeStore().has(nodeId) ? ['name', 'label'] : []),
  sections: [
    { region: 'details', component: KnowledgeSection },
    { region: 'details', component: KnowledgePossibly },
  ],
  connections({ nodeId }) {
    const store = useKnowledgeStore()
    if (!store.has(nodeId)) return null
    const rows: GraphNeighborRow[] = []
    for (const e of store.edges.values()) {
      if (e.from !== nodeId && e.to !== nodeId) continue
      const out = e.from === nodeId
      const other = store.nodes.get(out ? e.to : e.from)
      if (!other) continue
      rows.push({
        id: other.id,
        label: other.label,
        type: store.kindLabel(other.entity_type),
        visualType: other.entity_type,
        edgeType: store.linkLabel(e.type, !out),
        direction: out ? 'out' : 'in',
      })
    }
    return { rows, emptyHint: 'Double-click the node on the graph to open its links.' }
  },
})
