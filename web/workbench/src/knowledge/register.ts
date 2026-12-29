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
import { canonicalArtifactEdgeType } from '../utils/parsing'
import { KIND_LOOKS, LINK_LAYOUT } from './kinds'
import KnowledgePanel from './KnowledgePanel.vue'
import KnowledgeSection from './KnowledgeSection.vue'

/** Made by the server from two datasets' equal numbers and stated by neither: drawn dashed. */
const DERIVED = 'same_number'

graphTypeTraits.register({
  id: 'knowledge',
  edgeLayout: LINK_LAYOUT,
  chrome: Object.fromEntries(
    Object.entries(KIND_LOOKS).map(([kind, k]) => [
      kind,
      {
        background: k.background,
        border: k.border,
        labelColor: k.labelColor,
        legendLabel: k.label,
        icon: k.icon,
      },
    ]),
  ),
})

graphStylesheet.register({
  id: 'knowledge',
  layer: 'end',
  rules({ compact }) {
    const store = useKnowledgeStore()
    const size = compact ? 18 : 30
    const nodes = Object.entries(KIND_LOOKS).map(([kind, k]) => ({
      selector: `node[type = "${kind}"]`,
      style: {
        width: size,
        height: size,
        shape: k.icon ? 'ellipse' : 'round-rectangle',
        'background-color': k.background,
        ...(k.icon
          ? {
              // The icon is a disc of its own: no second colour shows round it.
              'background-image': k.icon,
              'background-fit': 'cover',
              'background-clip': 'node',
              'background-opacity': 0,
            }
          : {}),
      },
    }))
    const edges = Object.keys(store.linkTypes).map((type) => ({
      selector: `edge[edgeType = "${canonicalArtifactEdgeType(type)}"]`,
      style: {
        label: store.linkLabel(type),
        'min-zoomed-font-size': 7,
        'text-rotation': 'autorotate',
        ...(type === DERIVED ? { 'line-style': 'dashed', 'target-arrow-shape': 'none' } : {}),
      },
    }))
    return [...nodes, ...edges]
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
  kindOf: (id) => useKnowledgeStore().nodes.get(id)?.kind ?? null,
  hiddenProperties: ({ nodeId }) => (useKnowledgeStore().has(nodeId) ? ['name', 'label'] : []),
  sections: [{ region: 'details', component: KnowledgeSection }],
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
        type: store.kindLabel(other.kind),
        visualType: other.kind,
        edgeType: store.linkLabel(e.type, !out),
        direction: out ? 'out' : 'in',
      })
    }
    return { rows, emptyHint: 'Double-click the node on the graph to open its links.' }
  },
})
