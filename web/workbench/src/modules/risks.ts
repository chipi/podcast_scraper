/** The Risks tab, with the two views that are the core's own: the events and the facts they rest on. */
import FactsView from '../components/facts/FactsView.vue'
import AttacksView from '../components/risks/AttacksView.vue'
import RisksView from '../components/risks/RisksView.vue'
import { mainTabs, tabViews } from '../extensions'

// Its routes ask for an admin, so a person who is none does not see the tab.
mainTabs.register({ id: 'risks', label: 'Risks', adminOnly: true, component: RisksView })
tabViews.register({ id: 'attacks', tab: 'risks', label: 'Events', order: 0, keepAlive: true, component: AttacksView })
tabViews.register({ id: 'facts', tab: 'risks', label: 'All facts', order: 90, scrolls: true, component: FactsView })
