/** The asset inventory's views, which the assets module adds to the Risks tab: what a person has, and where. */
import AssetsView from '../components/risks/AssetsView.vue'
import MapView from '../components/risks/MapView.vue'
import { tabViews } from '../extensions'

tabViews.register({ id: 'assets', tab: 'risks', label: 'My assets', order: 10, component: AssetsView })
tabViews.register({ id: 'map', tab: 'risks', label: 'Map', order: 20, component: MapView })
