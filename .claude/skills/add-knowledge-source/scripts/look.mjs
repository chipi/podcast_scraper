// Look at a source in a running Studio:
//   node look.mjs "<event to find>" "<thing to find>" <dir>   its event, thing, search and graph, with pictures
//   node look.mjs kinds                                       one thing of every declared kind: details and links
// STUDIO (default http://127.0.0.1:5199) and AS (default ada-admin) name the server and the development user.
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const here = path.dirname(fileURLToPath(import.meta.url))
const { chromium } = createRequire(path.resolve(here, '../../../../web/workbench/package.json'))('@playwright/test')
const [event, thing, dir] = process.argv.slice(2)
if (event !== 'kinds' && (!event || !thing || !dir)) {
  console.error('usage: node look.mjs "<event>" "<thing>" <dir for the pictures> | node look.mjs kinds')
  process.exit(2)
}
const studio = process.env.STUDIO ?? 'http://127.0.0.1:5199'
const line = (text) => text.replace(/\s*\n+\s*/g, ' / ').slice(0, 700)
const errors = new Set()
let failed = false
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1440, height: 950 } })
page.on('console', (m) => m.type() === 'error' && errors.add(m.text().slice(0, 200)))
const text = (id) => page.getByTestId(id).innerText({ timeout: 8000 })
const seen = async (id) => line(await text(id))
const json = async (url) => (await page.request.get(`${studio}/api/knowledge/${url}`)).json()

/** Opens a thing by its name in the graph's own search, as a person does. */
async function draw(name, id) {
  await page.getByTestId('knowledge-search').fill(name.slice(0, 80))
  const row = page.getByTestId('knowledge-results').getByRole('option').filter({ hasText: name.slice(0, 40) })
  await row.first().click({ timeout: 8000 })
  await page.getByTestId('knowledge-section').waitFor({ timeout: 8000 })
  await page.waitForTimeout(id ? 300 : 3000)
}

async function everyKind() {
  await page.getByTestId('main-tab-graph').click()
  await page.getByText('Got it').click({ timeout: 2500 }).catch(() => {})
  const { entity_types: kinds } = await json('types')
  for (const kind of kinds) {
    let one
    for (const letter of ['an', 'er', 'in', 'on', 're', 'al', '20', 'ta', 'us', 'ch']) {
      const found = (await json(`entities?q=${letter}&entity_type=${kind.name}&limit=5`)).entities
      if ((one = found[0])) break
    }
    if (!one) {
      console.log('NONE   ', kind.name)
      continue
    }
    const near = await json(`entity?id=${encodeURIComponent(one.id)}`)
    const links = [...new Set(near.edges.map((e) => e.type))].join(', ') || 'no links'
    try {
      await draw(one.label, one.id)
      const said = await text('knowledge-section')
      const bad = /undefined|null|\[object|NaN/.test(said) || !said.includes('According to')
      if (bad) failed = true
      console.log(bad ? 'BAD    ' : 'OK     ', kind.name, '|', one.label.slice(0, 60), '|', near.edges.length, links)
      if (bad) console.log('        ', line(said))
    } catch (e) {
      failed = true
      console.log('FAILED ', kind.name, '|', one.label.slice(0, 60), '|', line(e.message).slice(0, 160))
    }
  }
}

try {
  await page.goto(`${studio}/api/app/auth/login?as=${process.env.AS ?? 'ada-admin'}`)
  await page.goto(studio)
  if (event === 'kinds') await everyKind()
  else {
    await page.getByTestId('main-tab-risks').click()
    await page.getByTestId('attacks-touching').uncheck()
    await page.getByTestId('attacks-search').fill(event)
    await page.keyboard.press('Enter')
    await page.waitForTimeout(1500)
    console.log('LIST   ', await seen('attacks-count'))
    console.log('DETAILS', await seen('attack-detail'))
    await page.screenshot({ path: path.join(dir, 'event.png') })
    await page.getByTestId('attack-connections').click()
    await page.getByText('Got it').click({ timeout: 6000 }).catch(() => {})
    await page.waitForTimeout(3500)
    console.log('CHAIN  ', await seen('knowledge-panel'))
    await page.screenshot({ path: path.join(dir, 'chain.png') })
    await page.getByTestId('main-tab-search').click()
    await page.getByTestId('search-workspace').locator('textarea, input[type="text"], input[type="search"]').first().fill(thing)
    console.log('SEARCH ', await seen('known-things'))
    await page.screenshot({ path: path.join(dir, 'search.png') })
    await page.getByTestId('main-tab-graph').click()
    await page.getByText('Got it').click({ timeout: 2500 }).catch(() => {})
    await draw(thing)
    console.log('PANEL  ', await seen('knowledge-section'))
    await page.screenshot({ path: path.join(dir, 'graph.png') })
  }
} catch (e) {
  failed = true
  console.log('FAILED ', line(e.message))
  if (dir) await page.screenshot({ path: path.join(dir, 'failed.png') })
}
console.log('ERRORS ', errors.size ? [...errors].slice(0, 5) : 'none')
await browser.close()
process.exit(failed ? 1 : 0)
