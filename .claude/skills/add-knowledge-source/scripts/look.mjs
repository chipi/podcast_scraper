// Look at a source in a running Studio: node look.mjs "<event to find>" "<thing to find>" <dir for pictures>
// STUDIO (default http://127.0.0.1:5199) and AS (default ada-admin) name the server and the development user.
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const here = path.dirname(fileURLToPath(import.meta.url))
const { chromium } = createRequire(path.resolve(here, '../../../../web/workbench/package.json'))('@playwright/test')
const [event, thing, dir = '.'] = process.argv.slice(2)
if (!event || !thing) {
  console.error('usage: node look.mjs "<event>" "<thing>" [dir]')
  process.exit(2)
}
const studio = process.env.STUDIO ?? 'http://127.0.0.1:5199'
const line = (text) => text.replace(/\s*\n+\s*/g, ' / ').slice(0, 700)
const errors = new Set()
let failed = false
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1440, height: 950 } })
page.on('console', (m) => m.type() === 'error' && errors.add(m.text().slice(0, 200)))
const seen = async (id) => line(await page.getByTestId(id).innerText({ timeout: 8000 }))
try {
  await page.goto(`${studio}/api/app/auth/login?as=${process.env.AS ?? 'ada-admin'}`)
  await page.goto(studio)
  await page.getByTestId('main-tab-risks').click()
  await page.getByTestId('attacks-touching').uncheck()
  await page.getByTestId('attacks-search').fill(event)
  await page.keyboard.press('Enter')
  await page.waitForTimeout(1500)
  console.log('LIST   ', await seen('attacks-count'))
  console.log('DETAILS', await seen('attack-detail'))
  await page.screenshot({ path: path.join(dir, 'event.png') })
  await page.getByTestId('main-tab-graph').click()
  await page.getByText('Got it').click({ timeout: 2500 }).catch(() => {})
  await page.getByTestId('knowledge-search').fill(thing)
  await page.waitForTimeout(1200)
  console.log('FOUND  ', await seen('knowledge-results'))
  await page.keyboard.press('Enter')
  await page.waitForTimeout(3500)
  console.log('PANEL  ', await seen('knowledge-section'))
  await page.screenshot({ path: path.join(dir, 'graph.png') })
} catch (e) {
  failed = true
  console.log('FAILED ', line(e.message))
  await page.screenshot({ path: path.join(dir, 'failed.png') })
}
console.log('ERRORS ', errors.size ? [...errors].slice(0, 5) : 'none')
await browser.close()
process.exit(failed ? 1 : 0)
