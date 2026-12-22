import { expect, test, type Page } from '@playwright/test'
import {
  liveCorpusRoot,
  liveFirstEpisode,
  mainViewsNav,
  mockSignIn,
  SHELL_HEADING_RE,
  statusBarCorpusPathInput,
} from './helpers'

/**
 * Studio walk finding A (f22682cd8, 2026-12-12): a translated episode's tall header (its original
 * title, show and description, expanded) pushed the rail's details, View transcript among them, out
 * of the rail's clip, and the status-bar footer took the click. The header now scrolls on its own
 * (capped at 40vh). Until this spec the fix was checked by hand only.
 *
 * The live episode's detail answer gets a long original description and titles added in flight, as
 * A Spanish show's episode had: the fixture corpus has no translated episode with one. A plain click (no
 * force) must open the transcript: Playwright refuses a click another element would receive.
 */

const LONG = Array.from(
  { length: 14 },
  (_, i) =>
    `Párrafo ${i + 1}: una descripción original larga, como la de La Trama, que ocupa muchas líneas en el panel.`,
).join('\n')

async function openLongOriginalRail(page: Page): Promise<void> {
  await page.route('**/api/corpus/episodes/detail?*', async (route) => {
    const response = await route.fetch()
    const body = await response.json()
    await route.fulfill({
      response,
      json: {
        ...body,
        episode_title_original: 'Un título original bastante largo para el episodio',
        podcast_title_original: 'El programa original',
        episode_description: body.episode_description || 'An English description.',
        episode_description_original: LONG,
        podcast_description_original: LONG,
      },
    })
  })
  await page.goto('/')
  await page.getByRole('heading', { name: SHELL_HEADING_RE }).waitFor()
  await statusBarCorpusPathInput(page).fill(await liveCorpusRoot(page))
  await mainViewsNav(page).getByRole('button', { name: 'Library' }).click()
  await expect(page.getByTestId('library-root')).toBeVisible()
  const ep = await liveFirstEpisode(page)
  await page.getByRole('button', { name: `${ep.episode_title}, ${ep.feed_display_title}` }).click()
  const header = page.getByTestId('episode-detail-header')
  await expect(header.getByTestId('original-text')).toBeVisible()
  for (const toggle of await header.getByTestId('original-text-toggle').all()) {
    if ((await toggle.innerText()).includes('Show more')) await toggle.click()
  }
}

test.describe('Episode rail: a tall translated header leaves View transcript clickable', () => {
  test.beforeEach(async ({ page }) => {
    await mockSignIn(page, 'creator', { liveApi: true })
  })

  for (const viewport of [
    { width: 1440, height: 900 },
    { width: 1024, height: 768 }, // UXS-001's minimum width
  ]) {
    test(`a plain click opens the transcript at ${viewport.width}x${viewport.height}`, async ({
      page,
    }) => {
      await page.setViewportSize(viewport)
      await openLongOriginalRail(page)
      const view = page.getByTestId('episode-detail-view-transcript')
      await view.scrollIntoViewIfNeeded()
      await view.click({ timeout: 10_000 })
      await expect(page.getByTestId('transcript-viewer-body')).toBeVisible({ timeout: 15_000 })
    })
  }
})
