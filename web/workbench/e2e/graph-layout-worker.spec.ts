import { expect, test } from '@playwright/test'
import {
  liveCorpusRoot,
  mainViewsNav,
  mockSignIn,
  SHELL_HEADING_RE,
  statusBarCorpusPathInput,
} from './helpers'

/**
 * S6 (2026-12-13): the graph's fcose layout runs in a Web Worker so a large graph no longer holds
 * the page. The on-page fallback ends in the same `layoutstop` and the same drawn graph, so the
 * graph tests alone cannot tell which path ran; the container counts the layouts the worker
 * computed (`data-gi-worker-layouts`, `cyWorkerLayout.ts`).
 */
test.describe('Graph layout in a Web Worker (S6)', () => {
  test.beforeEach(async ({ page }) => {
    await mockSignIn(page, 'creator', { liveApi: true })
  })

  test('the corpus graph is laid out by the worker, not on the page', async ({ page }) => {
    await page.goto('/')
    await page.getByRole('heading', { name: SHELL_HEADING_RE }).waitFor()
    await statusBarCorpusPathInput(page).fill(await liveCorpusRoot(page))
    await mainViewsNav(page).getByRole('button', { name: 'Graph' }).click()

    await expect(page.getByTestId('graph-status-node-count')).toContainText(/[1-9]/)
    await expect
      .poll(async () => Number(await page.locator('.graph-canvas').getAttribute('data-gi-worker-layouts')))
      .toBeGreaterThan(0)
  })
})
