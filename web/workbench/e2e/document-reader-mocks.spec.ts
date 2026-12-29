import { expect, test, type Page } from '@playwright/test'
import { mainViewsNav, mockSignIn, SHELL_HEADING_RE, statusBarCorpusPathInput } from './helpers'

/**
 * A catalogued item of an extension's type: listed in the Library, opened as a document, a quote
 * taking the reader to its place, a search hit opening at its passage, and Close returning.
 *
 * Mocked on purpose: the live fixture server registers no extension type.
 */

const META = 'sources/memo/desk/run_1/metadata/0001.metadata.json'
const TOTAL = 260

/** Host-rooted only: a glob would also answer the app's own ``/src/api/*`` modules. */
function api(path: string): RegExp {
  return new RegExp(`^https?://[^/]+/api/${path}`)
}

async function json(page: Page, pattern: string | RegExp, body: unknown): Promise<void> {
  await page.route(pattern, (route) => route.fulfill({ json: body }))
}

function paragraph(seq: number): string {
  return seq === 200 ? 'After review the tidal fee rises.\n\n' : `Paragraph ${seq}.\n\n`
}

async function setup(page: Page): Promise<void> {
  await mockSignIn(page, 'admin')
  await json(page, api('health'), {
    status: 'ok',
    corpus_library_api: true,
    artifacts_api: true,
    search_api: true,
    content_types: ['podcast_episode', 'memo'],
    content_type_info: [
      { name: 'memo', label: 'Memos', card_kind: 'memo', catalogued: true, searchable: true },
    ],
  })
  await page.route(api('corpus/episodes\\?'), (route) => {
    // The podcast list is empty here; the memos are their own source.
    const memos = new URL(route.request().url()).searchParams.get('content_type') === 'memo'
    const items = [
        {
          content_type: 'memo',
          metadata_relative_path: META,
          feed_id: '',
          episode_title: 'Harbour charges',
          publish_date: '2026-12-21',
          has_gi: true,
          has_kg: true,
        },
    ]
    return route.fulfill({
      json: {
        path: '/mock/corpus',
        items: memos ? items : [],
        total: memos ? 1 : 0,
        next_cursor: null,
      },
    })
  })
  await json(page, api('corpus/episodes/detail'), {
    content_type: 'memo',
    path: '/mock/corpus',
    metadata_relative_path: META,
    feed_id: '',
    feed_display_title: 'Harbour desk',
    episode_title: 'Harbour charges',
    publish_date: '2026-12-21',
    summary_bullets: [],
    has_gi: true,
    has_kg: true,
    has_bridge: false,
    gi_relative_path: '',
    kg_relative_path: '',
    bridge_relative_path: '',
  })
  await page.route(api('corpus/items/document'), (route) => {
    const q = new URL(route.request().url()).searchParams
    const limit = Number(q.get('limit') ?? 100)
    const passage = q.get('passage')
    const offset = Number(q.get('offset') ?? (passage ? 140 : 0))
    const segments = []
    for (let seq = offset; seq < Math.min(TOTAL, offset + limit); seq += 1) {
      segments.push({ seq, text: paragraph(seq) })
    }
    return route.fulfill({
      json: {
        metadata_relative_path: META,
        item_id: 'item:memo:1',
        content_type: 'memo',
        title: 'Harbour charges',
        text_shown: true,
        kind: 'memo',
        kinds: ['memo'],
        total_segments: TOTAL,
        offset,
        segments,
        target_seq: passage ? 150 : null,
        insights:
          q.get('context') === 'false'
            ? []
            : [
                {
                  id: 'i1',
                  text: 'The fee goes up.',
                  insight_type: 'claim',
                  quotes: [
                    {
                      text: 'the tidal fee rises',
                      start_seq: 200,
                      start_offset: 13,
                      end_seq: 200,
                      end_offset: 32,
                      in_text: true,
                    },
                  ],
                },
              ],
        entities: [],
      },
    })
  })
  await json(page, api('search'), {
    query: 'breakwater',
    results: [
      {
        doc_id: 'item:memo:1',
        score: 1,
        content_type: 'memo',
        text: '',
        metadata: { doc_type: 'memo' },
        source_tier: 'written',
        written_item: {
          content_type: 'memo',
          item_id: 'item:memo:1',
          title: 'Harbour charges',
          metadata_relative_path: META,
          passage: 'memo.p150',
        },
      },
    ],
  })
  await page.goto('/')
  await page.getByRole('heading', { name: SHELL_HEADING_RE }).waitFor()
  await statusBarCorpusPathInput(page).fill('/mock/corpus')
  await statusBarCorpusPathInput(page).press('Enter')
}

test.describe('reading a catalogued document (mocked)', () => {
  test.beforeEach(async ({ page }) => {
    await setup(page)
  })

  test('the Library opens it, a quote leads to its place, and Close returns to the list', async ({
    page,
  }) => {
    await mainViewsNav(page).getByRole('button', { name: 'Library' }).click()
    await page.getByTestId('library-mode-memo').click()
    await page.getByTestId('library-type-row').click()
    const reader = page.getByTestId('document-reader')
    await expect(reader.getByTestId('document-range')).toHaveText(/1–100 of 260/)

    await reader.getByTestId('document-quote').click()
    await expect(reader.locator('mark')).toHaveText('the tidal fee rises')
    await expect(reader.locator('mark')).toBeInViewport()

    await page.getByTestId('document-dialog-close').click()
    await expect(page.getByTestId('document-dialog')).toBeHidden()
    await expect(page.getByTestId('library-type-row')).toBeVisible()
    await page.getByTestId('episode-detail-read-document').click()
    await expect(page.getByTestId('document-dialog')).toBeVisible()
  })

  test('a search hit opens the document at its passage, and Close returns to the results', async ({
    page,
  }) => {
    await mainViewsNav(page).getByRole('button', { name: 'Search' }).click()
    await page.locator('#search-q').fill('breakwater')
    await page.locator('#search-q').press('Enter')
    await page.getByTestId('search-written-open').click()
    const target = page.locator('[data-testid="document-segment"][data-target="true"]')
    await expect(target).toHaveText('Paragraph 150.')
    await expect(target).toBeInViewport()

    await page.getByTestId('document-dialog-close').click()
    await expect(page.getByTestId('search-written-row')).toBeVisible()
  })
})
