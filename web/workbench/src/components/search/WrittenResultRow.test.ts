// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import { useDocumentReaderStore } from '../../stores/documentReader'
import { useSubjectStore } from '../../stores/subject'
import WrittenResultRow from './WrittenResultRow.vue'

const item = {
  content_type: 'memo',
  item_id: 'item:memo:1',
  title: 'Memo one',
  metadata_relative_path: 'sources/memo/m.metadata.json',
  passage: 'memo.p7',
}

describe('WrittenResultRow', () => {
  beforeEach(() => setActivePinia(createPinia()))

  it('opens the item at the hit’s passage', async () => {
    const w = mount(WrittenResultRow, { props: { item } })
    await w.get('[data-testid="search-written-open"]').trigger('click')
    expect(useSubjectStore().episodeMetadataPath).toBe(item.metadata_relative_path)
    expect(useDocumentReaderStore().request).toMatchObject({
      metadataPath: item.metadata_relative_path,
      passage: 'memo.p7',
    })
  })

  it('has nothing to open for a type Studio does not list', () => {
    const w = mount(WrittenResultRow, { props: { item: { ...item, metadata_relative_path: null } } })
    expect(w.find('[data-testid="search-written-open"]').exists()).toBe(false)
    expect(w.text()).toContain('Memo one')
  })
})
