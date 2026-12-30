import { describe, expect, it } from 'vitest'
import {
  SELECT_SEARCH_THRESHOLD,
  filterSelectOptions,
  highlightParts,
  isSelectSearchable,
  selectOptionRuns,
  selectedSelectOption,
  type SelectOption
} from '@/components/ui/select-model'
import { foldText, foldedTerms, matchesAllTerms } from '@/text-fold'

/** The kit `Select`'s pure rules and the folding it shares with the Settings page's search. */

const OPTIONS: SelectOption[] = [
  { value: 'a', label: 'GPT Image', group: 'Providers', hint: 'OpenAI' },
  { value: 'b', label: 'Imagen 4', group: 'Providers', badge: 'Preview' },
  { value: 'c', label: 'Codex CLI', group: 'CLI engines' },
  { value: 'd', label: 'Local', group: undefined },
  { value: 'e', label: 'الإعدادات المحلية' }
]

describe('selectOptionRuns', () => {
  it('puts consecutive options of one group in one run, in order', () => {
    expect(selectOptionRuns(OPTIONS).map((run) => [run.group, run.options.map((o) => o.value)])).toEqual([
      ['Providers', ['a', 'b']],
      ['CLI engines', ['c']],
      [undefined, ['d', 'e']]
    ])
  })

  it('a group that comes back later starts a new run, as an optgroup would', () => {
    const runs = selectOptionRuns([
      { value: '1', label: '1', group: 'X' },
      { value: '2', label: '2', group: 'Y' },
      { value: '3', label: '3', group: 'X' }
    ])
    expect(runs.map((run) => run.group)).toEqual(['X', 'Y', 'X'])
  })
})

describe('isSelectSearchable', () => {
  it('searches above the threshold when automatic, and as told otherwise', () => {
    expect(isSelectSearchable('auto', SELECT_SEARCH_THRESHOLD)).toBe(false)
    expect(isSelectSearchable('auto', SELECT_SEARCH_THRESHOLD + 1)).toBe(true)
    expect(isSelectSearchable(true, 1)).toBe(true)
    expect(isSelectSearchable(false, 100)).toBe(false)
  })
})

describe('filterSelectOptions', () => {
  it('keeps everything for an empty query', () => {
    expect(filterSelectOptions(OPTIONS, '  ')).toHaveLength(OPTIONS.length)
  })

  it('needs every word, in the label, hint, group or badge, case aside', () => {
    expect(filterSelectOptions(OPTIONS, 'openai').map((o) => o.value)).toEqual(['a'])
    expect(filterSelectOptions(OPTIONS, 'preview imagen').map((o) => o.value)).toEqual(['b'])
    expect(filterSelectOptions(OPTIONS, 'cli').map((o) => o.value)).toEqual(['c'])
    expect(filterSelectOptions(OPTIONS, 'imagen codex')).toEqual([])
  })

  it('folds Arabic as the Settings page does: the hamza, the marks and the article', () => {
    expect(filterSelectOptions(OPTIONS, 'اعدادات').map((o) => o.value)).toEqual(['e'])
    expect(filterSelectOptions(OPTIONS, 'الاعدادات').map((o) => o.value)).toEqual(['e'])
    expect(filterSelectOptions(OPTIONS, 'المحليـــة').map((o) => o.value)).toEqual(['e'])
  })

  it("puts each group's choosable matches before its disabled ones while a query is typed", () => {
    const rows = [
      { value: 'g', label: 'Google', disabled: true },
      { value: 'o', label: 'OpenAI', disabled: true },
      { value: 'r', label: 'OmniRoute' },
      { value: 'x', label: 'Codex', group: 'CLI engines', disabled: true },
      { value: 'y', label: 'Cloud', group: 'CLI engines' }
    ]
    expect(filterSelectOptions(rows, 'o').map((o) => o.value)).toEqual(['r', 'g', 'o', 'y', 'x'])
    expect(selectOptionRuns(filterSelectOptions(rows, 'o')).map((run) => run.group)).toEqual([undefined, 'CLI engines'])
    // With no query the order is the caller's.
    expect(filterSelectOptions(rows, '').map((o) => o.value)).toEqual(['g', 'o', 'r', 'x', 'y'])
  })
})

describe('highlightParts', () => {
  it('marks every occurrence of every word, keeping the text whole', () => {
    expect(highlightParts('Model 3 model', 'model')).toEqual([
      { text: 'Model', match: true },
      { text: ' 3 ', match: false },
      { text: 'model', match: true }
    ])
    expect(highlightParts('Veo 3', 'veo 3')).toEqual([
      { text: 'Veo', match: true },
      { text: ' ', match: false },
      { text: '3', match: true }
    ])
  })

  it('is the plain text when nothing matches or there is no query', () => {
    expect(highlightParts('Apple', '')).toEqual([{ text: 'Apple', match: false }])
    expect(highlightParts('Apple', 'zz')).toEqual([{ text: 'Apple', match: false }])
  })
})

describe('selectedSelectOption', () => {
  it('finds the option a value names, the empty string included', () => {
    const options: SelectOption[] = [
      { value: '', label: 'Default' },
      { value: 'x', label: 'X' }
    ]
    expect(selectedSelectOption(options, '')?.label).toBe('Default')
    expect(selectedSelectOption(options, 'y')).toBeUndefined()
  })
})

describe('text-fold', () => {
  it('folds case, width, Arabic marks and the hamza on alef', () => {
    expect(foldText('ＡＢＣ')).toBe('abc')
    expect(foldText('أآإٱا')).toBe('ااااا')
    expect(foldText('الإعـــدادات')).toBe('الاعدادات')
  })

  it('needs every word, with or without the article', () => {
    expect(foldedTerms('  Image   Model ')).toEqual(['image', 'model'])
    expect(matchesAllTerms(foldedTerms('الإشعارات'), ['إشعار عند الانتهاء'])).toBe(false)
    expect(matchesAllTerms(foldedTerms('الإشعار'), ['إشعار عند الانتهاء'])).toBe(true)
    expect(matchesAllTerms([], ['anything'])).toBe(true)
  })
})
