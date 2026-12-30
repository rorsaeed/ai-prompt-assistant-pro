/**
 * Text as the app's searches compare it (shared): Unicode-normalised,
 * lower-cased, with Arabic's optional marks (the harakat and the tatweel) taken out, and alef
 * written with or without its hamza or madda (أ إ آ ٱ) read as one letter, as most keyboards leave
 * the hamza out. A word typed either way matches the same text. Applied to the query and the text
 * alike. The Settings page's search and the kit `Select`'s search both read it.
 */
export function foldText(text: string): string {
  return text
    .normalize('NFKC')
    .toLocaleLowerCase()
    .replace(/[ً-ْٰـ]/g, '')
    .replace(/[أإآٱ]/g, 'ا')
}

/** Arabic's definite article, which a query may carry where a text's word does not ("الإشعارات"). */
const ARABIC_ARTICLE = 'ال'

/** Whether one folded query word is in the folded text, with or without the article. */
export function foldedTermMatches(haystack: string, term: string): boolean {
  if (haystack.includes(term)) return true
  return (
    term.startsWith(ARABIC_ARTICLE) &&
    term.length > ARABIC_ARTICLE.length + 1 &&
    haystack.includes(term.slice(ARABIC_ARTICLE.length))
  )
}

/** A query's folded words; an empty or blank query has none. */
export function foldedTerms(query: string): string[] {
  return foldText(query)
    .split(/\s+/)
    .filter((term) => term.length > 0)
}

/** Whether every word of the query is in one of the texts (case, marks and the article aside). */
export function matchesAllTerms(terms: readonly string[], texts: readonly string[]): boolean {
  if (terms.length === 0) return true
  const haystack = foldText(texts.join('\n'))
  return terms.every((term) => foldedTermMatches(haystack, term))
}
