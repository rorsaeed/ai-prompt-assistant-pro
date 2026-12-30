import { mkdir, readFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { writeFileAtomically } from './atomic-write'
import { stripBom } from './strip-bom'

/** The Prompts tab's favourites: the ids of the starred prompts, in one JSON file. */
export class PromptFavoritesStore {
  constructor(private readonly file: string) {}

  /** A missing or unreadable file is no favourites. */
  async load(): Promise<string[]> {
    try {
      const decoded: unknown = JSON.parse(stripBom(await readFile(this.file, 'utf8')))
      if (!Array.isArray(decoded)) return []
      return [...new Set(decoded.filter((id): id is string => typeof id === 'string' && id.trim().length > 0))]
    } catch {
      return []
    }
  }

  async save(ids: Iterable<string>): Promise<void> {
    const sorted = [...new Set([...ids].filter((id) => id.trim().length > 0))].sort()
    await mkdir(dirname(this.file), { recursive: true })
    await writeFileAtomically(this.file, JSON.stringify(sorted, null, 2))
  }
}
