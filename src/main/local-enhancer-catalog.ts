import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  LOCAL_ENHANCER_CATALOG_RESOURCE,
  parseLocalEnhancerCatalog,
  type LocalEnhancerCatalog
} from '@shared/local-enhancer-catalog'

/** Built-in AI's model catalogue: the copy the app ships (`resources/local-enhancer/catalog.json`), read once. */
export interface LocalEnhancerCatalogInUse {
  readonly catalog: LocalEnhancerCatalog
}

/** The catalogue as the app ships it: beside the asar when packaged, at the repository's root in development. */
export function localEnhancerBundledCatalogPath(
  appPath: string,
  resourcesPath: string | undefined = process.resourcesPath
): string {
  if (typeof resourcesPath === 'string' && resourcesPath.length > 0) {
    const packaged = join(resourcesPath, 'resources', LOCAL_ENHANCER_CATALOG_RESOURCE)
    if (existsSync(packaged)) return packaged
  }
  return join(appPath, 'resources', LOCAL_ENHANCER_CATALOG_RESOURCE)
}

export class LocalEnhancerCatalogReader {
  private cached: LocalEnhancerCatalog | null | undefined

  constructor(private readonly options: { readonly bundledPath: string }) {}

  /** The bundled copy; null only when the file the app ships is missing or broken (a build defect). */
  bundled(): LocalEnhancerCatalog | null {
    if (this.cached === undefined) {
      try {
        this.cached = parseLocalEnhancerCatalog(readFileSync(this.options.bundledPath, 'utf8'))
      } catch {
        this.cached = null
      }
    }
    return this.cached
  }

  current(): Promise<LocalEnhancerCatalogInUse | null> {
    const catalog = this.bundled()
    return Promise.resolve(catalog === null ? null : { catalog })
  }
}
