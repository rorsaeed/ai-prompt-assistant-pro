import { isLocalEnhancerOwnFileId } from './local-enhancer-own-files'
/**
 * The plus the per-model runtime
 * layout that `LocalEnhancerRuntime._resolveRuntimeConfig`
 * encodes as a `switch`.
 *
 * **Model ids are persisted user data** — the Flutter config's `wan2gp_model_no`
 * (`local_enhancer_model_no`) indexes this list — so every string below is copied
 * byte-for-byte from the Dart. Labels, repository ids, file names and target
 * folders are equally load-bearing: the folder names decide where an existing
 * installation's multi-gigabyte weights already sit on disk.
 *
 * The Dart's `switch` is expressed here as a keyed table (`LOCAL_ENHANCER_RUNTIME_SPECS`).
 * Same values, same per-model display names — including the ones that differ
 * from the catalogue label, e.g. `qwen35_4b_abliterated` is labelled
 * "Qwen3.5-4B Abliterated" in the picker and reported as "Qwen3.5-4B Vision GGUF"
 * in the runtime status line.
 */

export interface LocalEnhancerModelSpec {
  id: string
  label: string
  supportsImage: boolean
  supportsVideo: boolean
  supportsThinking: boolean
  /**
   * Whether the model accepts a thinking toggle even if it does not natively
   * "think" (e.g. Qwen3.5 — the toggle disables thinking via `reasoning_budget`).
   */
  supportsThinkingToggle: boolean
  contextLength: number
}

/** `localEnhancerModels`. */
export const LOCAL_ENHANCER_MODELS: readonly LocalEnhancerModelSpec[] = [
  {
    id: 'llama_joycaption_beta_one',
    label: 'Llama JoyCaption Beta One',
    supportsImage: true,
    supportsVideo: false,
    supportsThinking: false,
    supportsThinkingToggle: false,
    contextLength: 8192
  },
  {
    id: 'qwen35_4b_abliterated',
    label: 'Qwen3.5-4B Abliterated',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: false,
    supportsThinkingToggle: true,
    contextLength: 32768
  },
  {
    id: 'qwen35_9b_abliterated',
    label: 'Qwen3.5-9B Abliterated',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: false,
    supportsThinkingToggle: true,
    contextLength: 32768
  },
  {
    id: 'gemma4_e4b',
    label: 'Gemma 4 E4B',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: true,
    supportsThinkingToggle: true,
    contextLength: 131072
  },
  {
    id: 'gemma4_26b_a4b',
    label: 'Gemma 4 26B A4B',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: true,
    supportsThinkingToggle: true,
    contextLength: 262144
  },
  {
    id: 'gemma4_e4b_uncensored',
    label: 'Gemma 4 E4B Uncensored',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: true,
    supportsThinkingToggle: true,
    contextLength: 131072
  },
  {
    id: 'gemma4_26b_a4b_uncensored',
    label: 'Gemma 4 26B A4B Uncensored',
    supportsImage: true,
    supportsVideo: true,
    supportsThinking: true,
    supportsThinkingToggle: true,
    contextLength: 262144
  }
]

/**
 * The seven ids, in catalogue order. `local_enhancer_model_no` indexes this, so the
 * order is as load-bearing as the strings.
 */
export const LOCAL_ENHANCER_MODEL_IDS = [
  'llama_joycaption_beta_one',
  'qwen35_4b_abliterated',
  'qwen35_9b_abliterated',
  'gemma4_e4b',
  'gemma4_26b_a4b',
  'gemma4_e4b_uncensored',
  'gemma4_26b_a4b_uncensored'
] as const

export type LocalEnhancerModelId = (typeof LOCAL_ENHANCER_MODEL_IDS)[number]

/**
 * `findLocalEnhancerModel`, over the models a reader holds: the catalogue in use,
 * never the seven's table alone, so a model the catalogue added is found too.
 */
export function findLocalEnhancerModel<T extends { readonly id: string }>(
  models: readonly T[],
  modelId: string
): T | null {
  return models.find((m) => m.id === modelId) ?? null
}

/** `ModelAssetSpec`. */
export interface ModelAssetSpec {
  repoId: string
  /** `remoteSubfolder` — every catalogue entry passes `''`; kept for fidelity. */
  remoteSubfolder: string
  targetFolder: string
  files: readonly string[]
}

/** `localEnhancerAssetCatalog`. */
export const LOCAL_ENHANCER_ASSET_CATALOG: Readonly<
  Record<LocalEnhancerModelId, readonly ModelAssetSpec[]>
> = {
  llama_joycaption_beta_one: [
    {
      repoId: 'concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf',
      remoteSubfolder: '',
      targetFolder: 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF',
      files: [
        'Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf',
        'llama-joycaption-beta-one-llava-mmproj-model-f16.gguf'
      ]
    }
  ],
  qwen35_4b_abliterated: [
    {
      repoId: 'bjivanovich/Qwen3.5-4B-Vision-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Qwen3_5_4B_Vision_GGUF',
      files: ['Qwen3.5-4B.Q4_K_M.gguf', 'Qwen3.5-4B.BF16-mmproj.gguf']
    }
  ],
  qwen35_9b_abliterated: [
    {
      repoId: 'plixplox/Qwen3.5-9B',
      remoteSubfolder: '',
      targetFolder: 'Qwen3_5_9B_Vision_GGUF',
      files: ['Qwen3.5-9B.Q4_K_M.gguf', 'Qwen3.5-9B.BF16-mmproj.gguf']
    }
  ],
  gemma4_e4b: [
    {
      repoId: 'google/gemma-4-E4B-it',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_E4B',
      files: [
        'chat_template.jinja',
        'config.json',
        'generation_config.json',
        'processor_config.json',
        'tokenizer.json',
        'tokenizer_config.json'
      ]
    },
    {
      repoId: 'lmstudio-community/gemma-4-E4B-it-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_E4B',
      files: ['gemma-4-E4B-it-Q4_K_M.gguf', 'mmproj-gemma-4-E4B-it-BF16.gguf']
    }
  ],
  gemma4_26b_a4b: [
    {
      repoId: 'google/gemma-4-26B-A4B-it',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_26B_A4B',
      files: [
        'chat_template.jinja',
        'config.json',
        'generation_config.json',
        'processor_config.json',
        'tokenizer.json',
        'tokenizer_config.json'
      ]
    },
    {
      repoId: 'lmstudio-community/gemma-4-26B-A4B-it-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_26B_A4B',
      files: ['gemma-4-26B-A4B-it-Q4_K_M.gguf', 'mmproj-gemma-4-26B-A4B-it-BF16.gguf']
    }
  ],
  gemma4_e4b_uncensored: [
    {
      repoId: 'google/gemma-4-E4B-it',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_E4B_Uncensored',
      files: [
        'chat_template.jinja',
        'config.json',
        'generation_config.json',
        'processor_config.json',
        'tokenizer.json',
        'tokenizer_config.json'
      ]
    },
    {
      repoId: 'lmstudio-community/gemma-4-E4B-it-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_E4B_Uncensored',
      files: ['mmproj-gemma-4-E4B-it-BF16.gguf']
    },
    {
      repoId: 'TrevorJS/gemma-4-E4B-it-uncensored-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_E4B_Uncensored',
      files: ['gemma-4-E4B-it-uncensored-Q4_K_M.gguf']
    }
  ],
  gemma4_26b_a4b_uncensored: [
    {
      repoId: 'google/gemma-4-26B-A4B-it',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_26B_A4B_Uncensored',
      files: [
        'chat_template.jinja',
        'config.json',
        'generation_config.json',
        'processor_config.json',
        'tokenizer.json',
        'tokenizer_config.json'
      ]
    },
    {
      repoId: 'lmstudio-community/gemma-4-26B-A4B-it-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_26B_A4B_Uncensored',
      files: ['mmproj-gemma-4-26B-A4B-it-BF16.gguf']
    },
    {
      repoId: 'TrevorJS/gemma-4-26B-A4B-it-uncensored-GGUF',
      remoteSubfolder: '',
      targetFolder: 'Gemma4_26B_A4B_Uncensored',
      files: ['gemma-4-26B-A4B-it-uncensored-Q4_K_M.gguf']
    }
  ]
}

/**
 * The per-model launch layout — `_LlamaCppRuntimeConfig` as built by
 * `_resolveRuntimeConfig`.
 *
 * `assetsFolder` is resolved against the models root, and is also the
 * llama-server working directory.
 */
export interface LocalEnhancerRuntimeSpec {
  displayName: string
  variant: string
  assetsFolder: string
  modelFile: string
  mmprojFile: string | null
  chatTemplateFile: string | null
  contextLength: number
  supportsImages: boolean
  supportsThinkingToggle: boolean
}

export const LOCAL_ENHANCER_RUNTIME_SPECS: Readonly<
  Record<LocalEnhancerModelId, LocalEnhancerRuntimeSpec>
> = {
  llama_joycaption_beta_one: {
    displayName: 'Llama JoyCaption Beta One',
    variant: 'llama-joycaption-beta-one',
    assetsFolder: 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF',
    modelFile: 'Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf',
    mmprojFile: 'llama-joycaption-beta-one-llava-mmproj-model-f16.gguf',
    chatTemplateFile: null,
    contextLength: 8192,
    supportsImages: true,
    supportsThinkingToggle: false
  },
  qwen35_4b_abliterated: {
    displayName: 'Qwen3.5-4B Vision GGUF',
    variant: 'qwen3.5-4b-vision',
    assetsFolder: 'Qwen3_5_4B_Vision_GGUF',
    modelFile: 'Qwen3.5-4B.Q4_K_M.gguf',
    mmprojFile: 'Qwen3.5-4B.BF16-mmproj.gguf',
    chatTemplateFile: null,
    contextLength: 32768,
    supportsImages: true,
    supportsThinkingToggle: true
  },
  qwen35_9b_abliterated: {
    displayName: 'Qwen3.5-9B Vision GGUF',
    variant: 'qwen3.5-9b-vision',
    assetsFolder: 'Qwen3_5_9B_Vision_GGUF',
    modelFile: 'Qwen3.5-9B.Q4_K_M.gguf',
    mmprojFile: 'Qwen3.5-9B.BF16-mmproj.gguf',
    chatTemplateFile: null,
    contextLength: 32768,
    supportsImages: true,
    supportsThinkingToggle: true
  },
  gemma4_e4b: {
    displayName: 'Gemma 4 E4B',
    variant: 'gemma4-e4b',
    assetsFolder: 'Gemma4_E4B',
    modelFile: 'gemma-4-E4B-it-Q4_K_M.gguf',
    mmprojFile: 'mmproj-gemma-4-E4B-it-BF16.gguf',
    chatTemplateFile: 'chat_template.jinja',
    contextLength: 131072,
    supportsImages: true,
    supportsThinkingToggle: true
  },
  gemma4_26b_a4b: {
    displayName: 'Gemma 4 26B A4B',
    variant: 'gemma4-26b-a4b',
    assetsFolder: 'Gemma4_26B_A4B',
    modelFile: 'gemma-4-26B-A4B-it-Q4_K_M.gguf',
    mmprojFile: 'mmproj-gemma-4-26B-A4B-it-BF16.gguf',
    chatTemplateFile: 'chat_template.jinja',
    contextLength: 262144,
    supportsImages: true,
    supportsThinkingToggle: true
  },
  gemma4_e4b_uncensored: {
    displayName: 'Gemma 4 E4B Uncensored',
    variant: 'gemma4-e4b-uncensored',
    assetsFolder: 'Gemma4_E4B_Uncensored',
    modelFile: 'gemma-4-E4B-it-uncensored-Q4_K_M.gguf',
    mmprojFile: 'mmproj-gemma-4-E4B-it-BF16.gguf',
    chatTemplateFile: 'chat_template.jinja',
    contextLength: 131072,
    supportsImages: true,
    supportsThinkingToggle: true
  },
  gemma4_26b_a4b_uncensored: {
    displayName: 'Gemma 4 26B A4B Uncensored',
    variant: 'gemma4-26b-a4b-uncensored',
    assetsFolder: 'Gemma4_26B_A4B_Uncensored',
    modelFile: 'gemma-4-26B-A4B-it-uncensored-Q4_K_M.gguf',
    mmprojFile: 'mmproj-gemma-4-26B-A4B-it-BF16.gguf',
    chatTemplateFile: 'chat_template.jinja',
    contextLength: 262144,
    supportsImages: true,
    supportsThinkingToggle: true
  }
}

/** A llama.cpp release and the CUDA version of its Windows archives. */
export interface LlamaCppRelease {
  readonly build: string
  /** The `<v>` of `llama-<build>-bin-win-cuda-<v>-x64.zip` and its `cudart-…` partner. */
  readonly cuda: string
}

/**
 * Every llama.cpp release that has ever been the app's default, oldest first.
 * The Flutter app and this port wrote the default into
 * `llama_cpp_build` whenever the advanced dialog was saved, so a stored tag from
 * this list was never a choice: it means "follow the app". When the default is
 * raised to a newly tested build, **append** it here with the CUDA version its
 * Windows archives carry; never remove an entry.
 *
 * - `b8683` — the Flutter app's default.
 * - `b12921` — tested 2026-12-02 on an RTX 3090 (driver 621.40) with Qwen3.5-4B
 *   Vision: load, text, image and thinking, through `LocalEnhancerRuntime`.
 *   llama.cpp had stopped publishing CUDA 13.1 archives by then.
 * - `b13677` — tested 2026-12-24 on the same card: every archive held to GitHub's digest.
 */
export const APP_DEFAULT_LLAMA_CPP_RELEASES: readonly LlamaCppRelease[] = [
  { build: 'b8683', cuda: '13.1' },
  { build: 'b12921', cuda: '13.5' },
  // Tested 2026-12-24 on the RTX 3090 (the measurements, § Decisions): the
  // seven and the new catalogue entries, text, pictures and thinking, its CUDA, Vulkan and CPU builds.
  { build: 'b13677', cuda: '13.5' }
]

/** The tags of `APP_DEFAULT_LLAMA_CPP_RELEASES`. */
export const APP_DEFAULT_LLAMA_CPP_BUILDS: readonly string[] = APP_DEFAULT_LLAMA_CPP_RELEASES.map(
  (release) => release.build
)

/**
 * `ConfigProvider.getLlamaCppBuild` — the
 * default llama.cpp release tag, and `LocalEnhancerRuntime._defaultLlamaBuild`.
 * The last of `APP_DEFAULT_LLAMA_CPP_RELEASES`.
 */
export const DEFAULT_LLAMA_CPP_BUILD: string =
  APP_DEFAULT_LLAMA_CPP_RELEASES[APP_DEFAULT_LLAMA_CPP_RELEASES.length - 1]?.build ?? 'b13677'

/** The two Windows archives a llama.cpp build is installed from. */
export function llamaCppArchiveNames(
  build: string,
  cuda: string
): { server: string; cudaRuntime: string } {
  return {
    server: `llama-${build}-bin-win-cuda-${cuda}-x64.zip`,
    cudaRuntime: `cudart-llama-bin-win-cuda-${cuda}-x64.zip`
  }
}

/** The CUDA version of a build the app has shipped as its default, or `null`. */
export function knownLlamaCppCuda(build: string): string | null {
  return APP_DEFAULT_LLAMA_CPP_RELEASES.find((release) => release.build === build)?.cuda ?? null
}

/** A llama.cpp build tag: `b` and digits. Releases with other tags (`v1.1.0`) carry no binaries. */
export const LLAMA_CPP_BUILD_TAG = /^b\d+$/

function compareVersions(a: string, b: string): number {
  const left = a.split('.').map(Number)
  const right = b.split('.').map(Number)
  for (let i = 0; i < Math.max(left.length, right.length); i += 1) {
    const diff = (left[i] ?? 0) - (right[i] ?? 0)
    if (diff !== 0) return diff
  }
  return 0
}

/**
 * The newest CUDA version for which a release lists both the server archive of
 * `build` and the matching CUDA runtime archive, or `null` when it has neither.
 * Names are matched exactly, so nothing but a well-formed archive name is ever
 * downloaded or written to disk.
 */
export function pickLlamaCppCuda(build: string, assetNames: readonly string[]): string | null {
  if (!LLAMA_CPP_BUILD_TAG.test(build)) return null
  const names = new Set(assetNames)
  const pattern = new RegExp(`^llama-${build}-bin-win-cuda-(\\d+(?:\\.\\d+)*)-x64\\.zip$`)
  const versions = assetNames
    .map((name) => pattern.exec(name)?.[1])
    .filter((version): version is string => version !== undefined)
    .filter((version) => names.has(llamaCppArchiveNames(build, version).cudaRuntime))
  return versions.sort(compareVersions).at(-1) ?? null
}

// ── Backends ────────────────────────────────

/**
 * The llama.cpp builds Built-in AI · Text installs: NVIDIA's CUDA (with its runtime archive beside it), Vulkan (any
 * card whose driver ships the Vulkan loader) and the CPU. the measurements ran all three of b13677 on this computer: text, a
 * picture and thinking answered on each.
 */
export const LLAMA_CPP_BACKENDS = ['cuda', 'vulkan', 'cpu'] as const
export type LlamaCppBackend = (typeof LLAMA_CPP_BACKENDS)[number]

/** How each backend is named to the user, and what it needs, in one line. */
export const LLAMA_CPP_BACKEND_LABELS: Readonly<Record<LlamaCppBackend, string>> = {
  cuda: 'CUDA',
  vulkan: 'Vulkan',
  cpu: 'CPU'
}

export const LLAMA_CPP_BACKEND_HINTS: Readonly<Record<LlamaCppBackend, string>> = {
  cuda: 'An NVIDIA graphics card. The fastest, and the largest download, with its CUDA runtime.',
  vulkan: 'Any graphics card with a Vulkan driver (AMD, Intel or NVIDIA). The first answer is slow while it prepares the card.',
  cpu: 'No graphics card. Slow: best kept for small models.'
}

/** A stored `llama_cpp_backend`: one of the three, or `null` (the computer's own, detected). */
export function storedLlamaCppBackend(value: string | null | undefined): LlamaCppBackend | null {
  return LLAMA_CPP_BACKENDS.includes(value as LlamaCppBackend) ? (value as LlamaCppBackend) : null
}

/**
 * One archive a build is installed from: its exact asset name, and the size and sha256 its release lists (GitHub's
 * asset `digest`), or null where the app knows none (a pinned tag whose release lists none, the Flutter-era b8683).
 */
export interface LlamaCppArchive {
  readonly name: string
  readonly size: number | null
  readonly sha256: string | null
}

/** The archive names of a backend's build: the server archive first, CUDA's runtime archive after it. */
export function llamaCppBackendArchiveNames(build: string, backend: LlamaCppBackend, cuda: string | null): string[] | null {
  if (backend === 'cuda') {
    if (cuda === null) return null
    const names = llamaCppArchiveNames(build, cuda)
    return [names.server, names.cudaRuntime]
  }
  return [`llama-${build}-bin-win-${backend}-x64.zip`]
}

/** `sha256:<hex>` (GitHub's asset `digest`) as lower-case hex, or null. */
export function sha256OfLlamaDigest(digest: unknown): string | null {
  if (typeof digest !== 'string') return null
  const match = /^sha256:([0-9a-f]{64})$/iu.exec(digest.trim())
  return match?.[1]?.toLowerCase() ?? null
}

/** One asset of a release as GitHub lists it: the fields the app reads. */
export interface LlamaCppReleaseAsset {
  readonly name: string
  readonly size?: number
  readonly digest?: string | null
}

/**
 * The archives a backend's build needs from its release's asset list, names matched exactly (CUDA: the newest CUDA
 * version that has both archives, `pickLlamaCppCuda`), with the size and sha256 the list gives; null when one is
 * missing. Nothing but a well-formed archive name is ever downloaded or written.
 */
export function pickLlamaCppArchives(
  build: string,
  backend: LlamaCppBackend,
  assets: readonly LlamaCppReleaseAsset[]
): LlamaCppArchive[] | null {
  if (!LLAMA_CPP_BUILD_TAG.test(build)) return null
  const cuda = backend === 'cuda' ? pickLlamaCppCuda(build, assets.map((asset) => asset.name)) : null
  const names = llamaCppBackendArchiveNames(build, backend, cuda)
  if (names === null) return null
  const archives: LlamaCppArchive[] = []
  for (const name of names) {
    const asset = assets.find((candidate) => candidate.name === name)
    if (asset === undefined) return null
    const size = Number.isSafeInteger(asset.size) && (asset.size ?? 0) > 0 ? (asset.size ?? null) : null
    archives.push({ name, size, sha256: sha256OfLlamaDigest(asset.digest) })
  }
  return archives
}

/**
 * The archives of the builds the app ships as its default, with the sizes and sha256 digests GitHub listed for them
 * (`tests/fixtures/local-enhancer/release-list.json`), so installing one reads no release list and every
 * byte is held to its digest. The CUDA runtime archive is one file, the same in both builds.
 */
const CUDART_13_5: LlamaCppArchive = {
  name: 'cudart-llama-bin-win-cuda-13.5-x64.zip',
  size: 426_314_199,
  sha256: 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
}

export const LLAMA_CPP_PINNED_ARCHIVES: Readonly<
  Record<string, Readonly<Record<LlamaCppBackend, readonly LlamaCppArchive[]>>>
> = {
  b12921: {
    cuda: [
      {
        name: 'llama-b12921-bin-win-cuda-13.5-x64.zip',
        size: 234_253_269,
        sha256: 'dd5d768d35b606c438358d734bc8088946074d53aa07cc313fffb3c876f67238'
      },
      CUDART_13_5
    ],
    vulkan: [
      {
        name: 'llama-b12921-bin-win-vulkan-x64.zip',
        size: 38_095_523,
        sha256: 'b81aca8bbebc6f1f8992e4c528e9251a56074cf8ee3d50f72bc7054b661f82c7'
      }
    ],
    cpu: [
      {
        name: 'llama-b12921-bin-win-cpu-x64.zip',
        size: 25_565_632,
        sha256: '808655544475b6902463826516d6a7095e1c6f5cf10f13407dc73396006a5687'
      }
    ]
  },
  b13677: {
    cuda: [
      {
        name: 'llama-b13677-bin-win-cuda-13.5-x64.zip',
        size: 241_025_686,
        sha256: 'd058c05af51fd06ec9470d4c29f5067f0b2170093ca62d0ad71981e7e7b2b85e'
      },
      CUDART_13_5
    ],
    vulkan: [
      {
        name: 'llama-b13677-bin-win-vulkan-x64.zip',
        size: 31_161_336,
        sha256: 'ad0749765e5532ad96b1eb20e8d35be9fcfeee3ff289a937b3d949df92ffc0da'
      }
    ],
    cpu: [
      {
        name: 'llama-b13677-bin-win-cpu-x64.zip',
        size: 27_768_732,
        sha256: '48b3f5df8b5c3e69e063340dc39cb83c2221e5d4af49626605092202c5d663f0'
      }
    ]
  }
}

/**
 * The archives the app knows for a build without reading its release: a default build's pinned archives, or (b8683,
 * the Flutter era's CUDA-only default) its CUDA names with no digest, as before; null when the release must be read.
 */
export function knownLlamaCppArchives(build: string, backend: LlamaCppBackend): readonly LlamaCppArchive[] | null {
  const pinned = LLAMA_CPP_PINNED_ARCHIVES[build]?.[backend]
  if (pinned !== undefined) return pinned
  const cuda = backend === 'cuda' ? knownLlamaCppCuda(build) : null
  if (cuda === null) return null
  return llamaCppBackendArchiveNames(build, 'cuda', cuda)?.map((name) => ({ name, size: null, sha256: null })) ?? null
}

/**
 * The installed runtime's marker (`LLAMA_CPP_BUILD.txt`): the build tag and its backend, `b13677 vulkan`. A
 * marker written names the tag alone, and reads as the CUDA build it is, so no one who changes nothing
 * installs again for this.
 */
export function llamaCppMarkerText(build: string, backend: LlamaCppBackend): string {
  return `${build} ${backend}\n`
}

export function parseLlamaCppMarker(text: string): { build: string; backend: LlamaCppBackend } | null {
  const [build, backend, ...rest] = text.trim().split(/\s+/u)
  if (build === undefined || build.length === 0 || rest.length > 0) return null
  if (backend === undefined) return { build, backend: 'cuda' }
  const known = storedLlamaCppBackend(backend)
  return known === null ? null : { build, backend: known }
}

/** The number of a `b<digits>` build tag, or null for anything else. */
export function llamaCppBuildNumber(tag: string): number | null {
  return LLAMA_CPP_BUILD_TAG.test(tag) ? Number.parseInt(tag.slice(1), 10) : null
}

/** Whether `build` is older than `minBuild`; never for a tag that is not a build tag (nothing to compare). */
export function llamaCppBuildOlderThan(build: string, minBuild: string): boolean {
  const have = llamaCppBuildNumber(build)
  const need = llamaCppBuildNumber(minBuild)
  return have !== null && need !== null && have < need
}

/** The fields of a GitHub release the app reads. */
export interface LlamaCppReleaseListing {
  readonly tag_name: string
  readonly draft?: boolean
  readonly assets: readonly LlamaCppReleaseAsset[]
}

/**
 * The newest build in a releases listing (newest first, as GitHub returns it) that
 * has Windows CUDA archives. GitHub's "latest release" is not that: llama.cpp marks
 * its builds as pre-releases, and its latest release (`v1.1.0`) holds no binaries.
 */
export function pickLatestLlamaCppBuild(
  releases: readonly LlamaCppReleaseListing[]
): string | null {
  for (const release of releases) {
    if (release.draft === true) continue
    const names = release.assets.map((asset) => asset.name)
    if (pickLlamaCppCuda(release.tag_name, names) !== null) return release.tag_name
  }
  return null
}

/**
 * The tag a stored `llama_cpp_build` pins, or `null` when the build follows the
 * app's default: empty, absent, or one of the app's own past defaults.
 */
export function pinnedLlamaCppBuild(stored: string | null | undefined): string | null {
  const trimmed = stored?.trim() ?? ''
  if (trimmed.length === 0) return null
  return APP_DEFAULT_LLAMA_CPP_BUILDS.includes(trimmed) ? null : trimmed
}

/** The build that runs for a stored `llama_cpp_build`. */
export function effectiveLlamaCppBuild(stored: string | null | undefined): string {
  return pinnedLlamaCppBuild(stored) ?? DEFAULT_LLAMA_CPP_BUILD
}

/** `local_enhancer_storage_mode` values. */
export const LOCAL_ENHANCER_STORAGE_MODES = ['appdata', 'app_dir', 'custom'] as const

export type LocalEnhancerStorageMode = (typeof LOCAL_ENHANCER_STORAGE_MODES)[number]

/** `ConfigProvider.getLocalEnhancerStorageMode`. */
export const DEFAULT_LOCAL_ENHANCER_STORAGE_MODE: LocalEnhancerStorageMode = 'appdata'

/**
 * `ConfigProvider.getLocalEnhancerStorageRoot`.
 *
 * `null` means "the runtime uses its own `%LOCALAPPDATA%` default".
 * `appDirectory` is the folder holding the executable —
 * `File(Platform.resolvedExecutable).parent.path`.
 */
export function resolveLocalEnhancerStorageRoot(
  mode: string,
  customPath: string,
  appDirectory: string
): string | null {
  switch (mode) {
    case 'app_dir':
      return appDirectory
    case 'custom': {
      const trimmed = customPath.trim()
      return trimmed.length === 0 ? null : trimmed
    }
    default:
      return null
  }
}

// ── Per-provider generation settings ───────────────────────────────────────

/**
 * The generation settings the Local Enhancer config screen edits, resolved from
 * the Local Enhancer's provider entry with `ConfigProvider`'s documented defaults.
 * One place, so MAIN's request builder and the
 * renderer's form cannot drift apart.
 */
export interface LocalEnhancerSettings {
  /** A model the caller's catalogue lists, or the default (no longer only one of the seven). */
  modelId: string
  autoUnload: boolean
  mode: string
  maxNewTokens: number
  temperature: number
  topP: number
  seed: number
  thinking: boolean
  videoFps: number
  /** The build that will run: the pinned tag, or the app's default. */
  llamaCppBuild: string
  /** The tag the user pinned, or `''` when the build follows the app. */
  llamaCppBuildPinned: string
  /** The backend the user chose, or `null`: the computer's own, detected in MAIN. */
  llamaCppBackend: LlamaCppBackend | null
  storageMode: LocalEnhancerStorageMode
  customPath: string
}

export const DEFAULT_LOCAL_ENHANCER_MODEL_ID: LocalEnhancerModelId = 'gemma4_e4b'

/**
 * `ConfigProvider._legacyModelNoToId`. A config
 * written by an old build stores `wan2gp-3`; the number, not the name, is what
 * survived.
 */
export function legacyModelNoToId(no: number): LocalEnhancerModelId {
  switch (no) {
    case 1:
    case 2:
      return 'llama_joycaption_beta_one'
    case 3:
      return 'qwen35_4b_abliterated'
    case 4:
      return 'qwen35_9b_abliterated'
    case 5:
      return 'gemma4_e4b'
    case 6:
      return 'gemma4_26b_a4b'
    default:
      return 'gemma4_e4b'
  }
}

/**
 * `ConfigProvider.getWan2gpModelId`: the model id
 * lives in `selected_models[0]`, so the ordinary model picker persists it, and a
 * legacy `wan2gp-N` entry migrates on read.
 *
 * `knownIds` are the ids the caller's catalogue lists (MAIN's catalogue in use, or the renderer's copy
 * of it), so a model the catalogue added is kept as it is. An empty choice is the default, as before; an id the list
 * does not hold is `null` (unknown) and the caller decides what that means: for the seven's behaviour, the default
 * (`localEnhancerModelIdOrDefault`). Catalogue ids are snake_case, so none reads as a legacy `wan2gp-N`.
 *
 * An own file's id (`own:<16 hex>`) is the choice whether a list holds it or not: it is never read as
 * the default, because a file of the user's that is gone must be said to be gone (MAIN's load refuses it in its own
 * words), never replaced in silence by another model. Whether MAIN lists it is MAIN's check, never `knownIds`.
 */
export function localEnhancerModelId(
  selectedModels: readonly string[] | null | undefined,
  knownIds: readonly string[]
): string | null {
  const first = selectedModels?.[0] ?? ''
  // `int.tryParse(first.split('-').last)` — a legacy id is `wan2gp-3`.
  const tail = first.split('-').at(-1) ?? ''
  if (/^-?\d+$/u.test(tail)) return legacyModelNoToId(Number.parseInt(tail, 10))
  if (first.length === 0) return DEFAULT_LOCAL_ENHANCER_MODEL_ID
  if (isLocalEnhancerOwnFileId(first)) return first
  return knownIds.includes(first) ? first : null
}

/** `localEnhancerModelId` with an unknown id read as the default, exactly as before the catalogue. */
export function localEnhancerModelIdOrDefault(
  selectedModels: readonly string[] | null | undefined,
  knownIds: readonly string[]
): string {
  return localEnhancerModelId(selectedModels, knownIds) ?? DEFAULT_LOCAL_ENHANCER_MODEL_ID
}

/** The subset of `ProviderConfig` this module reads. Structural, so both the
 * full and the redacted provider config satisfy it. */
export interface LocalEnhancerProviderFields {
  selected_models?: readonly string[] | null
  local_enhancer_auto_unload?: boolean | null
  local_enhancer_mode?: string | null
  local_enhancer_max_new_tokens?: number | null
  local_enhancer_temperature?: number | null
  local_enhancer_top_p?: number | null
  local_enhancer_seed?: number | null
  local_enhancer_thinking?: boolean | null
  local_enhancer_video_fps?: number | null
  llama_cpp_build?: string | null
  llama_cpp_backend?: string | null
  local_enhancer_storage_mode?: string | null
  local_enhancer_custom_path?: string | null
}

function asStorageMode(value: string | null | undefined): LocalEnhancerStorageMode {
  return LOCAL_ENHANCER_STORAGE_MODES.includes(value as LocalEnhancerStorageMode)
    ? (value as LocalEnhancerStorageMode)
    : DEFAULT_LOCAL_ENHANCER_STORAGE_MODE
}

/**
 * The settings of the Local Enhancer's provider entry. `knownIds` are the ids of the caller's catalogue
 * (`localEnhancerModelId`): a stored id it does not list reads as the default, as it did.
 */
export function localEnhancerSettings(
  provider: LocalEnhancerProviderFields | null | undefined,
  knownIds: readonly string[]
): LocalEnhancerSettings {
  return {
    modelId: localEnhancerModelIdOrDefault(provider?.selected_models, knownIds),
    autoUnload: provider?.local_enhancer_auto_unload ?? false,
    mode: provider?.local_enhancer_mode ?? 'T2V',
    maxNewTokens: provider?.local_enhancer_max_new_tokens ?? 1024,
    temperature: provider?.local_enhancer_temperature ?? 0.6,
    topP: provider?.local_enhancer_top_p ?? 0.9,
    seed: provider?.local_enhancer_seed ?? -1,
    thinking: provider?.local_enhancer_thinking ?? false,
    videoFps: provider?.local_enhancer_video_fps ?? 1.0,
    llamaCppBuild: effectiveLlamaCppBuild(provider?.llama_cpp_build),
    llamaCppBuildPinned: pinnedLlamaCppBuild(provider?.llama_cpp_build) ?? '',
    llamaCppBackend: storedLlamaCppBackend(provider?.llama_cpp_backend),
    storageMode: asStorageMode(provider?.local_enhancer_storage_mode),
    customPath: provider?.local_enhancer_custom_path ?? ''
  }
}

/**
 * Whether the thinking switch does anything for this model: only when the model accepts the toggle, because that is
 * the only case a request carries the choice (`localEnhancerSamplingOptions`).
 */
export function supportsThinkingControl(spec: LocalEnhancerModelSpec | null): boolean {
  return spec?.supportsThinkingToggle ?? false
}

/** A model that always thinks and has no switch for it (gpt-oss 20B): the dialog says so instead of drawing one. */
export function alwaysThinks(spec: LocalEnhancerModelSpec | null): boolean {
  return (spec?.supportsThinking ?? false) && !supportsThinkingControl(spec)
}

/** `_fpsOptions`. */
export const LOCAL_ENHANCER_FPS_OPTIONS: readonly number[] = [0.5, 1.0, 2.0, 4.0, 8.0]
